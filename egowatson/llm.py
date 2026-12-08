"""llm.py - local vLLM calls + response cache (SQLite) + JSON parsing. The same (model, prompt, settings) is never sent twice (for reruns and resuming)."""
import hashlib, json, re, sqlite3, threading, time
import random
from egowatson.config import LLM_URLS, LLM_MODEL, LLM_CACHE

# JSON output mode: "schema" = vLLM schema enforcement (response_format json_schema, default), "prompt" = prompt instruction only (for comparison)
JSON_MODE = "schema"

_lock = threading.Lock()
_inflight, _ilock = {}, threading.Lock()   # in-flight requests per server (this process)
_srv, _sent = {}, {}                         # per-engine load reported by each server (running + waiting), and requests this process sent since the last poll
_poller = None


def _poll(urls):
    """Every 2 seconds, read running and waiting request counts and the number of engines from each vLLM server's /metrics (reflects load from all processes)."""
    import urllib.request
    while True:
        for u in urls:
            try:
                t = urllib.request.urlopen(u.rstrip("/").removesuffix("/v1") + "/metrics", timeout=2).read().decode()
                run = [float(l.split()[-1]) for l in t.splitlines() if l.startswith("vllm:num_requests_running{")]
                wait = [float(l.split()[-1]) for l in t.splitlines() if l.startswith("vllm:num_requests_waiting{")]
                with _ilock:
                    _srv[u] = ((sum(run) + sum(wait)) / max(len(run), 1), max(len(run), 1))
                    _sent[u] = 0
            except Exception:
                pass
        time.sleep(2)


def _pick(cs):
    """Server with the lowest reported per-engine load plus per-engine requests sent since the last poll (ties broken at random).
    Server-reported load also counts requests from other processes. Before the first poll, picks by this process's in-flight count."""
    global _poller
    if _poller is None:
        with _ilock:
            if _poller is None:
                _poller = threading.Thread(target=_poll, args=([str(c.base_url) for c in cs],), daemon=True); _poller.start()
    with _ilock:
        def score(c):
            u = str(c.base_url)
            if u in _srv:
                load, eng = _srv[u]
                return load + _sent.get(u, 0) / eng
            return _inflight.get(u, 0)
        sc = [score(c) for c in cs]
        c = cs[random.choice([i for i, v in enumerate(sc) if v == min(sc)])]
        u = str(c.base_url)
        _inflight[u] = _inflight.get(u, 0) + 1
        _sent[u] = _sent.get(u, 0) + 1
    return c


def _done(c):
    with _ilock:
        _inflight[str(c.base_url)] -= 1
_conn = None


def _cache():
    global _conn
    if _conn is None:
        import os
        os.makedirs(os.path.dirname(LLM_CACHE), exist_ok=True)
        _conn = sqlite3.connect(LLM_CACHE, check_same_thread=False, timeout=60)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("CREATE TABLE IF NOT EXISTS c (h TEXT PRIMARY KEY, out TEXT, pin INT, pout INT, t REAL)")
    return _conn


def parse_json(text):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.S)
    for cand in (t, (re.search(r"\{.*\}", t, flags=re.S) or [None])[0]):
        if cand:
            try:
                return json.loads(cand)
            except Exception:
                continue
    return None


class LLM:
    """chat_json(system, user, key) -> dict. Retries up to `retries` times (bypassing the cache) if the key field is missing."""

    def __init__(self, urls=None, model=LLM_MODEL, max_tokens=4096, temperature=0.2, timeout=None, json_mode=JSON_MODE):
        # The timeout guards against a stalled server. The client's own retries are disabled because they would
        #  stack with the retry loop below and resend a timed-out request many times.
        timeout = timeout or 900.0
        from openai import OpenAI
        self.cs = [OpenAI(base_url=u, api_key="EMPTY", timeout=timeout, max_retries=0) for u in (urls or LLM_URLS)]   # each call goes to the server with the fewest in-flight requests
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.calls = 0
        self.json_mode = json_mode

    def _call(self, system, user, max_tokens, attempt, schema=None):
        """If schema is given and json_mode is "schema", vLLM is forced to generate only JSON matching that schema (also part of the cache key)."""
        use = schema if (schema is not None and self.json_mode == "schema") else None
        key = [self.model, system, user, max_tokens, self.temperature, attempt] + ([use] if use else [])   # compatible with the build cache key (different model names keep caches separate)
        h = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        with _lock:
            row = _cache().execute("SELECT out FROM c WHERE h=?", (h,)).fetchone()
        if row:
            return row[0]
        err = None
        for i in range(4):
            try:
                kw = {"response_format": {"type": "json_schema", "json_schema": {"name": "output", "schema": use, "strict": True}}} if use else {}
                c = _pick(self.cs)
                try:
                    r = c.chat.completions.create(
                        model=self.model, max_tokens=max_tokens, temperature=self.temperature,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **kw)
                finally:
                    _done(c)
                out = r.choices[0].message.content or ""
                with _lock:
                    _cache().execute("INSERT OR REPLACE INTO c VALUES (?,?,?,?,?)",
                                     (h, out, r.usage.prompt_tokens, r.usage.completion_tokens, time.time()))
                    _cache().commit()
                    self.calls += 1
                return out
            except Exception as e:  # noqa
                err = e; time.sleep(3 * (i + 1))
        raise err

    def chat_json(self, system, user, key, max_tokens=None, retries=3, valid=None, schema=None):
        """Return a response that has the key field and for which valid(d) is true; otherwise request again (the attempt number is in the cache key, so a new response is generated).
        schema = JSON schema (enforced when json_mode="schema"; ignored with "prompt", which relies on the prompt instruction only)."""
        for attempt in range(retries):
            d = parse_json(self._call(system, user, max_tokens or self.max_tokens, attempt, schema))
            if isinstance(d, dict) and key in d and (valid is None or valid(d)):
                return d
        return {}
