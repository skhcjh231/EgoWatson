"""common.py - shared utilities: participants, time helpers, input records, the answer format and its parser."""
import json, os, re, time
from typing import Dict

DATA = os.environ.get("EGOWATSON_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
CORPUS = os.environ.get("EGOWATSON_CORPUS", f"{DATA}/egolife/corpus.jsonl")   # built by prepare_corpus.py
VLLM_URL = os.environ.get("EGOWATSON_VLLM_URLS", "http://localhost:8000/v1").split(",")[0]
VLLM_MODEL = os.environ.get("EGOWATSON_VLLM_MODEL", "Qwen/Qwen3.6-27B-FP8")
VIEWS = ["A1_JAKE", "A2_ALICE", "A3_TASHA", "A4_LUCIA", "A5_KATRINA", "A6_SHURE"]
NAMES = {"A1_JAKE": "Jake", "A2_ALICE": "Alice", "A3_TASHA": "Tasha", "A4_LUCIA": "Lucia", "A5_KATRINA": "Katrina", "A6_SHURE": "Shure"}


def sec(day: str, t: str) -> float:
    h, m, s = t.split(":")
    return (int(day[3:]) - 1) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


def qsec(query_time: str) -> float:
    d, t = query_time.split()
    return sec(d, t)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


_CORPUS = None


def load_corpus():
    """All blocks (captions + utterances, English) in time order. Each row: key, view, day, kind, speaker, start, end, t0, t1, text"""
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = load_jsonl(CORPUS)
    return _CORPUS


class LLM:
    def __init__(self, url=VLLM_URL, model=VLLM_MODEL, thinking=False, max_tokens=2048, temperature=0.0, timeout=600):
        from openai import OpenAI
        self.c = OpenAI(base_url=url, api_key="EMPTY", timeout=timeout)
        self.model, self.thinking, self.max_tokens, self.temperature = model, thinking, max_tokens, temperature

    def chat(self, system: str, user: str, max_tokens=None, temperature=None) -> Dict:
        for attempt in range(3):
            try:
                r = self.c.chat.completions.create(
                    model=self.model, max_tokens=max_tokens or self.max_tokens,
                    temperature=self.temperature if temperature is None else temperature,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    extra_body={"chat_template_kwargs": {"enable_thinking": self.thinking}})
                m = r.choices[0].message
                return {"content": m.content or "", "reasoning": getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None) or "",
                        "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}
            except Exception as e:  # noqa
                err = e; time.sleep(2 * (attempt + 1))
        raise err


# ---------------------------------------------------------------- answer format
ANSWER_FORMAT = """Respond with a single JSON object and nothing else:
{"answer": "<your answer in English>", "abstain": <true if the records available so far are insufficient to determine the answer, else false>}
How to write the answer: give the direct answer first, then every relevant fact the records show (who, what, where), in chronological order, with no length limit and no filler.
Time format (required): state WHEN each fact happened inside the answer text using exactly this form:
  "on DAY<n> from HH:MM:SS to HH:MM:SS"  (a span)   or   "on DAY<n> at HH:MM:SS"  (a single moment)
Example: "You put the laptop in your bag on DAY7 from 14:20:48 to 14:21:03."
Use only times you actually saw in the records (24-hour clock, seconds included); do not write times in any other form. If you abstain, still summarize what is known so far with times in the same form."""


# Extract time citations from the answer text (same notation rules as the gold answers; the day follows the latest DAY mention)
_CITE_TOKEN = re.compile(
    r"(?P<day>DAY\s?[1-7])"
    r"|from\s+(?P<f1>\d{1,2}:\d{2}:\d{2})\s+(?:to|until|-|–)\s+(?P<f2>\d{1,2}:\d{2}:\d{2})"
    r"|between\s+(?P<b1>\d{1,2}:\d{2}:\d{2})\s+and\s+(?P<b2>\d{1,2}:\d{2}:\d{2})"
    r"|(?P<r1>\d{1,2}:\d{2}:\d{2})\s*(?:-|–|to)\s*(?P<r2>\d{1,2}:\d{2}:\d{2})"
    r"|(?:at|around|about|~)\s+(?P<a1>\d{1,2}:\d{2}:\d{2})"
    r"|(?P<lone>\d{1,2}:\d{2}:\d{2})", re.I)


def _norm_t(t):
    h, m, s = t.split(":")
    return f"{int(h):02d}:{m}:{s}"


def extract_cites(text: str):
    """Answer text -> [{day, start, end, claim}] (claim = the sentence containing that time). Times without a day are counted as no_day."""
    day, out, no_day = None, [], 0
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sent in sentences:
        for m in _CITE_TOKEN.finditer(sent):
            if m.group("day"):
                day = "DAY" + m.group("day")[-1]; continue
            if m.group("f1"): s, e = m.group("f1"), m.group("f2")
            elif m.group("b1"): s, e = m.group("b1"), m.group("b2")
            elif m.group("r1"): s, e = m.group("r1"), m.group("r2")
            elif m.group("a1"): s = e = m.group("a1")
            else: s = e = m.group("lone")
            if day is None:
                no_day += 1; continue
            try:
                s, e = _norm_t(s), _norm_t(e)
            except Exception:
                continue
            if int(s[:2]) > 23 or int(e[:2]) > 23:
                continue
            out.append({"claim": sent.strip()[:300], "day": day, "start": s, "end": e})
    return out, no_day


def system_prompt(querier: str, query_time: str, has_records: bool) -> str:
    who = NAMES.get(querier, querier)
    src = ("The records below are first-person captions ('saw') and speech transcripts ('said') from wearable cameras of the six housemates, "
           "each tagged with the camera wearer, day, and clock time. Only records up to the current time are provided."
           if has_records else "No records are provided; answer from what you know, and abstain if you cannot know.")
    return (f"You are the personal life assistant of {who} ({querier}), one of six housemates living together for a week. "
            f"The current time is {query_time}. Answer {who}'s question about their own life using only what happened before the current time. "
            f"{src}\n\n{ANSWER_FORMAT}")


def parse_answer(text: str) -> Dict:
    """Extract the JSON ({answer, abstain}) from the model output, then extract time citations from the text into evidence. If JSON parsing fails, answer = raw output and parse_fail = 1 (citations are still extracted)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    ans, abstain, pf = None, None, 1
    for c in ([t] + ([re.search(r"\{.*\}", t, flags=re.S).group(0)] if re.search(r"\{.*\}", t, flags=re.S) else [])):
        try:
            d = json.loads(c)
            if isinstance(d, dict) and "answer" in d:
                ans, abstain, pf = str(d.get("answer", "")).strip(), bool(d.get("abstain", False)), 0
                break
        except Exception:
            continue
    if ans is None:
        ans = t
        abstain = bool(re.search(r"cannot (be )?determine|not (yet )?determinable|insufficient|no (such )?record|unknown", t, re.I))
    ev, no_day = extract_cites(ans)
    return {"answer": ans, "abstain": abstain, "evidence": ev, "parse_fail": pf, "cites_no_day": no_day}


def write_answer(path, rec):
    """Write one line under a file lock, so that long lines do not interleave when several processes append to the same answers.jsonl."""
    import fcntl
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(line); f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
