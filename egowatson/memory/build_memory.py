#!/usr/bin/env python3
"""build_memory.py — builds the hierarchical caption memory and the object index.

Levels: records -> 30-second -> 5-minute -> 30-minute -> 3-hour -> day (per person, clock-aligned spans). One person-day = one build DB = one independent unit.
  1) Create 30-second nodes: input is only that span's record lines + a noun-phrase checklist, so they are independent and run in parallel. Version created_at = end of the span.
  2) Level by level (5-minute -> 30-minute -> 3-hour -> day):
       create the upper nodes (from the latest versions of their children), spans of the same level in parallel;
       top-down refinement (one level at a time, downward): with the parent's new version as context, all its children are edited in one call,
       and the edited children are the parents of the next step. Sibling groups of the same level run in parallel.
       Versions written by refinement get created_at = the time the triggering upper span was created.
     Edit input = context + current versions of the siblings (targets) + latest versions of the level just below (grounding; record lines for the 30-second level).
     Context = the new versions of all ancestors from the parent up to the level that triggered the refinement (e.g. a 3-hour span ends -> context for editing 30-second nodes = 5-minute, 30-minute, 3-hour).
     Spans whose parent ends at the same time skip refinement (the parent's refinement soon overwrites them with a version of the same time).
  Different spans of one level never read or write the same nodes, and all lower levels are finished when a level is processed, so
  regardless of processing order, every node gets the same input and created_at as if records arrived in time order and were summarized as they came.
  At search time only versions, mentions and ownership claims with created_at <= the query time q are visible.
Entities (people, objects, places) are output by the 30-second create and edit calls together with the text, validated by rules in code (entities.py), and stored per version.

Usage: python -m egowatson.memory.build_memory [--views A3_TASHA] [--days DAY2] [--until 12:00:00] [--workers 42] [--par 4]
Resume: finished spans are recorded in the done table, so rerunning continues where it stopped. LLM responses are cached.
"""
import argparse, collections, concurrent.futures as cf, json, math, os, threading, time, traceback
from egowatson import common                                                      # noqa: E402
from egowatson.config import BUILD_DIR, CAND_DIR, LEVELS, SPAN, CHILD, PARENT, VIEWS, NAMES  # noqa: E402
from egowatson.memory.store import Store                                            # noqa: E402
from egowatson.llm import LLM                                                # noqa: E402
from egowatson.memory import prompts as P                                                # noqa: E402
DAG_SMALL_CACHE = False
from egowatson.memory import entities as E                                               # noqa: E402


def hms(x):
    x = int(round(x)); return f"{x // 3600:02d}:{x % 3600 // 60:02d}:{x % 60:02d}"


def node_id(view, level, day, off):
    return f"{view}|{level}|{day}|{hms(off)}"


def load_cands(view):
    path = f"{CAND_DIR}/{view}.jsonl"
    if not os.path.exists(path):
        print(f"[warn] no candidates for {view} (run nlp_candidates.py) — checklist empty", flush=True)
        return {}
    return {r["rid"]: r["cands"] for r in map(json.loads, open(path))}


class DayBuilder:
    def __init__(self, view, day, blocks, cands, llm):
        self.view, self.day, self.name = view, day, NAMES[view]
        self.base = common.sec(day, "00:00:00")
        self.cands, self.llm = cands, llm
        os.makedirs(BUILD_DIR, exist_ok=True)
        self._path, self._tl = f"{BUILD_DIR}/{view}_{day}.sqlite", threading.local()
        self.wl = threading.Lock()    # one thread at a time writes to this person-day DB (avoids "database is locked" with --sched dag)
        self.nodes = self._register(blocks)

    @property
    def st(self):
        """A separate SQLite connection per thread (the number of threads is bounded by the pool size)."""
        if not hasattr(self._tl, "st"):
            self._tl.st = Store(self._path)
            if DAG_SMALL_CACHE:          # --sched dag: many threads, so a small page cache per connection (does not affect results)
                self._tl.st.db.execute("PRAGMA cache_size=-512")
        return self._tl.st

    # ---------------------------------------------------------------- register nodes and records
    def _register(self, blocks):
        nodes = {}
        for b in blocks:
            off = b["t0"] - self.base
            ids = {}
            for lv in LEVELS:
                o = 0 if lv == "day" else math.floor(off / SPAN[lv]) * SPAN[lv]
                ids[lv] = (node_id(self.view, lv, self.day, o), o)
            for lv in LEVELS:
                nid, o = ids[lv]
                if nid not in nodes:
                    nodes[nid] = {"id": nid, "view": self.view, "level": lv, "day": self.day, "start": hms(o),
                                  "end": hms(o + SPAN[lv]) if lv != "day" else "24:00:00", "t_start": self.base + o,
                                  "t_end": self.base + o + SPAN[lv], "parent": ids[PARENT[lv]][0] if lv in PARENT else None}
            self.st.add_raw({"rid": f"{b['kind']}:{b['key']}", "node": ids["30s"][0], "view": self.view, "day": self.day,
                             "kind": b["kind"], "speaker": b.get("speaker"), "start": b["start"], "end": b["end"],
                             "t0": b["t0"], "t1": b["t1"], "key": b["key"], "text": b["text"]})
        for n in nodes.values():
            self.st.add_node(n)
        self.st.commit()
        return sorted(nodes.values(), key=lambda n: n["t_start"])

    # ---------------------------------------------------------------- write (30-second, with entities)
    def _write_30s(self, nid, created_at, text, how, objs, persons, place):
        st = self.st
        st.add_version(nid, created_at, text, how)
        st.clear_entities(nid, created_at)
        for o in objs:
            e = E.eid("object", o["name"], o["owner"])
            st.add_entity(e, "object", o["name"], o["owner"])
            st.add_mention(nid, created_at, e, o["lines"])
            if o["owner"]:
                st.add_own(e, o["owner"], nid, o.get("cue"), created_at)
        for p in persons:
            e = E.eid("person", p); st.add_entity(e, "person", p, None); st.add_mention(nid, created_at, e, [])
        if place:
            e = E.eid("place", place); st.add_entity(e, "place", place, None); st.add_mention(nid, created_at, e, [])

    def _latest(self, ids):
        """[(start, end, text, created_at)]: latest version of each node that has one."""
        out = []
        for c in ids:
            v = self.st.version(c)
            if v:
                n = self.st.node(c); out.append((n["start"], n["end"], v[0], v[1]))
        return out

    # ---------------------------------------------------------------- 1) create 30-second nodes (no SQLite access, so safe in parallel)
    def _gen_30s(self, item):
        n, lines = item
        if not lines:
            return None
        created_at = max(n["t_end"], max(r["t1"] for r in lines))     # extend to the end of record lines that run past the span
        cands = list(dict.fromkeys(c for r in lines for c in self.cands.get(r["rid"], [])))
        sysm, user = P.create_30s(self.name, self.day, n["start"], n["end"], lines, cands)
        d = self.llm.chat_json(sysm, user, "text", max_tokens=1500)
        rid_map = {f"r{i}": r["rid"] for i, r in enumerate(lines, 1)}
        raw_text = " ".join(r["text"] for r in lines)
        text, how = (d.get("text") or "").strip(), "create"
        if not text:                                     # LLM failed: keep the node by joining the records, tracked as how=fallback
            text, how = " / ".join(r["text"] for r in lines)[:800], "fallback"
        objs, drops = E.validate_objects(d.get("objects"), text, raw_text, rid_map)
        persons = ({E.person(p) for p in d.get("persons") or []}
                   | {r["speaker"] for r in lines if r["kind"] == "speech" and r.get("speaker")} | {self.name})
        named = " ".join([str(o.get("name", "")) for o in d.get("objects") or []] + list(map(str, d.get("persons") or [])) +
                         [str(d.get("place") or "")] + list(map(str, d.get("not_relevant") or []))).lower()
        return ((n["id"], created_at, text, how, objs, sorted(p for p in persons if p), E.place(d.get("place"))),
                (n["id"], created_at, "create30", {"cands": len(cands), "judged": sum(1 for c in cands if c in named),
                                                   "objects": len(objs), "drops": drops}))

    # ---------------------------------------------------------------- 2) create upper nodes
    def create_upper(self, n):
        """Create an upper node from the latest versions of its children -> created_at (None if no child has a version)."""
        kids = self._latest(self.st.children(n["id"]))
        if not kids:
            return None
        created_at = max([n["t_end"]] + [k[3] for k in kids])
        sysm, user = P.create_upper(self.name, n["level"], self.day, n["start"], n["end"], [k[:3] for k in kids], CHILD[n["level"]])
        rend = lambda x: P.render_entries(x.get("entries"), n["start"], n["end"])
        d = self.llm.chat_json(sysm, user, "entries", max_tokens=6000, valid=lambda x: bool(rend(x)))
        text, how = rend(d), "create"
        if not text:                                     # no valid entries: join the child summaries, tracked as how=fallback
            text, how = "\n".join(f"{k[0]}-{k[1]} {k[2]}" for k in kids), "fallback"
        with self.wl:
            self.st.add_version(n["id"], created_at, text, how)
            self.st.commit()
        return created_at

    # ---------------------------------------------------------------- 2) one step of top-down refinement: edit the children of one parent
    def refine_group(self, job):
        """job = (parent node, created_at, level that triggered the refinement, ancestors above the parent (nearest first, up to the triggering node))
        -> edited child nodes (the parents of the next step; [] for 30-second).
        Context: all ancestor summaries from the widest level down to the parent, each the latest version just written in this refinement."""
        parent, created_at, by, upper = job
        chain = [parent] + list(upper)
        pctx = "\n\n".join(f"{P.LEVEL_NAME[a['level']]} summary of [{self.day} {a['start']}-{a['end']}]:\n{self.st.version(a['id'])[0]}"
                           for a in reversed(chain))
        n_ctx = len(chain)
        kids = [self.st.node(c) for c in self.st.children(parent["id"]) if self.st.version(c)]
        if not kids:
            return []
        if CHILD[parent["level"]] == "30s":
            self._refine_30s(pctx, kids, created_at, by, n_ctx)
            return []
        sibs = [{"id": k["id"], "day": self.day, "start": k["start"], "end": k["end"], "text": self.st.version(k["id"])[0],
                 "children": [x[:3] for x in self._latest(self.st.children(k["id"]))]} for k in kids]
        sysm, user = P.refine_upper_v2(self.name, kids[0]["level"], pctx, sibs, CHILD[kids[0]["level"]], n_ctx)
        win = {k["id"]: (k["start"], k["end"]) for k in kids}
        d = self.llm.chat_json(sysm, user, "nodes", max_tokens=12000)        # day level: rewrites up to 8 3-hour siblings
        got = {x.get("id"): P.render_entries(x.get("entries"), *win.get(x.get("id"), (None, None))) for x in d.get("nodes") or []}
        with self.wl:
            for k in kids:
                if got.get(k["id"]):
                    self.st.add_version(k["id"], created_at, got[k["id"]], f"refine:{by}")
                else:
                    self.st.log(k["id"], created_at, "refine-missing", {"by": by})
            self.st.commit()
        return kids

    def _refine_30s(self, pctx, kids, created_at, by, n_ctx=1):
        sibs, maps = [], {}
        for k in kids:
            lines = self.st.raw_lines(k["id"])
            ents = self.st.objects_of(k["id"])
            sibs.append({"id": k["id"], "day": self.day, "start": k["start"], "end": k["end"], "text": self.st.version(k["id"])[0],
                         "objects": [e for e in ents if e["type"] == "object"], "lines": lines, "ents": ents})
            maps[k["id"]] = ({f"r{i}": r["rid"] for i, r in enumerate(lines, 1)}, " ".join(r["text"] for r in lines))
        for x in sibs:
            x["persons"] = sorted(e["name"] for e in x["ents"] if e["type"] == "person")
            x["place"] = next((e["name"] for e in x["ents"] if e["type"] == "place"), None)
        sysm, user = P.refine_30s_v2(self.name, pctx, sibs, n_ctx, 'keepdel')
        d = self.llm.chat_json(sysm, user, "nodes", max_tokens=12000)
        got = {x.get("id"): x for x in d.get("nodes") or []}
        with self.wl:
            for s in sibs:
                x = got.get(s["id"])
                if not x or not str(x.get("text") or "").strip():
                    self.st.log(s["id"], created_at, "refine-missing", {"by": by}); continue
                text = str(x["text"]).strip()
                rid_map, raw_text = maps[s["id"]]
                prev = [{"name": o["name"], "owner": o["owner"], "cue": o.get("cue"), "lines": o["lines"]} for o in s["objects"]]
                objs, aliases, oplog = E.apply_ops(prev, x.get("object_ops"), text, raw_text, rid_map, 'keepdel')
                persons = sorted({p for p in (E.person(p) for p in x.get("persons") or []) if p}
                                 | {e["name"] for e in s["ents"] if e["type"] == "person"})
                place = E.place(x.get("place")) or next((e["name"] for e in s["ents"] if e["type"] == "place"), None)
                self._write_30s(s["id"], created_at, text, f"refine:{by}", objs, persons, place)
                for old, new, owner in aliases:
                    self.st.add_alias(old, new, owner, s["id"], created_at)
                info = {"by": by, "same_text": text == s["text"], "ops": oplog, "aliases": aliases}
                self.st.log(s["id"], created_at, "refine30", info)
            self.st.commit()

    # ---------------------------------------------------------------- run
    def run(self, until=None, par=4):
        """par = number of jobs run at once within this person-day (30-second creation, upper creation and sibling edits share one pool)."""
        lim = common.sec(self.day, until) if until else None
        within = lambda n: lim is None or n["t_end"] <= lim
        with cf.ThreadPoolExecutor(par) as pool:
            # 1) create 30-second nodes
            todo = [n for n in self.nodes if n["level"] == "30s" and within(n) and not self.st.is_done(f"30s@{n['id']}")]
            for n, out in zip(todo, pool.map(self._gen_30s, [(n, self.st.raw_lines(n["id"])) for n in todo])):
                if out:
                    self._write_30s(*out[0]); self.st.log(*out[1])
                self.st.mark_done(f"30s@{n['id']}")
            # 2) per level: create upper nodes -> top-down refinement (one step at a time, sibling groups in parallel)
            for lv in LEVELS[1:]:
                level = [n for n in self.nodes if n["level"] == lv and within(n) and not self.st.is_done(f"{lv}@{n['id']}")]
                created = list(pool.map(self.create_upper, level))
                frontier = []
                for n, ca in zip(level, created):
                    par_node = self.st.node(n["parent"]) if n["parent"] else None
                    if ca is not None and not (par_node and par_node["t_end"] == n["t_end"]):   # skip if the parent ends at the same time
                        frontier.append((n, ca, lv, ()))
                while frontier:
                    nxt = []
                    for job, kids in zip(frontier, pool.map(self.refine_group, frontier)):
                        nxt += [(k, job[1], job[2], (job[0],) + job[3]) for k in kids]   # child's ancestors = this parent + its ancestors
                    frontier = nxt
                for n in level:
                    self.st.mark_done(f"{lv}@{n['id']}")

    # ---------------------------------------------------------------- run (dependency-graph schedule)
    def start_dag(self, until, pool, on_finish):
        """Makes the same calls with the same inputs and created_at as run(), but starts each job as soon as its dependencies are met instead of waiting level by level.
        Dependencies (the minimal conditions under which each job reads the same values as in run()):
          create 30-second n   : none (reads only record lines)
          create upper m       : all children are created (create_upper reads only the children's latest versions, and those change only through
                                 refinement from m or higher ancestors, so they equal the child versions run() uses when creating m)
          refinement of m      : m is created and refinement of every upper node (5-minute or above) below m is done (run() processes m's level
                                 only after all lower-level refinement, so it reads the same versions). Refinements of different m never write the same nodes.
          a step in refinement : the step just above it (the edit of its parent) is done; each branch continues on its own instead of waiting per level (branches do not overlap)
        The done table is written per node once its creation and refinement are both finished (run() writes it after each whole level); on resume the same jobs rerun.
        pool.submit(prio, fn): priority pool (smaller runs first). on_finish(err) is called once when this person-day is finished."""
        lim = common.sec(self.day, until) if until else None
        within = lambda n: lim is None or n["t_end"] <= lim
        rank = {lv: i for i, lv in enumerate(LEVELS)}
        st = self.st
        todo = {n["id"]: n for n in self.nodes if within(n) and not st.is_done(f"{n['level']}@{n['id']}")}
        kids = collections.defaultdict(list)
        for n in todo.values():
            if n["parent"] in todo:
                kids[n["parent"]].append(n["id"])
        wait_create = {i: len(kids[i]) for i in todo}                                       # children not yet created
        wait_casc = {i: sum(todo[k]["level"] != "30s" for k in kids[i]) for i in todo}       # upper children whose refinement is not done
        created, lock = {}, threading.Lock()
        state = {"left": len(todo), "err": None, "fin": False}
        if not todo:
            on_finish(None); return

        def fail(e):
            with lock:
                if state["fin"]:
                    return
                state["err"], state["fin"] = e, True
            on_finish(e)

        def guarded(fn, *args, tries=0):
            def run_():
                if state["err"] is not None:
                    return
                try:
                    fn(*args)
                except Exception as e:
                    # transient server errors (timeout, connection) requeue only this job.
                    #  Each job writes to the DB after its single LLM call, so a failed call wrote nothing and a retry is safe.
                    if type(e).__name__ in ("APITimeoutError", "APIConnectionError", "InternalServerError") and tries < JOB_RETRIES:
                        print(f"{self.view} {self.day} retry {tries + 1}: {type(e).__name__}", flush=True)
                        pool.submit((-1000, tries), guarded(fn, *args, tries=tries + 1))
                        return
                    fail(traceback.format_exc())
            return run_

        def prio(level, depth=0):     # higher levels and deeper steps first (finishes chains early to shorten the tail), then by time
            return (-rank[level] * 10 - depth,)

        def finish_node(i):           # creation and refinement of i are both done
            n = todo[i]
            with self.wl:
                self.st.mark_done(f"{n['level']}@{i}")
            p = n["parent"]
            ready_casc = False
            with lock:
                state["left"] -= 1
                last = state["left"] == 0
                if p in todo:
                    if n["level"] != "30s":
                        wait_casc[p] -= 1; ready_casc = wait_casc[p] == 0 and p in created
            if ready_casc:
                start_cascade(p)
            if last and state["err"] is None:
                with lock:
                    if state["fin"]:
                        return
                    state["fin"] = True
                on_finish(None)

        def created_node(i, ca):      # creation of i is done (for 30-second nodes, creation is the end)
            n = todo[i]; p = n["parent"]
            ready_parent = False
            with lock:
                created[i] = ca
                if p in todo:
                    wait_create[p] -= 1; ready_parent = wait_create[p] == 0
                ready_self = n["level"] != "30s" and wait_casc[i] == 0
            if ready_parent:
                pool.submit(prio(todo[p]["level"]) + (todo[p]["t_start"],), guarded(do_create, p))
            if n["level"] == "30s":
                finish_node(i)
            elif ready_self:
                start_cascade(i)

        def do_gen(i):
            n = todo[i]
            out = self._gen_30s((n, self.st.raw_lines(i)))
            with self.wl:
                if out:
                    self._write_30s(*out[0]); self.st.log(*out[1])
                self.st.commit()          # commit before a parent creation on another thread (connection) reads this version
            created_node(i, None)

        def do_create(i):
            created_node(i, self.create_upper(todo[i]))

        def start_cascade(i):
            with lock:
                if ("casc", i) in created:   # only once
                    return
                created[("casc", i)] = True
            n, ca = todo[i], created[i]
            par_node = self.st.node(n["parent"]) if n["parent"] else None
            if ca is None or (par_node and par_node["t_end"] == n["t_end"]):
                finish_node(i); return
            cnt = {"k": 1}

            def step(job, depth):
                ks = self.refine_group(job)
                nxt = [(k, job[1], job[2], (job[0],) + job[3]) for k in ks]   # same job layout as run()
                with lock:
                    cnt["k"] += len(nxt) - 1; end = cnt["k"] == 0
                for j in nxt:
                    pool.submit(prio(n["level"], depth + 1) + (j[0]["t_start"],), guarded(step, j, depth + 1))
                if end:
                    finish_node(i)
            pool.submit(prio(n["level"]) + (n["t_start"],), guarded(step, (n, ca, n["level"], ()), 0))

        for i, n in todo.items():     # start: all 30-second creations, and creation of upper nodes with no pending children
            if n["level"] == "30s":
                pool.submit(prio("30s") + (n["t_start"],), guarded(do_gen, i))
            elif wait_create[i] == 0:
                pool.submit(prio(n["level"]) + (n["t_start"],), guarded(do_create, i))


JOB_RETRIES = 5


class PrioPool:
    """Priority job pool: thread count = maximum concurrent requests to the server (each job makes one LLM call at a time)."""
    def __init__(self, threads):
        import queue
        self.q, self.seq = queue.PriorityQueue(), iter(range(1 << 62))
        self.ts = [threading.Thread(target=self._work, daemon=True) for _ in range(threads)]
        for t in self.ts:
            t.start()

    def submit(self, prio, fn):
        self.q.put((prio, next(self.seq), fn))

    def _work(self):
        while True:
            _, _, fn = self.q.get()
            try:
                fn()
            finally:
                self.q.task_done()


def reset_partial(views, days):
    """Rebuild from scratch any person-day whose build failed partway (the partial result is moved aside).
    Resuming would recreate nodes without a done mark from children that their refinement has already edited, so the inputs would differ:
    refinement would be applied twice and upper nodes would be recreated from refined children.
    Rebuilding from scratch replays the successful calls from the cache (same inputs), so the result equals a build without failures."""
    import sqlite3
    stamp = time.strftime("%m%d_%H%M%S")
    for v in views:
        for d in days:
            f = f"{BUILD_DIR}/{v}_{d}.sqlite"
            if not os.path.exists(f):
                continue
            c = sqlite3.connect(f)
            try:
                n_nodes = c.execute("SELECT count(*) FROM nodes").fetchone()[0]
                n_done = c.execute("SELECT count(*) FROM done").fetchone()[0]
            finally:
                c.close()
            if n_nodes and n_done >= n_nodes:
                continue                                  # finished days stay as they are
            os.makedirs(f"{BUILD_DIR}/partial", exist_ok=True)
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(f + ext):
                    os.rename(f + ext, f"{BUILD_DIR}/partial/{v}_{d}.sqlite{ext}.{stamp}")
            print(f"{v} {d} partial ({n_done}/{n_nodes} done) -> rebuilt from scratch", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="*", default=VIEWS); ap.add_argument("--days", nargs="*", default=[f"DAY{i}" for i in range(1, 8)])
    ap.add_argument("--until", default=None, help="build each day only up to this time (for inspection)")
    ap.add_argument("--workers", type=int, default=42, help="number of person-days built at once")
    ap.add_argument("--par", type=int, default=4, help="concurrent jobs within one person-day")
    ap.add_argument("--sched", default="level", choices=["level", "dag"], help="level = wait level by level, dag = dependency graph (same result)")
    ap.add_argument("--threads", type=int, default=336, help="--sched dag: maximum concurrent requests (e.g. number of vLLM engines x max-num-seqs)")
    a = ap.parse_args()
    if a.until is None:
        reset_partial(a.views, a.days)
    by = collections.defaultdict(list)
    for b in common.load_corpus():
        if b["view"] in a.views and b["day"] in a.days:
            by[(b["view"], b["day"])].append(b)
    cands = {v: load_cands(v) for v in a.views}
    tasks = sorted(by)
    print(f"{len(tasks)} person-days, {sum(len(v) for v in by.values())} raw blocks", flush=True)

    def one(t):
        t0 = time.time(); llm = LLM()
        try:
            DayBuilder(t[0], t[1], sorted(by[t], key=lambda b: (b["t0"], b["kind"])), cands[t[0]], llm).run(a.until, a.par)
            return f"{t[0]} {t[1]} ok calls={llm.calls} {time.time() - t0:.0f}s"
        except Exception:
            return f"{t[0]} {t[1]} FAILED\n{traceback.format_exc()}"
    if a.sched == "level":
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for r in ex.map(one, tasks):
                print(r, flush=True)
        return
    # --sched dag: all person-days share one priority pool (thread count = request limit --threads)
    global DAG_SMALL_CACHE
    DAG_SMALL_CACHE = True
    pool, llm, left, cv = PrioPool(a.threads), LLM(), [len(tasks)], threading.Condition()
    t0 = {}

    def fin(t):
        def f(err):
            print(f"{t[0]} {t[1]} " + ("ok" if err is None else f"FAILED\n{err}") + f" {time.time() - t0[t]:.0f}s", flush=True)
            with cv:
                left[0] -= 1; cv.notify_all()
        return f
    with cf.ThreadPoolExecutor(8) as ex:       # only node and record registration (SQLite writes) runs here in parallel; each day starts as soon as it is registered
        def reg(t):
            t0[t] = time.time()
            b = DayBuilder(t[0], t[1], sorted(by[t], key=lambda b: (b["t0"], b["kind"])), cands[t[0]], llm)
            b.start_dag(a.until, pool, fin(t))
        for t, f in [(t, ex.submit(reg, t)) for t in sorted(tasks, key=lambda t: -len(by[t]))]:
            try:
                f.result()
            except Exception:
                print(f"{t[0]} {t[1]} FAILED\n{traceback.format_exc()}", flush=True)
                with cv:
                    left[0] -= 1
    with cv:
        cv.wait_for(lambda: left[0] <= 0)
    print(f"dag done calls={llm.calls}", flush=True)


if __name__ == "__main__":
    main()
