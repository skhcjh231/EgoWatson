"""run_bench.py - run the baseline on existing multiple-choice EgoLife benchmarks.

Benchmarks (each question is answered from the memory of the participant who asks, up to the query time):
  egor1     : Ego-R1-Bench, 300 questions (manual 150 + gemini 150), <BENCH>/Ego-R1-Bench/{split}-benchmark/{person}.json
  egomem    : EgoMem from LifeDialBench, 939 questions, in the first-person form normalized by EgoCITE,
              <BENCH>/EgoMem-Normalized.json
  egolifeqa : EgoLifeQA for all six participants, 2,905 questions, <BENCH>/Ego-R1-Data/Ego-QA-4.4K/manual-2.9K/{person}.json
The options are appended to the question in every search prompt, and the answer step picks one letter (answer.answer_mcq).
Output: <out>/<bench>/answers.jsonl, traces.jsonl (search trace per question), summary.md (accuracy by question type and by person).
Usage: python -m egowatson.run_bench --bench egor1 [--split manual|gemini|all] [--workers 150] [--limit N]
"""
import argparse, functools, glob, json, os, threading, time, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from egowatson import common
from egowatson import llm as L
from egowatson.memory.memview import MemView
from egowatson.memory.embed_index import Embedder, EmbIndex
from egowatson.search.agent import run
from egowatson.search.answer import answer_mcq

BENCH = os.environ.get("EGOWATSON_BENCH", f"{common.DATA}/benchmarks")

# question-type columns and their aliases (same as the EgoCITE evaluation script)
COLUMNS_ALL = {"egor1": [("Ent.", "EntityLog"), ("Evt.", "EventRecall"), ("Hab.", "HabitInsight"), ("Rel.", "RelationMap"), ("Task", "TaskMaster")],
               "egomem": [("Sgl.", "single_event"), ("Mul.", "multi_event"), ("Det.", "event_detail"), ("Time", "time_query")]}
COLUMNS_ALL["egolifeqa"] = COLUMNS_ALL["egor1"]
ALIASES = {"entity log": "EntityLog", "entitylog": "EntityLog", "实体日志": "EntityLog",
           "event memory": "EventRecall", "event recall": "EventRecall", "event recollection": "EventRecall", "eventrecall": "EventRecall",
           "事件回忆": "EventRecall", "behavior habit": "HabitInsight", "behavior habits": "HabitInsight", "behavioral habits": "HabitInsight",
           "habitinsight": "HabitInsight", "行为习惯": "HabitInsight", "interpersonal relationships": "RelationMap", "relationmap": "RelationMap",
           "人际关系": "RelationMap", "future plan": "TaskMaster", "future plans": "TaskMaster", "taskmaster": "TaskMaster", "未来计划": "TaskMaster"}


def canon(t):
    return ALIASES.get(str(t).strip().lower(), str(t))


def qtime(qt):
    """{"date": "DAY3", "time": "21082503"} (HHMMSSff) -> "DAY3 21:08:25" """
    t = str(qt["time"]).zfill(8)
    return f"{qt['date']} {t[0:2]}:{t[2:4]}:{t[4:6]}"


def load_egor1(split):
    items = []
    for sp in (["manual", "gemini"] if split == "all" else [split]):
        for f in sorted(glob.glob(f"{BENCH}/Ego-R1-Bench/{sp}-benchmark/A*.json")):
            person = os.path.basename(f)[:-5]
            for q in json.load(open(f)):
                items.append({"qid": f"{sp}|{person}|{q['ID']}", "split": sp, "querier": person, "id": q["ID"],
                              "query_time": qtime(q["query_time"]), "question": q["question"], "type": canon(q["type"]),
                              "options": {k: q[f"choice_{k.lower()}"] for k in "ABCD"}, "gold": q["answer"].strip().upper()})
    return items


def load_egolifeqa(split=None):
    import ast
    items = []
    for f in sorted(glob.glob(f"{BENCH}/Ego-R1-Data/Ego-QA-4.4K/manual-2.9K/A*.json")):
        person = os.path.basename(f)[:-5]
        for q in json.load(open(f)):
            qt = q["query_time"] if isinstance(q["query_time"], dict) else ast.literal_eval(q["query_time"])
            items.append({"qid": f"egolifeqa|{person}|{q['ID']}", "split": "egolifeqa", "querier": person, "id": q["ID"],
                          "query_time": qtime(qt), "question": q["question"], "type": canon(q["type"]),
                          "options": {k: q[f"choice_{k.lower()}"] for k in "ABCD"}, "gold": q["answer"].strip().upper()})
    return items


def load_egomem(split=None):
    """EgoMem (LifeDialBench) in the first-person form normalized by EgoCITE. A question dated D is asked at 23:59 of the
    previous day, so it is answered from the records up to that day."""
    import ast
    N = json.load(open(f"{BENCH}/EgoMem-Normalized.json"))
    pid = {n.split("_")[1].lower(): n for n in common.VIEWS}
    items = []
    for e in N:
        if "history_name" not in e:
            continue
        person = pid[e["history_name"].lower()]
        for i, q in enumerate(e["qa"], 1):
            qt = q["question_time"] if isinstance(q["question_time"], dict) else ast.literal_eval(q["question_time"])
            t = str(qt["time"]).zfill(8)
            raw = q["options"] if isinstance(q["options"], list) else ast.literal_eval(q["options"])
            opts = {}
            for j, o in enumerate(raw):
                s2 = str(o).strip()
                opts["ABCD"[j]] = s2[3:].strip() if s2[:2] in ("A.", "B.", "C.", "D.") else s2
            items.append({"qid": f"egomem|{person}|{i}", "split": "egomem", "querier": person, "id": i,
                          "query_time": f"{qt['date']} {t[0:2]}:{t[2:4]}:{t[4:6]}", "question": q["question"],
                          "type": q["question_type"], "options": opts, "gold": q["golden_option"].strip().upper()})
    return items


LOADERS = {"egor1": load_egor1, "egomem": load_egomem, "egolifeqa": load_egolifeqa}


class LockedEmbedder:
    """Lets several threads share one embedding model."""

    def __init__(self, em):
        self.em, self.lock = em, threading.Lock()

    def query(self, t):
        with self.lock:
            return self.em.query(t)

    def doc(self, t):
        with self.lock:
            return self.em.doc(t)


def one(it, llm, emb, em, path, tpath):
    t0 = time.time()
    mv = MemView(it["querier"], it["query_time"], "ego")
    out = run(llm, mv, emb, em, it["querier"], it["question"], options=it["options"],
              answer_fn=functools.partial(answer_mcq, options=it["options"]))
    T = out.pop("trace")
    rec = {**{k: it[k] for k in ("qid", "split", "querier", "id", "query_time", "type", "gold")}, "pred": out["answer"],
           "correct": None if it["gold"] is None else out["answer"] == it["gold"], "parse_fail": out["parse_fail"], "raw": out["raw"],
           "meta": {"search_calls": T["search_calls"], "end": T["end"], "rounds": T["rounds_done"], "n_board": len(T["board"]),
                    "route": (T["anchor_sets"][0]["anchors"] or [{}])[0].get("route") if T["anchor_sets"] else None,
                    "usage": out["usage"], "wall": round(time.time() - t0, 1)}}
    common.write_answer(path, rec)
    common.write_answer(tpath, {"qid": it["qid"], "trace": T})
    return rec



def summary(path, bench):
    R = [json.loads(l) for l in open(path)]
    COLUMNS = COLUMNS_ALL[bench]

    def row(name, rs):
        cells = []
        for _, cat in COLUMNS:
            xs = [r["correct"] for r in rs if r["type"] == cat]
            cells.append(f"{100 * sum(xs) / len(xs):.1f} ({len(xs)})" if xs else "-")
        xs = [r["correct"] for r in rs]
        return f"| {name} | " + " | ".join(cells) + f" | {100 * sum(xs) / max(1, len(xs)):.1f} ({len(xs)}) |"

    lines = [f"# {bench}: accuracy (%) by question type (number of questions)\n", "| split | " + " | ".join(h for h, _ in COLUMNS) + " | Avg. |",
             "|---|" + "---|" * (len(COLUMNS) + 1)]
    splits = sorted({r["split"] for r in R})
    if len(splits) > 1:
        for sp in splits:
            lines.append(row(sp, [r for r in R if r["split"] == sp]))
    lines.append(row("all", R))
    lines += ["", "| person | accuracy |", "|---|---|"]
    for p in sorted({r["querier"] for r in R}):
        a = [r["correct"] for r in R if r["querier"] == p]
        lines.append(f"| {p} | {100 * sum(a) / len(a):.1f} ({len(a)}) |")
    c = collections.Counter(r["meta"]["end"] for r in R)
    lines += ["", f"search ended by: {dict(c)}; unparsable answers: {sum(r['pred'] is None for r in R)}"]
    open(os.path.join(os.path.dirname(path), "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="egor1", choices=list(LOADERS))
    ap.add_argument("--split", default="all", choices=["manual", "gemini", "all"], help="Ego-R1-Bench only")
    ap.add_argument("--workers", type=int, default=150, help="questions answered in parallel")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    d = f"{a.out}/{a.bench}"
    os.makedirs(d, exist_ok=True)
    path, tpath = f"{d}/answers.jsonl", f"{d}/traces.jsonl"
    if not a.summary_only:
        items = LOADERS[a.bench](a.split)[: a.limit]
        done = {json.loads(l)["qid"] for l in open(path)} if os.path.exists(path) else set()
        todo = [it for it in items if it["qid"] not in done]
        print(f"{a.bench}: {len(items)} questions, {len(done)} done, {len(todo)} to run", flush=True)
        llm, emb, em = L.LLM(), EmbIndex(), LockedEmbedder(Embedder())
        n = 0
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(one, it, llm, emb, em, path, tpath): it["qid"] for it in todo}
            for f in as_completed(futs):
                n += 1
                try:
                    r = f.result()
                    print(f"  {n}/{len(todo)} {r['qid']} pred={r['pred']} gold={r['gold']} {'correct' if r['correct'] else 'wrong'} "
                          f"calls={r['meta']['search_calls']} end={r['meta']['end']} {r['meta']['wall']}s", flush=True)
                except Exception as e:  # noqa
                    print(f"  {n}/{len(todo)} {futs[f]} ERROR {type(e).__name__}: {e}", flush=True)
    summary(path, a.bench)


if __name__ == "__main__":
    main()
