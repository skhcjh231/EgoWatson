"""answer.py - answer prediction. Input: the current time, the question and the whole evidence board (chronological: 30-second summaries, original records and notes). Reasoning is controlled by ANSWER_THINKING.
The system prompt, answer format and parser are shared with the compared systems: common.system_prompt / ANSWER_FORMAT / parse_answer.
Output = {answer, abstain, evidence (time citations from the answer text), parse_fail, ...}.
"""
import json, random, re
from egowatson import common
from egowatson.config import NAMES, LLM_URLS, LLM_MODEL
from egowatson.search.expand_hier import raw_lines

ANSWER_THINKING = True     # reasoning on: answers from the same board are much less accurate without it
ANSWER_MAX_TOKENS = 8192










def _clock(x):
    """Absolute seconds (DAY1 00:00 = 0) -> 'DAY<n> HH:MM:SS'."""
    x = int(x); d, r = divmod(x, 86400)
    return f"DAY{d + 1} {r // 3600:02d}:{r % 3600 // 60:02d}:{r % 60:02d}"


def _records_reordered(mv, board):
    if not board.items:
        return "(no evidence found)"
    out = []
    for x in board.sorted():
        nid = x["node"]
        out.append("\n".join([mv.tag(nid)] + raw_lines(mv, nid, mv.st.node(nid)["view"]) +
                             [f"  summary: {mv.summary(nid)}", f"  note: {x['note']}"]))
    return "\n\n".join(out)




def p_answer_variant(mv, querier, question, board, trace):
    head = f"Question from {NAMES[querier]}: {question}\nCurrent time: {mv.query_time}"
    rec = ("Records found in the memory (chronological; each is a 30-second entry with its original records, "
           + "its summary, and the note written by the search step that chose it):\n\n" + _records_reordered(mv, board))
    return f"{head}\n\n{rec}"


def answer(mv, querier, question, board, llm=None, trace=None):
    llm = llm or common.LLM(url=random.choice(LLM_URLS), model=LLM_MODEL, thinking=ANSWER_THINKING, max_tokens=ANSWER_MAX_TOKENS)
    system = common.system_prompt(querier, mv.query_time, has_records=True)
    user = p_answer_variant(mv, querier, question, board, trace)
    r = llm.chat(system, user)
    retried = False
    if not r["content"].strip() and llm.thinking:
        llm.thinking, retried = False, True
        r = llm.chat(system, user)
        llm.thinking = True
    out = common.parse_answer(r["content"])
    out.update({"raw": r["content"], "usage": r["usage"], "retried_no_thinking": retried})
    return out



















# ---------------------------------------------------------------- multiple choice (existing benchmarks: Ego-R1-Bench, EgoLifeQA, EgoMem, EgoMemReason)
MCQ_FORMAT = """Respond with a single JSON object and nothing else:
{"answer": "<the letter of the one correct option>"}
Choose the option best supported by the records; if the records do not settle it, choose the most likely option."""


def answer_mcq(mv, querier, question, board, options, llm=None, trace=None):
    """Same system prompt as common.system_prompt, with the answer format replaced by a multiple-choice one. Input = question + options + whole board."""
    llm = llm or common.LLM(url=random.choice(LLM_URLS), model=LLM_MODEL, thinking=ANSWER_THINKING, max_tokens=ANSWER_MAX_TOKENS)
    system = common.system_prompt(querier, mv.query_time, has_records=True).replace(common.ANSWER_FORMAT, MCQ_FORMAT)
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    body = p_answer_variant(mv, querier, question, board, trace)
    user = f"{body}\n\nOptions:\n{opts}"
    r = llm.chat(system, user)
    retried = False
    if not r["content"].strip() and llm.thinking:
        llm.thinking, retried = False, True
        r = llm.chat(system, user)
        llm.thinking = True
    pred, pf = None, 1
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", r["content"].strip(), flags=re.S)
    m = re.search(r"\{.*\}", t, flags=re.S)
    try:
        pred = str(json.loads(m.group(0) if m else t).get("answer", "")).strip().upper()[:1]
        pf = 0
    except Exception:
        mm = re.search(r"\b([A-J])\b", t)
        pred = mm.group(1) if mm else None
    if pred not in options:
        pred = None
    return {"answer": pred, "abstain": pred is None, "evidence": [], "parse_fail": pf, "raw": r["content"], "usage": r["usage"],
            "retried_no_thinking": retried}
