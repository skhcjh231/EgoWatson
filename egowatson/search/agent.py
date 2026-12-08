"""agent.py — search agent: anchor search (up to K anchors) -> (expansion round -> assess)* -> answer.

  Anchor search: puts up to K anchors on the evidence board, each with its first expansion (flow: an object / hier).
  Round        : one expansion per anchor, run in parallel (evidence extraction only); the summaries found become candidates.
  Assess       : sufficient, missing, which candidates to keep (they join the evidence and become the next anchors), and the expansion of each.
                 sufficient -> answer.
  Up to 3 rounds per set of anchors. If the evidence is still insufficient after them, or no next anchors are chosen, anchors are searched once more
  (the previous anchors and missing are passed on, the board is kept) -> up to 3 more rounds -> answer. Search calls are not capped (the count is recorded).
  If an assess call fails format validation on every retry -> answer.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from egowatson import llm as L
from egowatson.search import schemas as S
from egowatson.search.schemas import SEARCH_MAX_TOKENS
from egowatson.config import NAMES
from egowatson.search.anchor import system, find_anchors, K_ANCHORS, EXPAND_V4, expansion_block_v5, _expand_json_v5
from egowatson.search.board import Board
from egowatson.memory.memview import MemView
from egowatson.search.expand_flow import expand_flow, anchor_objects
from egowatson.search.expand_hier import expand_hier
from egowatson.search.answer import answer

MAX_ROUNDS = 3     # rounds per set of anchors
MAX_REANCHOR = 1   # anchor re-searches per question


class QuestionLLM:
    """LLM wrapper that counts the search calls of one question (including retries and cached responses; thread-safe for parallel expansions). chat_json is reused from llm.LLM."""

    def __init__(self, base):
        self.base, self.n, self.lock = base, 0, threading.Lock()
        self.max_tokens = base.max_tokens

    def _call(self, *a, **k):
        with self.lock:
            self.n += 1
        return self.base._call(*a, **k)

    chat_json = L.LLM.chat_json


# ---------------------------------------------------------------- search history (lines shown to the assess call)
DIRECTION = {"after": "forward in time", "before": "backward in time", "both": "both backward and forward in time"}
FAIL = {"exhausted": "there were no other mentions of it in that direction", "failed": "the step failed",
        "no_chain": "no summaries exist yet around it at the current time", "point_failed": "the step failed",
        "no_window": "no summaries exist there yet at the current time", "window_failed": "the step failed",
        "no_entries": "no entries exist there yet at the current time", "pick_failed": "the step failed"}


def _tags(mv, nodes):
    return ", ".join(mv.tag(n) for n in sorted(nodes, key=lambda n: mv.st.node(n)["t_start"]))


def h_anchors(mv, anchors, rtr, new_search=False):
    if not anchors:
        return "Found no starting entries."
    if rtr.get("route") == "index" and anchors[0]["route"] == "index":
        how = f'by looking up "{rtr.get("target")}" in the object index'
    else:
        how = "by searching for entries similar to the question"
    tr = rtr.get("time_range")
    within = f" within the time the question refers to ({mv.span(tr)})" if tr else ""
    head = "Started a new search: chose" if new_search else "Chose"
    return f"{head} {len(anchors)} starting entr{'y' if len(anchors) == 1 else 'ies'} {how}{within}: {_tags(mv, [a['node'] for a in anchors])}."


def h_expansion(mv, tag, r):
    new = r.get("new", [x["node"] for x in r["added"]])
    dup = len(r["added"]) - len(new)
    added = (f"added {_tags(mv, new)}" if new else "added nothing new") + (f" ({dup} already collected)" if dup else "")
    if r["kind"] == "flow":
        obj = r["object"] if not r.get("owner") else f"{r['owner']}'s {r['object']}"
        if r["by"] != "done":
            return f"from {tag}: followed {obj} {DIRECTION[r['direction']]} — {FAIL.get(r['by'], 'the step failed')}."
        return f"from {tag}: followed {obj} {DIRECTION[r['direction']]} through the {r['n_shown']} nearest episode{'s' if r['n_shown'] != 1 else ''}; {added}."
    p = r.get("point")
    if r["by"] in ("no_chain", "point_failed"):
        return f"from {tag}: could not read the summaries around it — {FAIL.get(r['by'])}."
    head = f"from {tag}: read the summaries around it and checked: {p['what']}, around {p['time']} — "
    if r["by"] != "done":
        return head + FAIL.get(r["by"], "the step failed") + "."
    return head + ("found" if r["found"] else "not found") + f"; {added}."



# In assess, expansions are chosen by what is missing; the anchor-step wording is unchanged.
_BY_MISSING_SUBS = [(", to trace what happened to that object. Use it when the question is about that object.",
                     ". Use it when what is missing is what happened to that object."),
                    ("Use it to see what was going on around that moment, such as the situation, the people and the reasons, or to find something that no object leads to.",
                     "Use it when what is missing is what was going on around that moment, such as the situation, the people and the reasons, or something that no object leads to.")]
EXPAND_MISSING = EXPAND_V4
for _a, _b in _BY_MISSING_SUBS:
    assert _a in EXPAND_MISSING
    EXPAND_MISSING = EXPAND_MISSING.replace(_a, _b)
EXPAND_MISSING += "\nChoose each expansion by what is missing, not by which objects the entry mentions."


def _clock(x):
    x = int(x); d, r = divmod(x, 86400)
    return f"DAY{d + 1} {r // 3600:02d}:{r % 3600 // 60:02d}:{r % 60:02d}"




def agg_mode_v4(cands, found, rounds_left):
    """Set the keep mode from the number of new summaries the expansions found -> (mode, selectable labels, min, max).
    1 to K: keep all (all); more than K: keep exactly K (pick); 0: re-expand 0 to K of the previous anchors (restart; 0 on the last call)."""
    labels = [lab for lab, _ in cands]
    new = [lab for lab, c in cands if c["node"] in (found or {})]
    if not new:
        return "restart", labels, 0, (0 if rounds_left == 0 else K_ANCHORS)
    if len(new) <= K_ANCHORS:
        return "all", new, len(new), len(new)
    return "pick", new, K_ANCHORS, K_ANCHORS


def p_aggregate_v4(*a, **k):
    """Build the assess prompt (wrapper around _p_aggregate_v4)."""
    s = _p_aggregate_v4(*a, **k)
    return s


def _p_aggregate_v4(mv, name, question, board, cands, objs, rounds_left, first, expanded, new_nodes, found=None):
    """Evidence = the board minus the last round's new summaries (e#); candidates = the last round's anchors + new summaries (c#).
    The two overlap only in the last round's anchors, whose candidate notes also say how they were expanded. Next anchors come only from the candidates. No history lines."""
    new = set(new_nodes or [])
    ev = [x for x in board.sorted() if x["node"] not in new]
    notes = {x["node"]: x["note"] for x in board.items}
    notes.update({n: v[0] for n, v in (found or {}).items() if n not in notes})
    ev_txt = [f"e{i} {mv.tag(x['node'])} {mv.summary(x['node'])}\n   note: {x['note']}" for i, x in enumerate(ev, 1)]
    rows = []
    for lab, c in cands:
        n = c["node"]
        note = notes.get(n, "")
        if n not in new and expanded.get(n):
            note += f" [Starting entry of the last round; {expanded[n][-1]}.]"
        ol = ", ".join(f"{o_lab} {o['name']}" + (f" [{o['owner']}]" if o["owner"] else "") for o_lab, o in objs[lab]) or "none"
        rows.append(f"{lab} {c['tag']} {c['summary']}\n   note: {note}\n   objects: {ol}")
    latest = max((mv.st.node(n)["t_end"] for n in list(board.nodes()) + [c["node"] for _, c in cands]), default=None)
    mode, allowed, _, _ = (None, [], 0, 0) if first else agg_mode_v4(cands, found, rounds_left)
    labs = ", ".join(allowed)
    cand_head = ("Entries just chosen by the search for starting entries; they are already part of the collected evidence." if first else
                 "The starting entries of the last round, which are already part of the collected evidence" + {
                     "all": ", and the entries its expansions found, which are all kept.",
                     "pick": ", and the entries its expansions found, which are not part of it yet: a found entry reaches the answer only if you keep it.",
                     "restart": "; its expansions found no new entry."}[mode])
    out = f"""{mv.now_line()}
Question from {name}: {question}

COLLECTED EVIDENCE
Entries used as starting entries so far{', except those just chosen' if first else ''}, in time order, each with its 30-second summary and the note written by the step that chose it.{'' if first else ' Only these entries and the candidates kept in this step reach the answer.'}
{chr(10).join(ev_txt) if ev_txt else "(none yet)"}

CANDIDATES
{cand_head} Each has its 30-second summary, its note and the objects it mentions (o#, recorded owners in brackets).
{chr(10).join(rows)}
"""
    if latest is not None:
        out += f"\nThe latest entry above ends at {_clock(latest)}; the current time is {mv.query_time}.\n"
    # 1 to K new summaries: keep all (all); more than K: keep exactly K (pick); none: re-expand 0 to K anchors (restart)
    keep = {"all": f"The expansions found {labs}; all of them are kept and join the collected evidence.",
            "pick": f"Keep exactly {K_ANCHORS} of the entries the expansions found ({labs}): those whose facts the answer most needs, including every one "
                    "your judgment below relies on. Kept entries join the collected evidence; the others are dropped and the answer never sees them.",
            "restart": "The expansions found no new entry." + ("" if rounds_left == 0 else f" You may choose up to {K_ANCHORS} of the starting entries (c#) "
                       "to expand again with an expansion not yet made from them, or none.")}.get(mode)
    judge = ({"all": 'Judge whether the collected evidence together with the kept entries answers the question as of the current time ("sufficient").',
              "pick": 'Judge whether the collected evidence together with the kept entries answers the question as of the current time ("sufficient"); '
                      "facts that appear only in entries you do not keep do not count.",
              "restart": 'Judge whether the collected evidence answers the question as of the current time ("sufficient").'}.get(mode, "") +
             " It also suffices when it shows that something has not happened yet, because the memory ends at the current time "
             'and later events cannot be found. If it does not suffice, state in one line what is missing and around when to look ("missing").')
    count = {"all": f"exactly {labs} as keys", "pick": f"exactly {K_ANCHORS} of {labs} as keys",
             "restart": f"0 to {K_ANCHORS} starting entries as keys"}.get(mode)
    if first:
        return out + f"""
TASK
Choose 1 to {K_ANCHORS} of these starting entries (c#) to expand first, each with "flow" (an object o# of that entry and a direction: before, after or both) or "hier". Every search expands at least once; whether the evidence suffices is judged after this first round.

Return JSON:
{{"why": "...", "next": {{"c#": {{...}}}}}}  — 1 to {K_ANCHORS} chosen entries as keys; each value is {{"action": "flow", "object": "o#", "direction": "before|after|both"}} or {{"action": "hier"}}"""
    if rounds_left == 0:
        if mode == "restart":
            ret = '{"why": "...", "keep": {}, "sufficient": true|false, "missing": "<one line, or null>"}  — keep stays empty'
        else:
            ret = '{"why": "...", "keep": {"c#": {"action": "keep"}}, "sufficient": true|false, "missing": "<one line, or null>"}  — ' + count
        steps = f"No more expansions are possible in this search, and {keep[0].lower()}{keep[1:]}\n{judge}" if mode == "restart" else \
            f"No more expansions are possible in this search.\n1. {keep}\n2. {judge}"
        return out + f"""
TASK
{steps}

Return JSON:
{ret}"""
    end = ("If it suffices, the search ends. If it does not suffice and you chose none, a new search starts." if mode == "restart" else
           "If it suffices, the search ends: the kept entries still join the collected evidence, but their expansions are not made.")
    arg = '"flow" (an object o# of that entry and a direction: before, after or both) or "hier"'
    val = 'each value is {"action": "flow", "object": "o#", "direction": "before|after|both"} or {"action": "hier"}'
    tail = '"sufficient": true|false, "missing": "<one line, or null>", "expand": {"c#": {...}}}  — '
    rule = "if sufficient, missing is null and expand is {}; otherwise expand has "
    if mode == "restart":
        s1, s2 = "The expansions found no new entry.", f"{judge} If it suffices, the search ends."
        s3 = (f"If it does not suffice, you may choose up to {K_ANCHORS} of the starting entries (c#) to expand again, each with an expansion "
              f"that looks for what is missing and has not yet been made from it: {arg}. If you choose none, a new search starts.")
    else:
        s1, s2 = keep, f"{judge} {end}"
        s3 = ("If it does not suffice, the kept entries become the starting entries of the next round. "
              f"Give each an expansion that looks for what is missing: {arg}. Do not repeat an expansion already made from a starting entry.")
    js = {"all": '{"why": "...", ' + tail + f"{rule}exactly {labs} as keys; {val}",
          "pick": '{"why": "...", "keep": ["c#", ...], ' + tail + f"keep: exactly {K_ANCHORS} of {labs}; {rule}the kept entries as keys; {val}",
          "restart": '{"why": "...", ' + tail + f"{rule}0 to {K_ANCHORS} starting entries as keys; {val}"}[mode]
    return out + f"""
TASK
Rounds left before a new search: {rounds_left}. When none are left, a new search for starting entries begins.
1. {s1}
2. {s2}
3. {s3}
{EXPAND_MISSING}

Return JSON:
{js}"""







def p_aggregate(mv, name, question, board, history, cands, objs, rounds_left, first, expanded=None, new_nodes=None, found=None):
    if not first:
        return p_aggregate_v5(mv, name, question, board, history, cands, objs, rounds_left, expanded or {}, found)
    u = S.nodir(p_aggregate_v4(mv, name, question, board, cands, objs, rounds_left, first, expanded or {}, new_nodes, found))
    return u


# ---------------------------------------------------------------- assess prompt
FAIL_V5 = {"failed": "the step failed", "no_chain": "no summaries above the anchor exist yet at the current time", "point_failed": "the step failed",
           "no_window": "no 5-minute summaries exist yet around the chosen time", "window_failed": "the step failed",
           "no_entries": "no 30-second summaries exist yet in the chosen window", "pick_failed": "the step failed"}
DIRECTION_V5 = {"after": "forward in time", "before": "backward in time", "both": "backward and forward in time"}


def x_short_v5(mv, r):
    """Text appended to the note of a last-round anchor: what its expansion checked, where, and what it found."""
    new = r.get("new", [])
    got = (f"found {len(new)} new 30-second summar{'y' if len(new) == 1 else 'ies'}" if new else "found no new 30-second summary")
    if r["kind"] == "flow":
        obj = f"\"{r['object']}\"" + (f" (owner: {r['owner']})" if r.get("owner") else "")
        if r["by"] == "exhausted":
            return f"its flow expansion followed {obj} {DIRECTION_V5[r['direction']]}, but no other 30-second summary mentions it there"
        res = got if r["by"] == "done" else FAIL_V5.get(r["by"], "the step failed")
        return f"its flow expansion followed {obj} {DIRECTION_V5[r['direction']]} and {res}"
    p = r.get("point")
    if not p:
        return f"its hierarchical expansion stopped because {FAIL_V5.get(r['by'], 'the step failed')}"
    head = f"its hierarchical expansion checked \"{p['what']}\" around {p['time']}"
    if r["by"] != "done":
        return f"{head}, but {FAIL_V5.get(r['by'], 'the step failed')}"
    w = f" in the 5-minute window {mv.tag(r['window'])}" if r.get("window") else ""
    return f"{head}{w}; it was {'found' if r['found'] else 'not found'}, and the expansion {got}"


def _reanchor_left_v5(history):
    """Whether an anchor re-search is still left, counted from the anchor sets in the history (one h_anchors line per set)."""
    return sum(1 for h in history if not h.startswith("Round ")) <= MAX_REANCHOR


def p_aggregate_v5(*a, **k):
    """Build the assess prompt (wrapper around _p_aggregate_v5). Expansion descriptions and JSON values come from anchor.expansion_block_v5 and _expand_json_v5."""
    s = _p_aggregate_v5(*a, **k)
    return s


def _p_aggregate_v5(mv, name, question, board, history, cands, objs, rounds_left, expanded, found):
    by_missing = rounds_left > 0
    again = _reanchor_left_v5(history)
    ev = board.sorted()
    notes = {x["node"]: x["note"] for x in board.items}
    notes.update({n: v[0] for n, v in (found or {}).items() if n not in notes})
    ev_txt = [f"e{i} {mv.tag(x['node'])} {mv.summary(x['node'])}\n   note: {x['note']}" for i, x in enumerate(ev, 1)]
    rows = []
    for lab, c in cands:
        n = c["node"]
        note = notes.get(n, "")
        if expanded.get(n):
            note += f" [Anchor of the last round: {expanded[n][-1]}.]"
        ol = ", ".join(f"{o_lab} {o['name']}" + (f" [{o['owner']}]" if o["owner"] else "") for o_lab, o in objs[lab]) or "none"
        rows.append(f"{lab} {c['tag']} {c['summary']}\n   note: {note}\n   objects: {ol}")
    latest = max((mv.st.node(n)["t_end"] for n in list(board.nodes()) + [c["node"] for _, c in cands]), default=None)
    mode, allowed, _, _ = agg_mode_v4(cands, found, rounds_left)
    labs = ", ".join(allowed)
    cand_head = {"all": "The anchors of the last round, which are already in the evidence, and the 30-second summaries their expansions found, which are all kept.",
                 "pick": "The anchors of the last round, which are already in the evidence, and the 30-second summaries their expansions found, which are not in "
                         "the evidence yet: a found summary reaches the answer only if you keep it.",
                 "restart": "The anchors of the last round, which are already in the evidence. Their expansions found no new 30-second summary."}[mode]
    out = f"""{mv.now_line()}
Question from {name}: {question}

EVIDENCE
The 30-second summaries already in the evidence (e#), in time order, each with its note. Only these summaries and the candidates kept in this step reach the answer.
{chr(10).join(ev_txt) if ev_txt else "(none yet)"}

CANDIDATES
{cand_head} Each candidate (c#) has its 30-second summary, its note and the objects it mentions (o#, recorded owners in brackets). The note of an anchor of the last round also says how it was expanded.
{chr(10).join(rows)}
"""
    if latest is not None:
        out += f"\nThe latest summary above ends at {_clock(latest)}; the current time is {mv.query_time}.\n"
    after = ("When no rounds are left, anchors are chosen again once, given what is missing." if again else
             "When no rounds are left, the search ends and the answer is written from the evidence.")
    keep = {"all": f"The expansions found {labs}, and all of them are kept and join the evidence.",
            "pick": f"Keep exactly {K_ANCHORS} of the 30-second summaries the expansions found ({labs}): those whose facts the answer most needs, including every one "
                    "your judgment below relies on. Kept candidates join the evidence; the others are dropped and the answer never sees them.",
            "restart": "The expansions found no new 30-second summary."}[mode]
    judge = ({"all": 'Judge whether the evidence together with the kept candidates answers the question as of the current time ("sufficient").',
              "pick": 'Judge whether the evidence together with the kept candidates answers the question as of the current time ("sufficient"); '
                      "facts that appear only in candidates you do not keep do not count.",
              "restart": 'Judge whether the evidence answers the question as of the current time ("sufficient").'}[mode] +
             " It also suffices when it shows that something has not happened yet, because the memory ends at the current time "
             'and later events cannot be found. If it does not suffice, state in one line what is missing and around when to look ("missing").')
    count = {"all": f"exactly {labs} as keys", "pick": f"exactly {K_ANCHORS} of {labs} as keys", "restart": f"0 to {K_ANCHORS} of the anchors as keys"}[mode]
    flow_arg = '"flow" with one of its objects (o#)' + ""
    val = "each value is " + _expand_json_v5()
    if rounds_left == 0:
        last = ("This is the last round: no more expansions follow. " +
                ("If the evidence does not suffice, anchors are chosen again once, given what is missing." if again else
                 "After this step, the answer is written from the evidence."))
        if mode == "restart":
            ret = '{"why": "...", "keep": {}, "sufficient": true|false, "missing": "<one line, or null>"}  — keep stays empty'
            steps = f"{last}\nThe expansions of the last round found no new 30-second summary.\n{judge}"
        else:
            ret = '{"why": "...", "keep": {"c#": {"action": "keep"}}, "sufficient": true|false, "missing": "<one line, or null>"}  — ' + count
            steps = f"{last}\n1. {keep}\n2. {judge}"
        return out + f"""
TASK
{steps}

Return JSON:
{ret}"""
    rounds = f"Rounds left: {rounds_left}. A round is one expansion of each anchor followed by an Aggregate step like this one. {after}"
    if by_missing:
        none = "anchors are chosen again" if again else "the search ends"
        if mode == "restart":
            s2 = f"{judge} If it suffices, the search ends."
            s3 = (f"If it does not suffice, you may choose up to {K_ANCHORS} of these anchors (c#) to expand again, each with an expansion that can find "
                  f"what is missing and that it has not had yet: {flow_arg} or \"hier\". If you choose none, {none}.")
        else:
            s2 = f"{judge} If it suffices, the search ends and the answer is written from the evidence, including the kept candidates."
            s3 = ("If it does not suffice, the kept candidates become the anchors of the next round. "
                  f"Give each an expansion that can find what is missing: {flow_arg} or \"hier\".")
        tail = '"sufficient": true|false, "missing": "<one line, or null>", "expand": {"c#": {...}}}  — '
        rule = "if sufficient, missing is null and expand is {}; otherwise expand has "
        js = {"all": '{"why": "...", ' + tail + f"{rule}exactly {labs} as keys; {val}",
              "pick": '{"why": "...", "keep": ["c#", ...], ' + tail + f"keep: exactly {K_ANCHORS} of {labs}; {rule}the kept candidates as keys; {val}",
              "restart": '{"why": "...", ' + tail + f"{rule}0 to {K_ANCHORS} of the anchors as keys; {val}"}[mode]
        return out + f"""
TASK
{rounds}
1. {keep}
2. {s2}
3. {s3}
{expansion_block_v5("aggregate")}

Return JSON:
{js}"""
    kept = "chosen anchors" if mode == "restart" else "kept candidates"
    keep_v = keep if mode != "restart" else (f"The expansions found no new 30-second summary. You may choose up to {K_ANCHORS} of these anchors (c#) "
                                             "to expand again with an expansion that it has not had yet, or none.")
    end = (f"If it suffices, the search ends. If it does not suffice and you chose none, {'anchors are chosen again' if again else 'the search ends'}."
           if mode == "restart" else "If it suffices, the search ends and the answer is written from the evidence, including the kept candidates.")
    return out + f"""
TASK
{rounds}
1. {keep_v} If the search continues, the {kept} become the anchors of the next round, so give each an expansion: {flow_arg} or "hier".
{expansion_block_v5("anchor")}
2. {judge} {end}

Return JSON:
{{"why": "...", "keep": {{"c#": {{...}}}}, "sufficient": true|false, "missing": "<one line, or null>"}}  — {count}; {val}"""


def agg_entries(mv, cand_nodes):
    """Assess candidates (the last round's anchors + new summaries, or the anchors on the first call) and their object labels."""
    cands = [(f"c{i}", {"node": n, "tag": mv.tag(n), "summary": mv.summary(n)}) for i, n in enumerate(cand_nodes, 1)]
    objs, k = {}, 0
    for lab, c in cands:
        objs[lab] = []
        for o in anchor_objects(mv, c["node"]):
            k += 1
            objs[lab].append((f"o{k}", {"name": o["name"], "owner": o["owner"]}))
    return cands, objs


def aggregate(llm, mv, name, question, board, history, cand_nodes, rounds_left, first, expanded=None, new_nodes=None, found=None):
    """-> (output dict or {}, candidate label -> node, object label -> object). The chosen candidates (keys of the output) are returned as a next list [{node, action, object, direction}].
    first: the first assess call; rounds_left=0: judgment only."""
    cands, objs = agg_entries(mv, cand_nodes)
    labels = [lab for lab, _ in cands]
    kmax = 0 if rounds_left == 0 else K_ANCHORS
    keep_only = rounds_left == 0                        # last call: judge, and keep up to K as evidence only
    v4_first = first                                    # first call: no judgment, expand 1 to K (every search expands at least once)
    if keep_only:
        kmax = K_ANCHORS
    allowed, kmin = labels, (1 if v4_first else 0)
    if not first:                                       # the number of new summaries fixes the keep count
        mode, allowed, kmin, kmax = agg_mode_v4(cands, found, rounds_left)
        keep_only = rounds_left == 0 and mode != "restart"
        if rounds_left > 0:            # rounds left: choose expansions by what is missing
            return aggregate_by_missing(llm, mv, name, question, board, history, cands, objs, rounds_left, expanded, new_nodes, found, mode, allowed)

    key = "keep"                            # output key: keep (candidates to keep)

    def valid(d):                                                     # re-check what the schema already enforces (for prompt-only mode)
        nxt = d.get(key)
        if not isinstance(nxt, dict) or not set(nxt) <= set(allowed) or len(nxt) < kmin or (not v4_first and not isinstance(d.get("sufficient"), bool)):
            return False
        if v4_first and not 1 <= len(nxt) <= K_ANCHORS:
            return False
        if len(nxt) > kmax:
            return False
        for lab, v in nxt.items():
            act = v.get("action") if isinstance(v, dict) else None
            if keep_only:
                if act != "keep":
                    return False
                continue
            if act == "flow":
                if v.get("object") not in {o for o, _ in objs[lab]}:
                    return False
            elif act != "hier":
                return False
        return True

    d = llm.chat_json(system(name, mv.condition), p_aggregate(mv, name, question, board, history, cands, objs, rounds_left, first, expanded, new_nodes, found), key,
                      max_tokens=SEARCH_MAX_TOKENS, schema=S.aggregate({lab: [o for o, _ in objs[lab]] for lab in allowed}, kmax, judge=not v4_first, first=False,
                                                                      keep_only=keep_only, min_k=kmin, next_first=True, key=key, opt_labels=None,
                                                                      entry_labels=None),
                      valid=valid)
    if d:
        d = dict(d, next=[{"node": lab, "action": v["action"], "object": v.get("object"), "direction": 'both' if v["action"] == "flow" else None}
                          for lab, v in d[key].items()])
    return d, {lab: c["node"] for lab, c in cands}, {o_lab: o for xs in objs.values() for o_lab, o in xs}


def aggregate_by_missing(llm, mv, name, question, board, history, cands, objs, rounds_left, expanded, new_nodes, found, mode, allowed):
    """Assess while rounds remain: output why -> keep (pick only) -> sufficient -> missing -> expand.
    Returns the same shape as aggregate(): next = kept candidates (all: every one, pick: keep, restart: the expand keys). If sufficient, next has no expansion (action None).
    In pick mode, kept candidates missing from expand get hier (expand_fallback); expand keys not in keep are dropped (expand_dropped)."""
    def ok(lab, v):
        if not isinstance(v, dict):
            return False
        if v.get("action") == "flow":
            return v.get("object") in {o for o, _ in objs[lab]}
        return v.get("action") == "hier"

    def valid(d):                                                     # re-check what the schema already enforces
        ex, suff = d.get("expand"), d.get("sufficient")
        if not isinstance(ex, dict) or not isinstance(suff, bool) or not set(ex) <= set(allowed):
            return False
        if mode == "pick" and not (isinstance(d.get("keep"), list) and d["keep"] and set(d["keep"]) <= set(allowed)):
            return False
        if suff:
            return True
        if (mode == "all" and set(ex) != set(allowed)) or len(ex) > K_ANCHORS or not isinstance(d.get("missing"), str):
            return False
        return all(ok(lab, v) for lab, v in ex.items())

    d = llm.chat_json(system(name, mv.condition), p_aggregate(mv, name, question, board, history, cands, objs, rounds_left, False, expanded, new_nodes, found),
                      "expand", max_tokens=SEARCH_MAX_TOKENS, valid=valid,
                      schema=S.aggregate_by_missing({lab: [o for o, _ in objs[lab]] for lab in allowed}, mode, K_ANCHORS))
    if d:
        ex = {} if d["sufficient"] else d["expand"]
        kept = list(allowed) if mode == "all" else list(dict.fromkeys(d["keep"])) if mode == "pick" else list(ex)
        nxt = []
        for lab in kept:
            v = None if d["sufficient"] else (ex.get(lab) or {"action": "hier"})
            nxt.append({"node": lab, "action": v and v["action"], "object": v and v.get("object"),
                        "direction": 'both' if v and v["action"] == "flow" else None})
        extra = {}
        if mode == "pick" and not d["sufficient"]:
            extra = {"expand_fallback": [lab for lab in kept if lab not in ex], "expand_dropped": [lab for lab in ex if lab not in kept]}
        d = dict(d, next=nxt, **{k: v for k, v in extra.items() if v})
    return d, {lab: c["node"] for lab, c in cands}, {o_lab: o for xs in objs.values() for o_lab, o in xs}


# ---------------------------------------------------------------- rounds
def rounds_v4(llm, mv, name, question, board, history, T, expanded, anchors, n_round, expand_one):
    """The board (evidence) holds only nodes used as anchors. Anchors are expanded right away with the expansion chosen with them (round 1); after that, each assess call judges
    and picks up to K candidates (previous anchors + summaries the expansions found). Picked nodes join the evidence; if sufficient the search ends, otherwise they are expanded.
    The last call also judges and keeps up to K (evidence only). Per set of anchors: MAX_ROUNDS expansion rounds and MAX_ROUNDS assess calls. -> (end or None, missing, n_round)"""
    missing = None

    def do_round(plans, n_round):
        if not plans:                                      # nothing to expand
            return [], {}, [], n_round
        with ThreadPoolExecutor(len(plans)) as ex:
            results = list(ex.map(expand_one, plans))
        n_round += 1
        found = {}
        for r in results:                                  # summaries found by expansions are candidates only (not put on the board)
            r["new"] = []
            for x in r["added"]:
                if x["node"] in board.nodes() or x["node"] in found:
                    continue
                found[x["node"]] = (x["note"], r["kind"])
                r["new"].append(x["node"])
        history.append(f"Round {n_round} —\n   " + "\n   ".join(h_expansion(mv, mv.tag(r["start"]), r) for r in results))
        for r in results:
            expanded.setdefault(r["start"], []).append(x_short_v5(mv, r))
        starts = list(dict.fromkeys(p["node"] for p in plans))
        return results, found, starts + [n for n in found if n not in starts], n_round

    snap = board.as_list()                                 # round 1: the expansion chosen with each anchor (hier if none)
    plans = [{"node": a["node"], "action": (a.get("expand") or {}).get("action", "hier"), "board": snap,
              "object": (a.get("expand") or {}).get("object")} for a in anchors]
    plans = [dict(p, action="hier", object=None) if p["action"] == "flow" and not p["object"] else p for p in plans]
    results, found, cand_nodes, n_round = do_round(plans, n_round)
    if not cand_nodes:                                     # no expansion results: judge from the anchors alone
        cand_nodes = [a["node"] for a in anchors]
    T["rounds"].append({"aggregate": None, "anchor_expansion": True, "calls_so_far": llm.n,
                        "plans": [{k: p[k] for k in ("node", "action", "object")} for p in plans], "results": results})
    for rnd in range(MAX_ROUNDS):
        rounds_left = MAX_ROUNDS - 1 - rnd
        d, c2n, o2o = aggregate(llm, mv, name, question, board, history, cand_nodes, rounds_left, False, expanded, [], found)
        T["rounds"].append({"aggregate": d, "candidates": cand_nodes, "first": False, "calls_so_far": llm.n})
        if not d:
            return "aggregate_failed", missing, n_round
        missing = d.get("missing")
        for x in d["next"]:                                # picked candidates become anchors and join the evidence (previous anchors are already there)
            n = c2n[x["node"]]
            note, kind = found.get(n, ("", "anchor"))
            board.add(n, note, kind)
        T["rounds"][-1]["chosen"] = [c2n[x["node"]] for x in d["next"]]
        if d["sufficient"]:
            return "sufficient", missing, n_round
        if rounds_left == 0 or not d["next"]:
            return None, missing, n_round
        snap = board.as_list()
        plans = [{"node": c2n[x["node"]], "action": x["action"], "board": snap,
                  "object": dict(o2o[x["object"]], direction=x["direction"]) if x["action"] == "flow" else None} for x in d["next"]]
        results, found, cand_nodes, n_round = do_round(plans, n_round)
        T["rounds"][-1].update({"plans": [{k: p[k] for k in ("node", "action", "object")} for p in plans], "results": results})
    return None, missing, n_round


# ---------------------------------------------------------------- run
def _start(mv, nid):
    return {"node": nid, "view": mv.st.node(nid)["view"], "tag": mv.tag(nid), "summary": mv.summary(nid)}




def with_options(question, options):
    """Multiple choice: the question shown in search prompts = question + options."""
    if not options:
        return question
    return question + "\nOptions:\n" + "\n".join(f"{k}. {v}" for k, v in options.items())




def run(base_llm, mv, emb, embedder, querier, question, options=None, answer_fn=None):
    """-> {answer..., trace}. trace = anchor sets, rounds (assess outputs, plans, expansion results), history, call count, board.
    options = multiple-choice options {A: ..}, appended to the question in every search prompt (the new-word check on statements uses the question text alone).
    answer_fn = answer function (default answer.answer; answer.answer_mcq for multiple choice)."""
    name = NAMES[querier]
    plain, question = question, with_options(question, options)
    llm = QuestionLLM(base_llm)
    board = Board(mv)
    history, T = [], {"anchor_sets": [], "rounds": []}
    reanchors, prev, end, n_round = 0, None, None, 0
    expanded = {}                                                      # expansions already made per node (shown to assess)

    def expand_one(plan):
        """Unit of parallel execution: a fresh DB connection (MemView) per thread; the board is a copy taken at the start of the round."""
        mv2 = MemView(mv.querier, mv.query_time, mv.condition)
        st = _start(mv2, plan["node"])
        if plan["action"] == "flow":
            r = expand_flow(llm, mv2, querier, question, st, plan["board"], plan["object"])
        else:
            r = expand_hier(llm, mv2, querier, question, st, plan["board"])
        r.update(kind=plan["action"], start=plan["node"])
        return r

    while end is None:
        anchors, atr = find_anchors(llm, mv, emb, embedder, querier, question, prev, check_text=plain, options=options)
        T["anchor_sets"].append({"anchors": [{k: a[k] for k in ("node", "route", "note")} for a in anchors], "trace": atr, "calls_so_far": llm.n})
        history.append(h_anchors(mv, anchors, atr["route"], new_search=prev is not None))
        if not anchors:
            end = "no_anchor" if prev is None else "reanchor_failed"; break
        for a in anchors:
            board.add(a["node"], a.get("note") or "", "anchor")
        missing = None
        end, missing, n_round = rounds_v4(llm, mv, name, question, board, history, T, expanded, anchors, n_round, expand_one)
        if end is not None:
            break
        if reanchors >= MAX_REANCHOR:
            end = "round_limit"; break
        reanchors += 1
        prev = {"anchors": [(mv.tag(a["node"]), mv.summary(a["node"])) for a in anchors], "missing": missing}
        continue
    T.update({"end": end, "rounds_done": n_round, "search_calls": llm.n, "board": board.as_list(), "history": history})
    out = (answer_fn or answer)(mv, querier, plain, board, trace=T)
    T["search_calls"] = llm.n
    out["trace"] = T
    return out
