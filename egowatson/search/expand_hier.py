"""expand_hier.py — expansion 2: hierarchical summaries (evidence extraction only). Finds more about the anchor's own scene (situation, people, reasons). Higher summaries are used only for navigation; evidence is 30-second nodes only.

  1) Collect the anchor's ancestor chain (day -> 3-hour -> 30-minute -> 5-minute): spans that ended before the query time, latest versions as of the query time (code)
  2) Read the chain and choose one point to check (level + time + what to look for); any time is allowed, not only the anchor's branch (1 LLM call)
  3) 5-minute summaries (up to 6) of the 30-minute span containing that time -> choose one 5-minute window (1 LLM call)
  4) 30-second nodes (up to 10) of that window + record lines -> nodes to use as evidence with notes, and whether it was found (1 LLM call)
Output: {added: [{node, note}], point, window, found, by, trace}. The point uses the anchor's view.
"""
from egowatson.config import NAMES
from egowatson.search.anchor import system, _timestamp
from egowatson.search.expand_flow import evidence_v5, CHOOSE_V5, anchor_block_v5
from egowatson.search import schemas as S
from egowatson.search.schemas import SEARCH_MAX_TOKENS

LEVELS = ["day", "3h", "30m", "5m"]
LEVEL_NAME = {"day": "day", "3h": "3-hour", "30m": "30-minute", "5m": "5-minute"}


def raw_lines(mv, nid, view):
    out = []
    for r in mv.raw(nid):
        if r["kind"] == "speech":
            who = f"{r['speaker']}: " if r.get("speaker") and not str(r["text"]).startswith(str(r["speaker"])) else ""
            out.append(f"    {mv.raw_tag(r, view)} (said) {who}{r['text']}")
        else:
            out.append(f"    {mv.raw_tag(r, view)} (saw) {r['text']}")
    return out












SPAN = "30-minute"   # span of the 5-minute window list








# ---------------------------------------------------------------- prompts
def _check_block_v5(point, why):
    return (f"TIMESTAMP TO CHECK\nThe first step of this expansion read the summaries above the anchor and chose to check this around {point['time']}, "
            f"seen in the {LEVEL_NAME.get(point['level'], point['level'])} summary: {point['what']}\nIts reason: {why or '(not given)'}")


def p_point_v5(mv, name, question, start, chain, board):
    blocks = [f"{LEVEL_NAME[mv.st.node(nid)['level']]} summary {mv.tag(nid)}\n{mv.summary(nid)}" for nid in chain]
    return f"""{mv.now_line()}
Question from {name}: {question}

{anchor_block_v5(start, "This step starts a hierarchical expansion")}

{evidence_v5(mv, board, False)}

SUMMARIES ABOVE THE ANCHOR
The summaries that contain the anchor, from its day summary down to its 5-minute summary, as far as they exist at the current time. Each is a list of events, each event starting with its time span. These summaries only show where to look; the next steps read 30-second summaries there.
{chr(10).join(blocks)}

TASK
Choose one timestamp to check for the question, in the anchor's own scene or at any other time in these summaries. Give the level of the summary where you saw it ("level": "day", "3h", "30m" or "5m"), a time inside it ("time"), and in one line what to check there ("what"), together as "point".
After this step, a second step picks one of the 5-minute windows in the {SPAN} window containing this time. A third step reads every 30-second summary of that window with its records and picks those that bear on the question as candidates.

Return JSON:
{{"why": "...", "point": {{"level": "day|3h|30m|5m", "time": "DAY# HH:MM:SS", "what": "..."}}}}"""


def p_window_v5(mv, name, question, start, point, why, wins, board):
    t = _timestamp(point["time"])
    lines = []
    for lab, nid in wins:
        n = mv.st.node(nid)
        mark = " (timestamp)" if t is not None and n["t_start"] <= t < n["t_end"] else ""
        lines.append(f"{lab} {mv.tag(nid)}{mark} {mv.summary(nid)}")
    return f"""{mv.now_line()}
Question from {name}: {question}

{anchor_block_v5(start, "This step is part of a hierarchical expansion")}

{_check_block_v5(point, why)}

{evidence_v5(mv, board, False)}

5-MINUTE WINDOWS
The 5-minute summaries (w#) of the {SPAN} window that contains {point['time']}, in time order. The one marked (timestamp) contains that time.
{chr(10).join(lines)}

TASK
Choose the one 5-minute window whose 30-second summaries should be read to check this. The next step reads every 30-second summary of that window with its records and picks those that bear on the question as candidates.

Return JSON:
{{"why": "...", "window": "w#"}}"""


def p_pick_v5(mv, name, question, start, point, why, window, nodes, board):
    blocks = ["\n".join([f"{lab} {mv.tag(nid)} {mv.summary(nid)}"] + raw_lines(mv, nid, mv.st.node(nid)["view"])) for lab, nid in nodes]
    return f"""{mv.now_line()}
Question from {name}: {question}

{anchor_block_v5(start, "This step is part of a hierarchical expansion")}

{_check_block_v5(point, why)}

CHOSEN WINDOW
The second step of this expansion chose this 5-minute window: {mv.tag(window)} {mv.summary(window)}

{evidence_v5(mv, board, True)}

30-SECOND SUMMARIES TO CHOOSE FROM
The 30-second summaries (n#) of the chosen window, in time order, each followed by its records.
{chr(10).join(blocks)}

TASK
1. {CHOOSE_V5}
2. Say whether what the first step chose to check was found in these summaries ("found").

Return JSON:
{{"why": "...", "added": [{{"node": "n#", "note": "..."}}], "found": true|false}}"""


def _point_ok(p, q):
    t = _timestamp(p.get("time")) if isinstance(p, dict) else None
    return isinstance(p, dict) and p.get("level") in LEVELS and t is not None and t <= q and str(p.get("what") or "").strip()








def window_container(mv, view, t):
    """The 30-minute node of the same view that contains time t."""
    lv = "30m"
    r = mv.st.db.execute("SELECT id FROM nodes WHERE view=? AND level=? AND t_start<=? AND t_end>? LIMIT 1", (view, lv, t, t)).fetchone()
    return r[0] if r else None


def windows_in(mv, cont):
    """Visible 5-minute summaries inside the container (in time order)."""
    if not cont:
        return []
    return mv.children(cont)














def expand_hier(llm, mv, querier, question, start, board, k=0):
    """start = anchor {node, view, tag, summary}, board = the board at the start of the round [{node, note}] (read only)."""
    name, view = NAMES[querier], mv.st.node(start["node"])["view"]
    out = {"added": [], "point": None, "window": None, "found": False, "by": None, "trace": {}}
    chain = list(reversed(mv.ancestors(start["node"])))        # day -> 3-hour -> 30-minute -> 5-minute
    if not chain:
        out["by"] = "no_chain"; return out
    # 2) one point to check
    user = p_point_v5(mv, name, question, start, chain, board)
    d = llm.chat_json(system(name, mv.condition), user, "point", max_tokens=SEARCH_MAX_TOKENS,
                      schema=S.hier_point(LEVELS), valid=lambda d: _point_ok(d.get("point"), mv.q))
    out["trace"]["point_out"] = d
    if not d:
        out["by"] = "point_failed"; return out
    p = out["point"] = d["point"]
    # 3) one 5-minute window
    cont = window_container(mv, view, _timestamp(p["time"]))
    wins = [(f"w{i}", nid) for i, nid in enumerate(windows_in(mv, cont), 1)]   # visible 5-minute summaries only
    if not wins:
        out["by"] = "no_window"; return out
    wl = dict(wins)
    user = p_window_v5(mv, name, question, start, p, d.get("why"), wins, board)
    dw = llm.chat_json(system(name, mv.condition), user, "window", max_tokens=SEARCH_MAX_TOKENS,
                       schema=S.hier_window(list(wl)), valid=lambda d: d.get("window") in wl)
    out["trace"]["window_out"] = dw
    if not dw:
        out["by"] = "window_failed"; return out
    out["window"] = wl[dw["window"]]
    # 4) 30-second nodes + record lines -> evidence
    nodes = [(f"n{i}", nid) for i, nid in enumerate(mv.children(out["window"]), 1)]
    if not nodes:
        out["by"] = "no_entries"; return out
    lab2node = dict(nodes)
    user = p_pick_v5(mv, name, question, start, p, d.get("why"), out["window"], nodes, board)
    dp = llm.chat_json(system(name, mv.condition), user, "added", max_tokens=SEARCH_MAX_TOKENS,
                       schema=S.hier_pick(list(lab2node)),
                       valid=lambda d: isinstance(d.get("added"), list) and isinstance(d.get("found"), bool)
                       and all(isinstance(x, dict) and str(x.get("node")) in lab2node for x in d["added"]))
    out["trace"]["pick_out"] = dp
    if not dp:
        out["by"] = "pick_failed"; return out
    on_board = {b["node"] for b in board}
    for x in dp["added"]:
        nid = lab2node[x["node"]]
        if nid not in on_board and nid not in {a["node"] for a in out["added"]}:
            out["added"].append({"node": nid, "note": str(x.get("note") or "").strip()})
    out["found"], out["by"] = bool(dp["found"]), "done"
    return out
