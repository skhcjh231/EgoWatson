"""expand_flow.py — expansion 1: object flow (evidence extraction only). Follows one object of the anchor backward or forward in time and picks evidence.

  The assess call chooses the object and direction. Mentions of that object name (visible before the query time) are grouped into episodes;
  the five in the given direction nearest to the anchor are shown (one batch, one LLM call), and the model picks 30-second nodes with notes as evidence.
  Whether to follow further is decided by the assess call through the next anchors.
Output: {added: [{node, note}], object, owner, direction, n_shown, by, trace}
"""
from egowatson.config import NAMES
from egowatson.memory.memview import episodes
from egowatson.search.anchor import system
from egowatson.search import schemas as S
from egowatson.search.schemas import SEARCH_MAX_TOKENS
import json

BATCH = 5        # number of episodes shown (one batch)








def mention_lines(mv, nid, ids):
    """Record lines of a 30-second node that mention the followed objects (ids), from the visible version, in the same format as raw_lines."""
    v = mv.version(nid)
    if not v or not ids:
        return []
    rids = set()
    ph = ",".join("?" * len(ids))
    for (lines,) in mv.st.db.execute(f"SELECT lines FROM mentions WHERE node=? AND created_at=? AND entity IN ({ph})", (nid, v[1], *ids)):
        try:
            rids.update(json.loads(lines or "[]"))
        except Exception:
            pass
    view = mv.st.node(nid)["view"]
    out = []
    for r in mv.raw(nid):
        if r["rid"] not in rids:
            continue
        if r["kind"] == "speech":
            who = f"{r['speaker']}: " if r.get("speaker") and not str(r["text"]).startswith(str(r["speaker"])) else ""
            out.append(f"     {mv.raw_tag(r, view)} (said) {who}{r['text']}")
        else:
            out.append(f"     {mv.raw_tag(r, view)} (saw) {r['text']}")
    return out












# ---------------------------------------------------------------- prompts
DIR_V5 = {"after": "forward in time from the anchor", "before": "backward in time from the anchor", "both": "backward and forward in time from the anchor"}

CHOOSE_V5 = ("Choose every 30-second summary (n#) that shows something about the question, such as what happened to an object, who was involved, "
             "where things were or how the event went on, even if you are not sure the answer will need it. Each chosen summary becomes a candidate, "
             "and the Aggregate step decides which candidates to keep. For each, give a one-line note of what it shows; the later steps see this note "
             "with the summary. Choose none only if none of them relates to the question.")


def evidence_v5(mv, board, no_repeat):
    """Evidence list shared by the expansion prompts."""
    ev = [f"e{i} {mv.tag(b['node'])} {mv.summary(b['node'])}\n   note: {b['note']}"
          for i, b in enumerate(sorted(board, key=lambda b: mv.st.node(b["node"])["t_start"]), 1)]
    return ("EVIDENCE\nThe 30-second summaries already in the evidence (e#), in time order, each with its note. They are listed for reference"
            + ("; summaries already here are not chosen again." if no_repeat else ".") + "\n" + ("\n".join(ev) if ev else "(none yet)"))


def anchor_block_v5(start, what):
    """Anchor description for an expansion step. what = one sentence saying what this step is."""
    return f"ANCHOR\n{what} from this anchor, a 30-second summary chosen earlier for the question:\n{start['tag']} {start['summary']}"


def p_flow_v5(mv, name, question, start, obj_name, owner, direction, board, shown, ids):
    blocks = []
    for i, ep in enumerate(shown, 1):
        rows = []
        for lab, nid in ep:
            rows.append(f"  {lab} {mv.tag(nid)} {mv.summary(nid)}")
            rows += mention_lines(mv, nid, ids)
        blocks.append(f"E{i}\n" + "\n".join(rows))
    whose = f" (owner: {owner})" if owner else ""
    return f"""{mv.now_line()}
Question from {name}: {question}

{anchor_block_v5(start, "This step is part of a flow expansion")}

{evidence_v5(mv, board, True)}

30-SECOND SUMMARIES TO CHOOSE FROM
The flow expansion follows the object "{obj_name}"{whose} {DIR_V5[direction]}. It collected the 30-second summaries that mention this object and grouped them into episodes (E#) that span at most 5 minutes. Below are the episodes nearest in time to the anchor, up to five, in time order. Each 30-second summary (n#) is followed by its record lines that mention the object.
{chr(10).join(blocks)}

TASK
{CHOOSE_V5}

Return JSON:
{{"why": "...", "added": [{{"node": "n#", "note": "..."}}]}}"""


def anchor_objects(mv, anchor_node):
    """Objects linked to the visible version of the anchor node [{entity, name, owner}]."""
    return [o for o in mv.st.objects_of(anchor_node, mv.q) if o["type"] == "object"]


def follow_ids(mv, name, owner):
    """Entities to follow: those with the same name, filtered by owner (with an owner: that owner's plus unowned ones; otherwise all with that name), the same rule as the index route."""
    names = mv.object_names()
    return [i for i in names.get(name, []) if owner is None or i.split("|")[2] in (owner, "")]


def ordered_episodes(mv, ids, anchor_node, direction):
    """Mentions -> episodes -> only those in the given direction, nearest to the anchor first. The episode containing the anchor comes first, without the anchor node."""
    t_a = mv.st.node(anchor_node)["t_start"]
    eps = episodes(mv.mentions(ids))
    out = []
    for ep in eps:
        ts = [mv.st.node(n)["t_start"] for n in ep]
        if anchor_node in ep:
            rest = [n for n in ep if n != anchor_node and (direction == "both" or (direction == "after") == (mv.st.node(n)["t_start"] > t_a))]
            if rest:
                out.append((0.0, rest))
            continue
        if direction == "before" and ts[-1] >= t_a or direction == "after" and ts[0] <= t_a:
            continue
        out.append((min(abs(t - t_a) for t in ts), ep))
    return [ep for _, ep in sorted(out, key=lambda x: x[0])]


def expand_flow(llm, mv, querier, question, start, board, obj):
    """start = anchor {node, tag, summary}, obj = {name, owner, direction}, board = the board at the start of the round [{node, note}] (read only)."""
    name = NAMES[querier]
    direction = obj["direction"]
    ids = follow_ids(mv, obj["name"], obj.get("owner"))
    eps = ordered_episodes(mv, ids, start["node"], direction)[:BATCH]
    out = {"added": [], "object": obj["name"], "owner": obj.get("owner"), "direction": direction, "n_shown": len(eps), "by": None, "trace": {}}
    if not eps:
        out["by"] = "exhausted"
        return out
    shown, lab2node, k = [], {}, 0
    for ep in eps:
        row = []
        for nid in ep:
            k += 1
            lab2node[f"n{k}"] = nid
            row.append((f"n{k}", nid))
        shown.append(row)
    user = p_flow_v5(mv, name, question, start, obj["name"], obj.get("owner"), direction, board, shown, ids)
    d = llm.chat_json(system(name, mv.condition), user, "added",
                      max_tokens=SEARCH_MAX_TOKENS, schema=S.flow_pick(list(lab2node)),
                      valid=lambda d: isinstance(d.get("added"), list)
                      and all(isinstance(x, dict) and str(x.get("node")) in lab2node for x in d["added"]))
    out["trace"] = {"episodes": [[n for _, n in r] for r in shown], "out": d}
    if not d:
        out["by"] = "failed"
        return out
    on_board = {b["node"] for b in board}
    for x in d["added"]:
        nid = lab2node[x["node"]]
        if nid not in on_board and nid not in {a["node"] for a in out["added"]}:
            out["added"].append({"node": nid, "note": str(x.get("note") or "").strip()})
    out["by"] = "done"
    return out
