"""anchor.py: find anchors (question -> up to K starting 30-second entries).

  1) Route (one LLM call, plus up to 2 re-requests if the statement breaks the rules): index (a specific object -> target and owner)
     or semantic (anything else -> a statement in the style of the memory entries), plus the question's time expression as an
     absolute time range (both routes). When anchors are searched again, the previous anchors and what is still missing are given.
  2a) Index route (one LLM call): 30-second entries that mention the object's names -> ranked by similarity to the statement -> up to K anchors.
  2b) Semantic route (one LLM call): top 20 entries by statement embedding (at most 3 per 5-minute window) -> up to K anchors.
Output: ([anchor{node, view, tag, summary, raw, why, route, note}], trace). If the index route yields no anchor, the semantic
route is used (with the question text if there is no statement).
"""
import re
import numpy as np
from egowatson import common
from egowatson.config import NAMES
from egowatson.memory.entities import norm, person, _cue_ok
from egowatson.memory.memview import episodes
from egowatson.search import schemas as S
from egowatson.search.schemas import SEARCH_MAX_TOKENS

N_ENTITY_NAMES = 3       # index route: max object names
N_EPISODES = 10          # index route: total episodes
N_SEMANTIC = 20          # candidate 30-second summaries
K_ANCHORS = 3            # max number of anchors
PER_5M = 3               # max candidates per 5-minute window
N_NAMES_MULTI = 3        # names per object when the question names 2+ objects
_JSON_ONE = '"object": "<object or null>", "owner": "<person or null>", "owner_cue": "<expression or null>",'
N_OPT_NAMES = 2          # object names matched per answer option
_OPTOBJ = ("\n\nFor each answer option, give the physical, movable object it names (e.g. \"the red cup\" -> \"red cup\"), or null when it names no such "
           "object, such as a person, a place, a time or an action without an object (\"option_objects\").")
_OPT_SEL = " With answer options, prefer entries that can confirm or rule out an option, found for different options where possible."
_ASKED_RULE = ("- the part the question asks about (who, what, where, when, how many, ...) is not known yet: write it as someone, something, "
               "somewhere, sometime or some, or leave it out if none fits (e.g. why, how); never guess it;")
_ASKED_RULE_OPT = ("- the part the question asks about (who, what, where, when, how many, ...) is what the answer options fill in: write it as [X], "
                   "exactly once, where an option can be put in its place (e.g. \"Who used the screwdriver first?\" -> \"[X] used the screwdriver.\"); "
                   "if no option can be put in that place as words of an entry (e.g. counts such as \"20 times\"), write it as someone, something, "
                   "somewhere, sometime or some instead, or leave it out; never guess it;")
MAX_REWRITE = 2          # max statement rewrites
SELF = {"i", "me", "my", "mine", "myself"}




def system(name, condition):
    return _abl_system_v5(system_v5(name, condition))




def _abl_system_v5(s):
    """Hook for removing prompt sentences about disabled memory components; returns the prompt unchanged."""
    return s




def _retry_block(prev):
    """Retry block for a repeated anchor search: prev = {anchors: [(tag, summary)], missing}."""
    if not prev:
        return ""
    lines = "\n".join(f"{t} {s}" for t, s in prev["anchors"])
    return (f"\n\nA previous search started from these entries, but did not find enough to answer:\n{lines}\n"
            f"Still missing: {prev.get('missing') or 'unspecified'}\nFind different starting points that can lead to what is missing.")








def _first_od(d):
    """First object dict of the route output (the output itself)."""
    return d


def _first_obj(d):
    return _first_od(d).get("object")


def opt_anchor_on(options):
    return bool(False)


def p_route(mv, name, question, prev, feedback=None, options=None):
    if not opt_anchor_on(options):
        return p_route_v5(mv, name, question, prev, feedback)
    fb = (f"\n\nYour previous statement used content words that are not in the question: {', '.join(feedback)}. "
          "Rewrite it without them.") if feedback else ""
    opt = opt_anchor_on(options)
    asked = _ASKED_RULE_OPT if (opt and options and not numeric_options(options)) else _ASKED_RULE
    optobj = _OPTOBJ if opt else ""
    optjson = (', "option_objects": {' + ", ".join(f'"{k}": "<object or null>"' for k in options) + "}") if opt else ""
    head = 'Choose how to find the starting entries for this question.\n- "index": the question is about a specific physical, movable object (e.g. where it is, who has it, what happened to it). Give the object as the question names it. Give its owner only when the question attaches a possessive expression to that object (e.g. "my power bank", "Alice\'s cup", "the bag I bought"), and give that expression as "owner_cue".\n- "semantic": any other question (activities, conversations, people, places, times).\n\nGive "time_range" as the absolute time in which the events the question asks about happened, or null.\n- Give a range only when the question places those events at a specific time (e.g. "last night", "this morning", "on DAY2", "yesterday around noon"). Give null when it does not, or when the time is vague (e.g. "a few days ago", "earlier this week", "recently").\n- Count days back from the current day: "yesterday" is the day before it, "two days ago" the day before that.\n- Make the range generous. Cover a whole part of the day (morning 06:00–12:00, afternoon 12:00–18:00, evening 17:00–24:00), and at least an hour and a half on each side of an approximate clock time.\n- When the question names a period (e.g. "between the first night and the cooking", "since the flowers arrived"), cover all of it.\n- End the range no later than the current time.\n\nAlso rewrite the question as one statement in the style of the memory entries, to be matched against them by meaning:\n- past tense and third person, as the entries are written;'
    return f"""{mv.now_line()}
Question from {name}: {question}{_retry_block(prev)}

{head}
{asked}
- use only the content words (nouns, verbs, adjectives, adverbs, names) of the question; their forms may change (e.g. leave -> left), but add no other content word;
- leave out the time expression.{optobj}{fb}{""}

Return JSON:
{{"why": "...", {'"route": "index|semantic", ' + _JSON_ONE + chr(10) + " "}"time_range": {{"start": "DAY# HH:MM:SS", "end": "DAY# HH:MM:SS"}} or null, "statement": "{'<statement>'}"{optjson}{""}}}"""






def _choose_idx():
    return (f"Choose up to {K_ANCHORS} episodes that matter for the question — different scenes the answer may need, not repeats of one scene — "
            "and in each the one 30-second entry most central to it, with a one-line note of what that entry shows.")


def _choose_sem():
    return (f"Choose up to {K_ANCHORS} entries that matter for the question — different scenes the answer may need, not repeats of one scene — "
            "each with a one-line note of what it shows.")


def p_index_select(mv, name, question, target, owner, eps, prev):
    whose = f" (owner: {owner})" if owner else ""
    blocks = []
    for i, ep in enumerate(eps, 1):
        lines = [f"  {lab} {mv.tag(nid)} {mv.summary(nid)}" for lab, nid in ep]
        blocks.append(f"E{i}\n" + "\n".join(lines))
    return f"""{mv.now_line()}
Question from {name}: {question}{_retry_block(prev)}

The question is about: {target}{whose}.
Episodes in which this object or a similarly named object appears (chronological):
{chr(10).join(blocks)}

{_choose_idx()}

Return JSON:
{{"why": "...", "anchors": [{{"episode": "E#", "node": "n#", "note": "..."}}]}}"""


def p_semantic_select(mv, name, question, cands, prev):
    lines = []
    for lab, nid in cands:
        ppl = ", ".join(mv.persons(nid)) or "-"
        lines.append(f"{lab} {mv.tag(nid)} (people: {ppl}) {mv.summary(nid)}")
    return f"""{mv.now_line()}
Question from {name}: {question}{_retry_block(prev)}

30-second entries found by similarity to the question (chronological):
{chr(10).join(lines)}

{_choose_sem()}

Return JSON:
{{"why": "...", "anchors": [{{"node": "n#", "note": "..."}}]}}"""


# ---------------------------------------------------------------- common
def _anchor(mv, nid, why, route, note=None):
    n = mv.st.node(nid)
    return {"node": nid, "view": n["view"], "tag": mv.tag(nid), "summary": mv.summary(nid), "raw": mv.raw(nid), "why": why, "route": route,
            "note": note}


def _owner(d, question, querier, target):
    """Owner from the route output -> person name or None. The owner cue must appear in the question and be attached to the object."""
    raw = str(d.get("owner") or "").strip()
    if not raw or raw.lower() in ("null", "none"):
        return None
    who = NAMES[querier] if raw.lower() in SELF or raw.lower() == NAMES[querier].lower() else person(raw)
    if who and _cue_ok(d.get("owner_cue"), question, question, target):
        return who
    return None


def _timestamp(s):
    m = re.fullmatch(r"\s*(DAY[1-7])\s+(\d{1,2}:\d{2}:\d{2})\s*", str(s or ""))
    return common.sec(m.group(1), m.group(2)) if m else None


# ---------------------------------------------------------------- route
_FIRST = [(re.compile(r"\b(I|me|myself)\b"), "{n}"), (re.compile(r"\b(my|mine)\b", re.I), "{n}'s")]


_NUMERIC = re.compile(r"^\s*(about\s+|around\s+)?\d|\bago\b|\bDAY\s*\d", re.I)


def numeric_options(options):
    """True if every option is a number or time (e.g. "40g", "3 hours ago", "DAY2 11:00"); such options cannot be matched to entries, so no option statements are made."""
    return all(_NUMERIC.search(str(v)) for v in options.values())


def fill_options(st, options, name):
    """Statement with exactly one [X] -> list of statements with each option put in place of [X].
    Options are cleaned without an LLM: first person (I/me/my/mine/myself) becomes the asker's name, and a leading "Because" is dropped if the statement has "because [X]"."""
    out = []
    for k, v in options.items():
        v = str(v).strip().replace("我", name)
        for pat, rep in _FIRST:
            v = pat.sub(rep.format(n=name), v)
        if re.search(r"\bbecause\s+\[X\]", st, re.I):
            v = re.sub(r"^because\s+", "", v, flags=re.I)
        out.append((k, st.replace("[X]", v)))
    return out


def choose_route(llm, mv, querier, question, prev=None, check_text=None, options=None):
    """Route + target and owner + time range + statement. If the statement has content words not in the question, ask again
    naming those words (up to 2 times); if it still breaks the rule, use the question text. If all calls fail, use the semantic route,
    no time range, and the question text."""
    name = NAMES[querier]
    base = check_text or question                          # new-word check against the question body (without options)
    allowed = all_lemmas(base) | {name.lower()}
    feedback, log = None, []
    for attempt in range(1 + MAX_REWRITE):
        d = llm.chat_json(system(name, mv.condition), p_route(mv, name, question, prev, feedback, options), "route", max_tokens=SEARCH_MAX_TOKENS,
                      schema=(S.route_opt(list(options)) if opt_anchor_on(options) else
                                                             S.ROUTE),
                      valid=lambda d: d.get("route") in ("index", "semantic") and (d["route"] == "semantic" or norm(_first_obj(d)))
                      and _time_range(d.get("time_range"), mv.q) is not False)
        if not d:
            return {"route": "semantic", "why": "route call failed", "target": None, "owner": None, "time_range": None,
                    "statement": base, "rewrite": log}
        tr = _time_range(d.get("time_range"), mv.q)
        if opt_anchor_on(options):                           # both routes: [X] statement + option objects
            st = str(d.get("statement") or "").strip()
            n_x = st.count("[X]")
            new = sorted(content_lemmas(st.replace("[X]", " ")) - allowed) if st else ["(empty)"]
            if n_x > 1:
                new = new + ["[X] more than once"]
            log.append({"statement": st, "new_words": new})
            if (st and not new) or attempt == MAX_REWRITE:
                ok = bool(st and not new)
                target = norm(d.get("object")) if d["route"] == "index" else None
                oo = d.get("option_objects") or {}
                return {"route": d["route"], "why": d.get("why"), "target": target,
                        "owner": _owner(d, question, querier, target) if target else None,
                        "owner_raw": d.get("owner"), "owner_cue": d.get("owner_cue"), "time_range": tr,
                        "statement": (st.replace("[X]", "something") if n_x else st) if ok else base, "rewrite": log,
                        "statement_x": st if (ok and n_x == 1) else None,
                        "opt_statements": fill_options(st, options, name) if (ok and n_x == 1) else None,
                        "option_objects": {k: (norm(v) if isinstance(v, str) and v.strip() else None) for k, v in oo.items()}}
            feedback = new if st else feedback
            continue
        if d["route"] == "index":              # the index route also writes a statement, used to rank its 30-second entries
            target = norm(_first_obj(d))
            st = str(d.get("statement") or "").strip()
            new = sorted(content_lemmas(st) - allowed) if st else ["(empty)"]
            log.append({"statement": st, "new_words": new})
            if (st and not new) or attempt == MAX_REWRITE:
                out = {"route": "index", "why": d.get("why"), "target": target, "owner": _owner(_first_od(d), question, querier, target),
                       "owner_raw": _first_od(d).get("owner"), "owner_cue": _first_od(d).get("owner_cue"), "time_range": tr,
                       "statement": st if (st and not new) else base, "rewrite": log}
                return out
            feedback = new if st else feedback
            continue
        if d["route"] == "index":
            target = norm(d.get("object"))
            return {"route": "index", "why": d.get("why"), "target": target, "owner": _owner(d, question, querier, target),
                    "owner_raw": d.get("owner"), "owner_cue": d.get("owner_cue"), "time_range": tr, "statement": None, "rewrite": log}
        st = str(d.get("statement") or "").strip()
        n_x = st.count("[X]")
        new = sorted(content_lemmas(st.replace("[X]", " ")) - allowed) if st else ["(empty)"]
        if n_x > 1:
            new = new + ["[X] more than once"]
        log.append({"statement": st, "new_words": new})
        if st and not new:
            opt_st = None
            out = {"route": "semantic", "why": d.get("why"), "target": None, "owner": None, "time_range": tr,
                   "statement": st.replace("[X]", "something") if n_x else st, "option_statements": opt_st, "rewrite": log}
            return out
        feedback = new if st else feedback
    return {"route": "semantic", "why": d.get("why"), "target": None, "owner": None, "time_range": tr, "statement": base,
            "rewrite": log + [{"fallback": "question"}]}


# ---------------------------------------------------------------- index route
def candidate_names(mv, emb, embedder, target):
    """Candidate name order: exact name -> direct alias -> name-embedding neighbors (only names mentioned before the query time)."""
    names = mv.object_names()
    order = []
    if target in names:
        order.append(target)
    order += sorted(n for n in mv.alias_neighbors(target) if n in names and n not in order)
    rest = [n for n in names if n not in order and n in emb.o_index]
    if rest:
        sims = emb.name_sims(embedder.doc(target), rest)
        order += [rest[i] for i in np.argsort(-sims)]
    return order, names














def index_route(llm, mv, emb, embedder, querier, question, target, owner, tr=None, prev=None):
    name = NAMES[querier]
    order, names = candidate_names(mv, emb, embedder, target)

    def ment(ids):                                        # with a time range, keep only mentions in nodes starting inside it
        return [m for m in mv.mentions(ids) if tr is None or tr[0] <= m[1] < tr[1]]

    picked, exact_ids, all_ids = [], [], []
    name_trace = None
    for n in order:                                       # owner filter: that owner's items and unowned ones, not other people's
        ids = [i for i in names[n] if owner is None or i.split("|")[2] in (owner, "")]
        ids = [i for i in ids if ment([i])]              # only entities with an exposed mention (within the range)
        if not ids:
            continue
        picked.append(n)
        all_ids += ids
        if n == target and owner:
            exact_ids += [i for i in ids if i.split("|")[2] == owner]
        if len(picked) == N_ENTITY_NAMES:
            break
    if not picked:
        return [], {"names": [], "episodes": []}

    exact_nodes = {nid for nid, _, _ in ment(exact_ids)}
    eps = episodes(ment(all_ids))                  # group the mentions of all entities at once (no duplicate scenes)
    qv = embedder.query(question)
    score = mv.node_scores(emb, qv)
    scored = [(max(score.get(nid, -1.0) for nid in ep), any(nid in exact_nodes for nid in ep), ep) for ep in eps]
    first = sorted([x for x in scored if x[1]], key=lambda x: -x[0])
    other = sorted([x for x in scored if not x[1]], key=lambda x: -x[0])
    chosen = (first + other)[:N_EPISODES]
    chosen.sort(key=lambda x: mv.st.node(x[2][0])["t_start"])     # show in time order

    labels, shown, k = {}, [], 0
    for _, _, ep in chosen:
        row = []
        for nid in ep:
            k += 1
            labels[f"n{k}"] = nid
            row.append((f"n{k}", nid))
        shown.append(row)
    ep_of = {lab: f"E{i}" for i, row in enumerate(shown, 1) for lab, _ in row}

    def valid(d):                                          # 1..K anchors, node inside its episode, one per episode
        xs = d.get("anchors")
        if not isinstance(xs, list) or not 1 <= len(xs) <= K_ANCHORS:
            return False
        if not all(isinstance(x, dict) and x.get("node") in labels and ep_of[x["node"]] == x.get("episode") for x in xs):
            return False
        return len({x["episode"] for x in xs}) == len(xs)

    d = llm.chat_json(system(name, mv.condition), p_index_select(mv, name, question, target, owner, shown, prev), "anchors",
                      max_tokens=SEARCH_MAX_TOKENS, schema=S.anchors_index([f"E{i}" for i in range(1, len(shown) + 1)], list(labels), K_ANCHORS),
                      valid=valid)
    trace = {"names": picked, "name_select": name_trace, "exact_entities": exact_ids, "n_episodes_all": len(eps),
             "episodes": [[nid for _, nid in row] for row in shown], "exact_flags": [x[1] for x in chosen], "select": d}
    if not d:
        return [], trace
    return [_anchor(mv, labels[x["node"]], d.get("why"), "index", x.get("note")) for x in d["anchors"]], trace




# ---------------------------------------------------------------- index route (object names)
# Top N object names (exact name -> alias -> name embedding, owner filter) -> exposed 30-second entries that mention them
# -> top 20 by statement similarity (at most PER_5M per 5-minute window) -> shown with their objects and owners; the LLM picks up to 3 anchors.
N_NAMES_V3 = 5
N_OUT_V3 = 5


def index_names_v3(mv, emb, embedder, target, owner, n=N_NAMES_V3):
    """-> up to n [(name, ids)]. Owner filter: the question owner's items plus unowned ones (all if no owner). Only names with an exposed mention."""
    order, names = candidate_names(mv, emb, embedder, target)
    out = []
    for nm in order:
        ids = [i for i in names[nm] if owner is None or i.split("|")[2] in (owner, "")]
        if ids and mv.mentions(ids):
            out.append((nm, ids))
        if len(out) == n:
            break
    return out




def rank_select_v4(mv, emb, embedder, statement, tr, pool=None, n_out=N_OUT_V3, recent_h=0.0, exclude=None):
    """Shared by both routes: rank exposed 30-second entries (only those in pool, if given) by statement similarity and take N_SEMANTIC,
    at most PER_5M per 5-minute window. With a time range, about half come from inside the range and the rest from all entries.
    -> (picked [nid], info)"""
    rows = emb.exposed(mv.q, mv.views)
    if pool is not None:
        rows = np.array([r for r in rows if emb.v_node[r] in pool], dtype=int)
    if exclude:                                                       # skip anchors and evidence already chosen
        rows = np.array([r for r in rows if emb.v_node[r] not in exclude], dtype=int)
    info = {"n_pool": int(len(rows))}
    if not len(rows):
        return [], info
    order = [int(rows[i]) for i in np.argsort(-emb.node_sims(embedder.query(statement), rows))]
    picked, per = [], {}

    def take(xs, limit):
        for r in xs:
            if len(picked) >= limit:
                break
            key, nid = (emb.v_view[r], int(emb.v_t[r] // 300)), emb.v_node[r]
            if per.get(key, 0) >= PER_5M or nid in picked:
                continue
            per[key] = per.get(key, 0) + 1
            picked.append(nid)
    if tr is not None:                     # half from inside the time range, the rest by similarity from all entries
        ins = [r for r in order if tr[0] <= emb.v_t[r] < tr[1]]
        take(ins, N_SEMANTIC // 2)
        info.update({"mode": "range_half", "n_in": len(ins)})
        take(order, N_SEMANTIC)
    elif tr is not None:
        ins = [r for r in order if tr[0] <= emb.v_t[r] < tr[1]]
        outs = [r for r in order if not tr[0] <= emb.v_t[r] < tr[1]]
        take(ins, N_SEMANTIC - min(n_out, len(outs)))     # in-range first, leaving room for out-of-range entries
        take(outs, N_SEMANTIC)
        take(ins, N_SEMANTIC)
        info.update({"mode": "range", "n_in": len(ins), "n_out": len(outs)})
    elif recent_h:
        take([r for r in order if emb.v_t[r] >= mv.q - recent_h * 3600], N_SEMANTIC // 2)
        info.update({"mode": "recent", "n_recent": len(picked)})
        take(order, N_SEMANTIC)
    else:
        take(order, N_SEMANTIC)
        info["mode"] = "all"
    return picked, info


def index_candidates_v3(mv, emb, embedder, target, owner, statement, tr, n_names=N_NAMES_V3, n_out=N_OUT_V3,
                        recent_h=0.0, exclude=None):
    """-> (picked [nid] up to N_SEMANTIC, objs {nid: [(name, owner)]}, info)."""
    nm = index_names_v3(mv, emb, embedder, target, owner, n_names)
    objs = {}
    for name, ids in nm:
        for i in ids:
            for nid, _, _ in mv.mentions([i]):
                pair = (name, i.split("|")[2])
                if pair not in objs.setdefault(nid, []):
                    objs[nid].append(pair)
    picked, info = rank_select_v4(mv, emb, embedder, statement, tr, set(objs), n_out, recent_h, exclude)
    info["names"] = [n for n, _ in nm]
    return picked, objs, info


def _objects(mv, nid):
    """Objects (name, owner) linked to the exposed view of a 30-second node."""
    v = mv.version(nid)
    if not v:
        return []
    return mv.st.db.execute("SELECT e.name, e.owner FROM mentions m JOIN entities e ON e.id=m.entity "
                            "WHERE m.node=? AND m.created_at=? AND e.type='object' ORDER BY e.name", (nid, v[1])).fetchall()


EXPAND_V4 = """- "flow" follows one object of that entry to its five nearest mention episodes earlier ("before"), later ("after") or on both sides, to trace what happened to that object. Use it when the question is about that object.
- "hier" reads the summaries that contain that entry, from its day down to its 5-minute window, picks one point in them worth checking (its own scene or another time that day), and then reads the 30-second entries of a 5-minute window there. Use it to see what was going on around that moment, such as the situation, the people and the reasons, or to find something that no object leads to."""
#   Expansion descriptions shared by the anchor and aggregate steps.






def anchor_objs_v4(mv, cands):
    """Object labels for each anchor candidate. -> ({n#: [(o#, name, owner)]}, {o#: (nid, name, owner)})"""
    per, glob, k = {}, {}, 0
    for lab, nid in cands:
        per[lab] = []
        for nm, ow in _objects(mv, nid):
            k += 1
            per[lab].append((f"o{k}", nm, ow or ""))
            glob[f"o{k}"] = (nid, nm, ow or "")
    return per, glob


def anchors_with_expand_v4(mv, d, labels, glob, why_route):
    """Anchor output -> anchor list. Each anchor gets expand = {"action": "flow", "object": {name, owner, direction}} or {"action": "hier"}.
    If the flow object does not belong to that anchor, hier is used."""
    out = []
    for x in d["anchors"]:
        nid, e = labels[x["node"]], x.get("expand") or {}
        o = glob.get(e.get("object"))
        if e.get("action") == "flow" and o and o[0] == nid:
            ex = {"action": "flow", "object": {"name": o[1], "owner": o[2], "direction": 'both'}}
        else:
            ex = {"action": "hier"}
        a = _anchor(mv, nid, d.get("why"), why_route, x.get("note"))
        a["expand"] = ex
        out.append(a)
    return out


def _abl_anchor(s):
    """Hook for removing object-related parts of the anchor prompt; returns the prompt unchanged."""
    return s


def p_anchor_select_v4(mv, name, question, cands, head, prev, per=None, tags=None):
    """Anchor selection prompt shared by both routes. head = description of how candidates were gathered. Each anchor also gets its first expansion.
    tags = {n#: option} (which option statement found each candidate); without tags the default prompt is used."""
    per = per if per is not None else anchor_objs_v4(mv, cands)[0]
    if not tags:
        return p_anchor_select_v5(mv, name, question, cands, head, prev, per)
    lines = []
    for lab, nid in cands:
        ppl = ", ".join(mv.persons(nid)) or "-"
        ob = ", ".join(f"{o} {n}" + (f" [{w}]" if w else "") for o, n, w in per[lab]) or "-"
        ff = f"; found for: {tags[lab]}" if tags and tags.get(lab) else ""
        lines.append(f"{lab} {mv.tag(nid)} (people: {ppl}; objects: {ob}{ff}) {mv.summary(nid)}")
    return _abl_anchor(S.nodir(f"""{mv.now_line()}
Question from {name}: {question}{_retry_block(prev)}

{head}
Chronological; each lists the people and the objects (o#) it mentions, with recorded owners in brackets:
{chr(10).join(lines)}

Choose up to {K_ANCHORS} entries that matter for the question — different scenes the answer may need, not repeats of one scene. For each, give a one-line note of what it shows and how to expand it first: "flow" (an object o# of that entry and a direction: before, after or both) or "hier".{_OPT_SEL if tags else ""}
{EXPAND_V4}

Return JSON:
{{"why": "...", "anchors": [{{"node": "n#", "note": "...", "expand": {{"action": "flow", "object": "o#", "direction": "before|after|both"}} or {{"action": "hier"}}}}]}}"""))


def _head_multi(info, statement, objects):
    """Candidate description when the question names two or more objects."""
    about = ", ".join(t + (f" (owner: {ow})" if ow else "") for t, ow in objects)
    h = (f"The question is about: {about}.\n30-second entries that mention one of them or a similarly named object "
         f"({', '.join(info.get('names') or [])}), most similar to \"{statement}\", with a share for each object")
    h += {"range": "; entries within the question's time come first.", "recent": f"; about half of them are from the last {0.0:g} hours before the current time."}.get(info.get("mode"), ".")
    return h




def index_candidates_multi(mv, emb, embedder, objects, statement, tr):
    """Two or more objects: for each object, take N_SEMANTIC // (number of objects) entries by statement similarity from the mentions of its
    N_NAMES_MULTI names (skipping picked nodes, same time and 5-minute rules as rank_select_v4); fill the rest from the union pool. -> (picked, objs, info)"""
    objs, pools, names = {}, [], []
    for t, ow in objects:
        pool = set()
        for nm, ids in index_names_v3(mv, emb, embedder, t, ow, N_NAMES_MULTI):
            names.append(nm)
            for i in ids:
                for nid, _, _ in mv.mentions([i]):
                    pool.add(nid)
                    pair = (nm, i.split("|")[2])
                    if pair not in objs.setdefault(nid, []):
                        objs[nid].append(pair)
        pools.append(pool)
    all_rows = emb.exposed(mv.q, mv.views)
    qv = embedder.query(statement)
    picked, per, got_all = set(), {}, []
    quota = max(1, N_SEMANTIC // len(objects))
    n_out = 1 if tr is not None else 0
    info = {"n_pool": len(set().union(*pools)), "pools": [len(p) for p in pools], "names": names, "objects": [o for o, _ in objects],
            "mode": "range" if tr is not None else "all"}
    for pool in pools:
        rows = np.array([x for x in all_rows if emb.v_node[x] in pool], dtype=int)
        if len(rows):
            got_all += _opt_select(mv, emb, rows, emb.node_sims(qv, rows), tr, quota, n_out, picked, per)
    union = set().union(*pools)
    rows = np.array([x for x in all_rows if emb.v_node[x] in union], dtype=int)
    if len(rows) and len(got_all) < N_SEMANTIC:
        got_all += _opt_select(mv, emb, rows, emb.node_sims(qv, rows), tr, N_SEMANTIC - len(got_all), N_OUT_V3 if tr is not None else 0, picked, per)
    return got_all, objs, info


def index_route_v3(llm, mv, emb, embedder, querier, question, target, owner, statement, tr=None, prev=None, objects=None):
    name = NAMES[querier]
    if objects and len(objects) > 1:                                 # two or more objects
        picked, objs, info = index_candidates_multi(mv, emb, embedder, objects, statement, tr)
    else:
        rq, src = _rank_query(question, statement, prev)
        picked, objs, info = index_candidates_v3(mv, emb, embedder, target, owner, rq, tr, exclude=None)
    trace = {"v3": True, "statement": statement, **info}
    if not picked:
        return [], trace
    picked.sort(key=lambda nid: mv.st.node(nid)["t_start"])        # show in time order
    cands = [(f"n{i}", nid) for i, nid in enumerate(picked, 1)]
    labels = dict(cands)

    def valid(d):
        xs = d.get("anchors")
        return (isinstance(xs, list) and 1 <= len(xs) <= K_ANCHORS and all(isinstance(x, dict) and x.get("node") in labels for x in xs)
                and len({x["node"] for x in xs}) == len(xs))
    head = _head_multi(info, statement, objects) if (objects and len(objects) > 1) else \
        _head_v5(mv, info, rq, target, owner, info.get("names"), src)
    per, glob = anchor_objs_v4(mv, cands)
    d = llm.chat_json(system(name, mv.condition), p_anchor_select_v4(mv, name, question, cands, head, prev, per), "anchors",
                      max_tokens=SEARCH_MAX_TOKENS, schema=S.anchors_v4(list(labels), list(glob), K_ANCHORS), valid=valid)
    trace.update({"candidates": picked, "select": d})
    if not d:
        return [], trace
    return anchors_with_expand_v4(mv, d, labels, glob, "index"), trace


# ---------------------------------------------------------------- semantic route
def _time_range(t, q):
    """None -> None (no range); valid range -> (t0, t1); malformed or ending after the current time -> False."""
    if not t or not isinstance(t, dict):
        return None
    a, b = _timestamp(t.get("start")), _timestamp(t.get("end"))
    if a is None or b is None or not a < b or b > q:
        return False
    return (a, b)


_NLP = None
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}


def _nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    return _NLP


def content_lemmas(text):
    """Content-word lemmas of a statement (nouns, proper nouns, verbs, adjectives, adverbs, numerals; stop words excluded, including someone/something/somewhere/sometime/some)."""
    return {t.lemma_.lower() for t in _nlp()(text) if t.pos_ in CONTENT_POS and not t.is_stop and t.is_alpha}


def all_lemmas(text):
    """Lemmas of all words in the question (allow list; any part of speech, including verbs tagged as stop words such as 'give')."""
    return {t.lemma_.lower() for t in _nlp()(text) if t.is_alpha}


def semantic_route_v4(llm, mv, emb, embedder, querier, question, statement, tr=None, prev=None):
    """Semantic route: same selection (rank_select_v4) and anchor prompt as the index route, with all exposed 30-second entries as the pool."""
    name = NAMES[querier]
    rq, src = _rank_query(question, statement, prev)
    picked, info = rank_select_v4(mv, emb, embedder, rq, tr, exclude=None)
    trace = {"v4": True, "statement": statement, "time_range": tr, **info}
    if not picked:
        return [], trace
    picked.sort(key=lambda nid: mv.st.node(nid)["t_start"])
    cands = [(f"n{i}", nid) for i, nid in enumerate(picked, 1)]
    labels = dict(cands)

    def valid(d):
        xs = d.get("anchors")
        return (isinstance(xs, list) and 1 <= len(xs) <= K_ANCHORS and all(isinstance(x, dict) and x.get("node") in labels for x in xs)
                and len({x["node"] for x in xs}) == len(xs))
    per, glob = anchor_objs_v4(mv, cands)
    d = llm.chat_json(system(name, mv.condition), p_anchor_select_v4(mv, name, question, cands, _head_v5(mv, info, rq, src=src), prev, per),
                      "anchors", max_tokens=SEARCH_MAX_TOKENS, schema=S.anchors_v4(list(labels), list(glob), K_ANCHORS), valid=valid)
    trace.update({"candidates": picked, "select": d})
    if not d:
        return [], trace
    return anchors_with_expand_v4(mv, d, labels, glob, "semantic"), trace


def semantic_route(llm, mv, emb, embedder, querier, question, statement, tr=None, prev=None, plan_statement=None, option_statements=None):
    if not plan_statement and not option_statements:
        return semantic_route_v4(llm, mv, emb, embedder, querier, question, statement or question, tr, prev)
    name = NAMES[querier]
    st = statement or question
    rows = emb.exposed(mv.q, mv.views, *(tr or (None, None)))
    trace = {"statement": st, "time_range": tr, "n_pool": int(len(rows))}
    if not len(rows):
        return [], trace
    picked, per = [], {}

    def take(sims, n):                                     # at most 3 per 5-minute window, skipping picked nodes
        got = 0
        for i in np.argsort(-sims):
            r = rows[i]
            key = (emb.v_view[r], int(emb.v_t[r] // 300))
            if per.get(key, 0) >= PER_5M or emb.v_node[r] in picked:
                continue
            per[key] = per.get(key, 0) + 1
            picked.append(emb.v_node[r]); got += 1
            if got == n:
                break
    if option_statements:                                  # one statement per option: embed all at once and alternate between their rankings (same 5-minute and duplicate rules)
        Sm = emb.node_sims_multi(embedder.queries([s for _, s in option_statements]), rows)
        orders, ptr = [np.argsort(-Sm[:, j]) for j in range(Sm.shape[1])], [0] * Sm.shape[1]
        while len(picked) < N_SEMANTIC and any(p < len(rows) for p in ptr):
            for j, o in enumerate(orders):
                while ptr[j] < len(rows):
                    r = rows[o[ptr[j]]]; ptr[j] += 1
                    key = (emb.v_view[r], int(emb.v_t[r] // 300))
                    if per.get(key, 0) >= PER_5M or emb.v_node[r] in picked:
                        continue
                    per[key] = per.get(key, 0) + 1
                    picked.append(emb.v_node[r]); break
                if len(picked) >= N_SEMANTIC:
                    break
        trace["option_statements"] = option_statements
    elif plan_statement:                                     # half from the question statement, half from the plan statement
        take(emb.node_sims(embedder.query(st), rows), N_SEMANTIC // 2)
        take(emb.node_sims(embedder.query(plan_statement), rows), N_SEMANTIC - len(picked))
        trace["plan_statement"] = plan_statement
    else:
        take(emb.node_sims(embedder.query(st), rows), N_SEMANTIC)
    picked.sort(key=lambda nid: mv.st.node(nid)["t_start"])        # show in time order
    cands = [(f"n{i}", nid) for i, nid in enumerate(picked, 1)]
    labels = dict(cands)
    def valid(d):                                          # 1..K anchors, distinct nodes
        xs = d.get("anchors")
        return (isinstance(xs, list) and 1 <= len(xs) <= K_ANCHORS and all(isinstance(x, dict) and x.get("node") in labels for x in xs)
                and len({x["node"] for x in xs}) == len(xs))

    d = llm.chat_json(system(name, mv.condition), p_semantic_select(mv, name, question, cands, prev), "anchors",
                      max_tokens=SEARCH_MAX_TOKENS, schema=S.anchors_semantic(list(labels), K_ANCHORS), valid=valid)
    trace.update({"candidates": picked, "select": d})
    if not d:
        return [], trace
    return [_anchor(mv, labels[x["node"]], d.get("why"), "semantic", x.get("note")) for x in d["anchors"]], trace


# ---------------------------------------------------------------- entry point
def _opt_select(mv, emb, rows, score, tr, quota, n_out, picked, per):
    """Fill a quota with the rank_select_v4 rules (in-range first / recent half / PER_5M per 5-minute window), skipping already picked nodes."""
    order = [int(rows[i]) for i in np.argsort(-score)]
    got = []

    def take(xs, limit):
        for r in xs:
            if len(got) >= limit:
                break
            key, nid = (emb.v_view[r], int(emb.v_t[r] // 300)), emb.v_node[r]
            if per.get(key, 0) >= PER_5M or nid in picked:
                continue
            per[key] = per.get(key, 0) + 1
            picked.add(nid)
            got.append(nid)
    if tr is not None:
        ins = [r for r in order if tr[0] <= emb.v_t[r] < tr[1]]
        outs = [r for r in order if not tr[0] <= emb.v_t[r] < tr[1]]
        take(ins, quota - min(n_out, len(outs)))
        take(outs, quota)
        take(ins, quota)
    else:
        take(order, quota)
    return got


def _opt_head(r, names, mode):
    stx = r["statement_x"]
    if r.get("target"):
        whose = f" (owner: {r['owner']})" if r.get("owner") else ""
        h = (f"The question is about: {r['target']}{whose}.\n30-second entries that mention it, an object named in an option or a similarly named object "
             f"({', '.join(names)}). For each answer option, the five most similar to \"{stx}\" with that option in place of [X], without repeats")
    else:
        h = (f"For each answer option, the five 30-second entries most similar to \"{stx}\" with that option in place of [X], without repeats, "
             "among the entries that mention the object the option names when it names one")
    h += {"range": "; entries within the question's time come first.", "recent": f"; about half of them are from the last {0.0:g} hours before the current time."}.get(mode, ".")
    return h + " Each entry shows the option it was found for."


def opt_route_v4(llm, mv, emb, embedder, querier, question, r, prev=None):
    """Pool for option k = mentions of the question's objects and of option k's objects (all exposed 30-second entries if neither; if the pool is smaller
    than the quota, the rest comes from all entries). For each option, take N_SEMANTIC // (number of options) by similarity to its [X] statement."""
    name, tr = NAMES[querier], r["time_range"]
    qpool, names = set(), []
    if r.get("target"):
        for nm, ids in index_names_v3(mv, emb, embedder, r["target"], r.get("owner")):
            names.append(nm)
            for i in ids:
                qpool |= {nid for nid, _, _ in mv.mentions([i])}
    all_rows = emb.exposed(mv.q, mv.views)
    sts = r["opt_statements"]
    quota = max(1, N_SEMANTIC // len(sts))
    picked, per, found_for, info = set(), {}, {}, {"pools": {}}
    for k, st in sts:
        opool = set()
        ob = (r.get("option_objects") or {}).get(k)
        if ob:
            for nm, ids in index_names_v3(mv, emb, embedder, ob, None, N_OPT_NAMES):
                if nm not in names:
                    names.append(nm)
                for i in ids:
                    opool |= {nid for nid, _, _ in mv.mentions([i])}
        pool = qpool | opool
        rows = np.array([x for x in all_rows if emb.v_node[x] in pool], dtype=int) if pool else all_rows
        info["pools"][k] = int(len(rows))
        if not len(rows):
            continue
        qv = embedder.query(st)
        got = _opt_select(mv, emb, rows, emb.node_sims(qv, rows), tr, quota, 1 if tr else 0, picked, per)
        if pool and len(got) < quota:                             # small object pool: fill the rest of the quota from all entries with the same statement
            got += _opt_select(mv, emb, all_rows, emb.node_sims(qv, all_rows), tr, quota - len(got), 1 if tr else 0, picked, per)
        for nid in got:
            found_for[nid] = k
    mode = "range" if tr is not None else "all"
    trace = {"opt": True, "statements": sts, "option_objects": r.get("option_objects"), "names": names, "mode": mode, **info,
             "candidates": sorted(found_for, key=lambda n: mv.st.node(n)["t_start"]), "found_for": found_for}
    if not found_for:
        return [], trace
    cands = [(f"n{i}", nid) for i, nid in enumerate(trace["candidates"], 1)]
    labels = dict(cands)
    tags = {lab: found_for[nid] for lab, nid in cands}

    def valid(d):
        xs = d.get("anchors")
        return (isinstance(xs, list) and 1 <= len(xs) <= K_ANCHORS and all(isinstance(x, dict) and x.get("node") in labels for x in xs)
                and len({x["node"] for x in xs}) == len(xs))
    per_o, glob = anchor_objs_v4(mv, cands)
    d = llm.chat_json(system(name, mv.condition), p_anchor_select_v4(mv, name, question, cands, _opt_head(r, names, mode), prev, per_o, tags),
                      "anchors", max_tokens=SEARCH_MAX_TOKENS, schema=S.anchors_v4(list(labels), list(glob), K_ANCHORS), valid=valid)
    trace["select"] = d
    if not d:
        return [], trace
    return anchors_with_expand_v4(mv, d, labels, glob, r["route"]), trace


# ---------------------------------------------------------------- search prompts
# Each step is a separate call, so each prompt (system + user) must explain all its terms, labels and references on its own.
V5_ROUNDS = 3   # same as agent.MAX_ROUNDS (kept here to avoid a circular import)
_NUM_V5 = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def system_v5(name, condition):
    w = getattr(condition, "wearer", None)   # another housemate's assistant searches its own user's (w) memory for name's question
    owner = w if (w and w != name and condition != "multi") else name
    if condition == "multi":
        cam = "the wearable cameras of all six housemates; each time tag also names whose camera it is"
        me = (f"\"I\" in a (saw) line refers to the wearer of that camera, and \"I\", \"me\" and \"my\" in the question refer to {name}. "
              "The summaries call people by name.")
    elif owner != name:
        cam = f"{owner}'s wearable camera"
        me = f"\"I\" in the (saw) lines refers to {owner}, and \"I\", \"me\" and \"my\" in the question refer to {name}. The summaries call {owner} by name."
    else:
        cam = f"{name}'s wearable camera"
        me = f"\"I\" in the (saw) lines and \"I\", \"me\" and \"my\" in the question refer to {name}. The summaries call {name} by name."
    return f"""You search {owner}'s memory to answer {name}'s question about past events. The search runs as separate steps. Each step is a separate request like this one, and its text contains everything it needs from the earlier steps.

MEMORY
- Records: lines from {cam}. A line marked (saw) describes what the wearer saw and did, and a line marked (said) is speech with the speaker's name.
- 30-second summaries: one for each 30-second window, written from the records of that window. Each lists the people and the objects it mentions.
- 5-minute, 30-minute, 3-hour and day summaries: each summarizes the summaries of the level below as a list of events, each event with its time span.
- Every summary and record line is tagged with its time, e.g. [DAY3 13:20:00–13:20:30].
- {me}
- Summaries may omit or blur details of the records. When they disagree, trust the records.
- An object has an owner only when the records attach a possessive expression to it (e.g. "her cup", "the bag I bought"). Holding or using an object does not make someone its owner, and an object without an owner may still belong to someone.
- The object index lists, for each object, the 30-second summaries that mention it.
- The current time is the time of the question. The memory holds only what happened before it.

SEARCH
{_search_steps_v5()}
3. Expand: each anchor is expanded once. A flow expansion ("flow") follows one of the anchor's objects through the object index. A hierarchical expansion ("hier") reads the summaries above the anchor and then the 30-second summaries of one 5-minute window. Each expansion returns 30-second summaries as candidates, each with a one-line note of what it shows.
4. Aggregate: the candidates are kept or dropped, and the evidence is judged. Kept candidates join the evidence. If the evidence does not suffice, the kept candidates become the anchors of the next round, each with an expansion. If a round finds no new candidate, its anchors may be expanded again in another way.
Expand and Aggregate form a round. Each set of anchors chosen in the Anchor step gets up to {_NUM_V5.get(V5_ROUNDS, V5_ROUNDS)} rounds. {'If the evidence still does not suffice, anchors are chosen again once, given what is missing.'}
5. Answer: the answer is written only from the evidence, that is, the anchors and the kept candidates, each with its records and note. A note therefore states in one line the fact that its summary shows.
- The answer must hold at the current time. The latest relevant record before the current time often decides it, and the event that the question asks about may not have finished yet.

OUTPUT
- Reply with a single JSON object exactly in the requested format, and nothing else. Put your reasoning in "why" first. Keep "why" to at most three sentences."""


def _search_steps_v5():
    """System prompt description of search steps 1 and 2."""
    return ("1. Route: the question is rewritten as a statement in the style of the summaries, together with the object it asks about and the time it refers to, if any.\n"
            f"2. Anchor: up to {_NUM_V5.get(K_ANCHORS, K_ANCHORS)} 30-second summaries that match the statement are chosen as anchors, each with its first expansion.")












def _retry_block_v5(prev, step):
    """Retry block for a repeated anchor search. step = "route" | "anchor"."""
    if not prev:
        return ""
    lines = "\n".join(f"{t} {s}" for t, s in prev["anchors"])
    goal = ("Write the route, statement and time range so that the next step can find different anchors that lead to what is missing."
            if step == "route" else
            "Write the route and time range so that the next step can find different anchors that lead to what is missing."
            if step == "route_q" else "Choose different anchors that can lead to what is missing.")
    return (f"\n\nANCHORS CHOSEN BEFORE\nAnchors were already chosen once for this question, and the rounds from them did not find enough evidence. "
            f"These were the anchors:\n{lines}\nWhat is still missing: {prev.get('missing') or 'not stated'}\n{goal}")




def _abl_route_v5(s):
    """Hook for the route prompt without the object index; returns the prompt unchanged."""
    return s


def p_route_v5(mv, name, question, prev, feedback=None):
    fb = (f"\n\nA statement written for this question before used content words that are not in the question: {', '.join(feedback)}. "
          "Write the statement without them.") if feedback else ""
    return _abl_route_v5(f"""{mv.now_line()}
Question from {name}: {question}{_retry_block_v5(prev, "route")}

TASK
This is the Route step. Choose how the anchors will be found ("route"), give the time the question refers to ("time_range"), and rewrite the question as a statement ("statement").

"route":
- "index": the question is about a specific physical, movable object (e.g. where it is, who has it, what happened to it). The next step looks up this object in the object index and chooses anchors among the 30-second summaries that mention it or an object with a similar name. Give the object as the question names it ("object"). Give its owner ("owner") only when the question attaches a possessive expression to that object (e.g. "my power bank", "Alice's cup", "the bag I bought"), and give that expression as "owner_cue".
- "semantic": any other question (activities, conversations, people, places, times). The next step chooses anchors among all 30-second summaries before the current time. Give null for "object", "owner" and "owner_cue".

"time_range": the absolute time in which the events the question asks about happened, or null. {'About half of the 30-second summaries shown to the next step come from this range.'}
- Give a range only when the question places those events at a specific time (e.g. "last night", "this morning", "on DAY2", "yesterday around noon"). Give null when it does not, or when the time is vague (e.g. "a few days ago", "earlier this week", "recently").
- Count days back from the current day: "yesterday" is the day before it, "two days ago" the day before that.
- Make the range generous. Cover a whole part of the day (morning 06:00–12:00, afternoon 12:00–18:00, evening 17:00–24:00), and at least an hour and a half on each side of an approximate clock time.
- When the question names a period (e.g. "between the first night and the cooking", "since the flowers arrived"), cover all of it.
- End the range no later than the current time.

"statement": the question rewritten as one statement in the style of the summaries. The next step ranks 30-second summaries by how similar in meaning they are to it.
- past tense and third person, as the summaries are written;
{_ASKED_RULE}
- use only the content words (nouns, verbs, adjectives, adverbs, names) of the question; their forms may change (e.g. leave -> left), but add no other content word;
- leave out the time expression.{fb}

Return JSON:
{{"why": "...", "route": "index|semantic", {_JSON_ONE}
 "time_range": {{"start": "DAY# HH:MM:SS", "end": "DAY# HH:MM:SS"}} or null, "statement": "<statement>"}}""")




def _rank_query(question, statement, prev):
    """-> (text used to rank candidates, name used for it in the header)."""
    return (statement, "statement")




def _sim_to(src, text):
    return "the question" if src == "question" else f'the {src} "{text}"'


def _head_v5(mv, info, statement, target=None, owner=None, names=None, src="statement"):
    mode = {"range": "; most of them are from the time the question refers to",
            "range_half": "; about half of them are from the time the question refers to",
            "recent": f"; about half of them are from the last {0.0:g} hours before the current time"}.get(info.get("mode"), "")
    if target:
        whose = f" (owner: {owner})" if owner else ""
        return (f"The question is about: {target}{whose}. These are the 30-second summaries that mention it or an object with a similar name "
                f"({', '.join(names or [])}) in the object index, chosen by how similar in meaning they are to {_sim_to(src, statement)}{mode}. "
                "They are listed in time order.")
    return (f"These are the 30-second summaries before the current time that are most similar in meaning to {_sim_to(src, statement)}{mode}. "
            "They are listed in time order.")


def expansion_block_v5(stage):
    """Expansion description. stage = "anchor" (criterion: the question) | "aggregate" (criterion: what is missing)."""
    nodir = True
    obj = "one of the anchor's objects (o#)" + ("" if nodir else ' and a direction ("before", "after" or "both")')
    near = "the episodes nearest in time to the anchor" + ("" if nodir else " in the chosen direction")
    crit = ('Choose "flow" when the question is about what happened to one of the anchor\'s objects, and "hier" when it is about what was going on '
            "around the anchor, such as the situation, the people and the reasons." if stage == "anchor" else
            'Choose "flow" when what is missing is what happened to one of the anchor\'s objects, and "hier" when it is what was going on '
            "around the anchor, such as the situation, the people and the reasons.")
    return _abl_expansion_v5(f"""Each anchor is then expanded as chosen:
- "flow" (flow expansion) takes {obj}. A later step collects every 30-second summary before the current time that mentions this object, on any day, and groups them into episodes that span at most 5 minutes. It shows {near}, up to five, each summary with its record lines that mention the object. It then picks the summaries that bear on the question as candidates.
- "hier" (hierarchical expansion) takes no object. A later step reads the summaries above the anchor, from its day summary down to its 5-minute summary, and picks a timestamp to check, in the anchor's scene or at another time that day. A second step picks one of the 5-minute windows in the 30-minute window containing that timestamp. A third step reads every 30-second summary of that window with its records and picks those that bear on the question as candidates.
Each candidate comes with a one-line note of what it shows, and the Aggregate step decides which candidates to keep.
{crit}""")


def _abl_expansion_v5(s):
    """Hook for removing parts of the expansion description; returns it unchanged."""
    return s


def _expand_json_v5():
    return ('{"action": "flow", "object": "o#"}'
            + ' or {"action": "hier"}')


def _abl_anchor_v5(s):
    """Hook for removing object-related parts of the anchor prompt; returns it unchanged."""
    return s


def p_anchor_select_v5(mv, name, question, cands, head, prev, per):
    lines = []
    for lab, nid in cands:
        ppl = ", ".join(mv.persons(nid)) or "-"
        ob = ", ".join(f"{o} {n}" + (f" [{w}]" if w else "") for o, n, w in per[lab]) or "-"
        lines.append(f"{lab} {mv.tag(nid)} (people: {ppl}; objects: {ob}) {mv.summary(nid)}")
    return _abl_anchor_v5(f"""{mv.now_line()}
Question from {name}: {question}{_retry_block_v5(prev, "anchor")}

30-SECOND SUMMARIES
{head}
Each line gives a label (n#), the time, the people and the objects (o#) the summary mentions, with recorded owners in brackets, and then the summary.
{chr(10).join(lines)}

TASK
This is the Anchor step. Choose up to {K_ANCHORS} of these summaries as anchors: summaries that matter for the question and show different scenes the answer may need, not repeats of one scene. For each anchor, give a one-line note of what it shows ("note") and its first expansion ("expand").
{expansion_block_v5("anchor")}

Return JSON:
{{"why": "...", "anchors": [{{"node": "n#", "note": "...", "expand": {_expand_json_v5()}}}]}}""")


def find_anchors(llm, mv, emb, embedder, querier, question, prev=None, check_text=None, options=None):
    """prev = {anchors: [(tag, summary)], missing} for a repeated search. check_text = text for the new-word check (default: question). -> ([anchor] (0..K), trace)."""
    r = choose_route(llm, mv, querier, question, prev, check_text, options)
    trace = {"route": r}
    if r.get("opt_statements"):                                   # option statements (falls back to the routes below if none)
        a, t = opt_route_v4(llm, mv, emb, embedder, querier, question, r, prev)
        trace["opt"] = t
        if a:
            return a, trace
    if r["route"] == "index":
        a, t = index_route_v3(llm, mv, emb, embedder, querier, question, r["target"], r["owner"],
                              r.get("statement") or check_text or question, r["time_range"], prev, objects=r.get("objects"))
        trace["index"] = t
        if a:
            return a, trace
    elif r["route"] == "index":
        a, t = index_route(llm, mv, emb, embedder, querier, question, r["target"], r["owner"], r["time_range"], prev)
        trace["index"] = t
        if a:
            return a, trace
    a, t = semantic_route(llm, mv, emb, embedder, querier, question, r.get("statement") or check_text or question, r["time_range"], prev,
                          plan_statement=r.get("plan_statement"), option_statements=r.get("option_statements"))
    trace["semantic"] = t
    return a, trace
