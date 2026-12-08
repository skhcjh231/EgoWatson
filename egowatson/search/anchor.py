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
from egowatson.search import schemas as S
from egowatson.search.schemas import SEARCH_MAX_TOKENS

N_SEMANTIC = 20          # candidate 30-second summaries
K_ANCHORS = 3            # max number of anchors
PER_5M = 3               # max candidates per 5-minute window
_JSON_ONE = '"object": "<object or null>", "owner": "<person or null>", "owner_cue": "<expression or null>",'
_ASKED_RULE = ("- the part the question asks about (who, what, where, when, how many, ...) is not known yet: write it as someone, something, "
               "somewhere, sometime or some, or leave it out if none fits (e.g. why, how); never guess it;")
MAX_REWRITE = 2          # max statement rewrites
SELF = {"i", "me", "my", "mine", "myself"}


def system(name, condition):
    return system_text(name, condition)


def _first_od(d):
    """First object dict of the route output (the output itself)."""
    return d


def _first_obj(d):
    return _first_od(d).get("object")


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


def choose_route(llm, mv, querier, question, prev=None, check_text=None, options=None):
    """Route + target and owner + time range + statement. If the statement has content words not in the question, ask again
    naming those words (up to 2 times); if it still breaks the rule, use the question text. If all calls fail, use the semantic route,
    no time range, and the question text."""
    name = NAMES[querier]
    base = check_text or question                          # new-word check against the question body (without options)
    allowed = all_lemmas(base) | {name.lower()}
    feedback, log = None, []
    for attempt in range(1 + MAX_REWRITE):
        d = llm.chat_json(system(name, mv.condition), p_route(mv, name, question, prev, feedback), "route", max_tokens=SEARCH_MAX_TOKENS,
                      schema=S.ROUTE,
                      valid=lambda d: d.get("route") in ("index", "semantic") and (d["route"] == "semantic" or norm(_first_obj(d)))
                      and _time_range(d.get("time_range"), mv.q) is not False)
        if not d:
            return {"route": "semantic", "why": "route call failed", "target": None, "owner": None, "time_range": None,
                    "statement": base, "rewrite": log}
        tr = _time_range(d.get("time_range"), mv.q)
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
        st = str(d.get("statement") or "").strip()
        n_x = st.count("[X]")
        new = sorted(content_lemmas(st.replace("[X]", " ")) - allowed) if st else ["(empty)"]
        if n_x > 1:
            new = new + ["[X] more than once"]
        log.append({"statement": st, "new_words": new})
        if st and not new:
            out = {"route": "semantic", "why": d.get("why"), "target": None, "owner": None, "time_range": tr,
                   "statement": st.replace("[X]", "something") if n_x else st, "rewrite": log}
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


# ---------------------------------------------------------------- index route (object names)
# Top N object names (exact name -> alias -> name embedding, owner filter) -> exposed 30-second entries that mention them
# -> top 20 by statement similarity (at most PER_5M per 5-minute window) -> shown with their objects and owners; the LLM picks up to 3 anchors.
N_NAMES = 5
N_OUT = 5


def index_names(mv, emb, embedder, target, owner, n=N_NAMES):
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


def rank_select(mv, emb, embedder, statement, tr, pool=None, n_out=N_OUT, recent_h=0.0, exclude=None):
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


def index_candidates(mv, emb, embedder, target, owner, statement, tr, n_names=N_NAMES, n_out=N_OUT,
                        recent_h=0.0, exclude=None):
    """-> (picked [nid] up to N_SEMANTIC, objs {nid: [(name, owner)]}, info)."""
    nm = index_names(mv, emb, embedder, target, owner, n_names)
    objs = {}
    for name, ids in nm:
        for i in ids:
            for nid, _, _ in mv.mentions([i]):
                pair = (name, i.split("|")[2])
                if pair not in objs.setdefault(nid, []):
                    objs[nid].append(pair)
    picked, info = rank_select(mv, emb, embedder, statement, tr, set(objs), n_out, recent_h, exclude)
    info["names"] = [n for n, _ in nm]
    return picked, objs, info


def _objects(mv, nid):
    """Objects (name, owner) linked to the exposed view of a 30-second node."""
    v = mv.version(nid)
    if not v:
        return []
    return mv.st.db.execute("SELECT e.name, e.owner FROM mentions m JOIN entities e ON e.id=m.entity "
                            "WHERE m.node=? AND m.created_at=? AND e.type='object' ORDER BY e.name", (nid, v[1])).fetchall()


EXPAND = """- "flow" follows one object of that entry to its five nearest mention episodes earlier ("before"), later ("after") or on both sides, to trace what happened to that object. Use it when the question is about that object.
- "hier" reads the summaries that contain that entry, from its day down to its 5-minute window, picks one point in them worth checking (its own scene or another time that day), and then reads the 30-second entries of a 5-minute window there. Use it to see what was going on around that moment, such as the situation, the people and the reasons, or to find something that no object leads to."""
#   Expansion descriptions shared by the anchor and aggregate steps.


def anchor_objs(mv, cands):
    """Object labels for each anchor candidate. -> ({n#: [(o#, name, owner)]}, {o#: (nid, name, owner)})"""
    per, glob, k = {}, {}, 0
    for lab, nid in cands:
        per[lab] = []
        for nm, ow in _objects(mv, nid):
            k += 1
            per[lab].append((f"o{k}", nm, ow or ""))
            glob[f"o{k}"] = (nid, nm, ow or "")
    return per, glob


def anchors_with_expand(mv, d, labels, glob, why_route):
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


def index_route(llm, mv, emb, embedder, querier, question, target, owner, statement, tr=None, prev=None):
    name = NAMES[querier]
    rq, src = _rank_query(question, statement, prev)
    picked, objs, info = index_candidates(mv, emb, embedder, target, owner, rq, tr, exclude=None)
    trace = {"statement": statement, **info}
    if not picked:
        return [], trace
    picked.sort(key=lambda nid: mv.st.node(nid)["t_start"])        # show in time order
    cands = [(f"n{i}", nid) for i, nid in enumerate(picked, 1)]
    labels = dict(cands)

    def valid(d):
        xs = d.get("anchors")
        return (isinstance(xs, list) and 1 <= len(xs) <= K_ANCHORS and all(isinstance(x, dict) and x.get("node") in labels for x in xs)
                and len({x["node"] for x in xs}) == len(xs))
    head = _candidates_head(mv, info, rq, target, owner, info.get("names"), src)
    per, glob = anchor_objs(mv, cands)
    d = llm.chat_json(system(name, mv.condition), p_anchor_select(mv, name, question, cands, head, prev, per), "anchors",
                      max_tokens=SEARCH_MAX_TOKENS, schema=S.anchor_schema(list(labels), list(glob), K_ANCHORS), valid=valid)
    trace.update({"candidates": picked, "select": d})
    if not d:
        return [], trace
    return anchors_with_expand(mv, d, labels, glob, "index"), trace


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


def semantic_route(llm, mv, emb, embedder, querier, question, statement, tr=None, prev=None):
    """Semantic route: same selection (rank_select) and anchor prompt as the index route, with all exposed 30-second entries as the pool."""
    name = NAMES[querier]
    rq, src = _rank_query(question, statement, prev)
    picked, info = rank_select(mv, emb, embedder, rq, tr, exclude=None)
    trace = {"statement": statement, "time_range": tr, **info}
    if not picked:
        return [], trace
    picked.sort(key=lambda nid: mv.st.node(nid)["t_start"])
    cands = [(f"n{i}", nid) for i, nid in enumerate(picked, 1)]
    labels = dict(cands)

    def valid(d):
        xs = d.get("anchors")
        return (isinstance(xs, list) and 1 <= len(xs) <= K_ANCHORS and all(isinstance(x, dict) and x.get("node") in labels for x in xs)
                and len({x["node"] for x in xs}) == len(xs))
    per, glob = anchor_objs(mv, cands)
    d = llm.chat_json(system(name, mv.condition), p_anchor_select(mv, name, question, cands, _candidates_head(mv, info, rq, src=src), prev, per),
                      "anchors", max_tokens=SEARCH_MAX_TOKENS, schema=S.anchor_schema(list(labels), list(glob), K_ANCHORS), valid=valid)
    trace.update({"candidates": picked, "select": d})
    if not d:
        return [], trace
    return anchors_with_expand(mv, d, labels, glob, "semantic"), trace


# ---------------------------------------------------------------- search prompts
# Each step is a separate call, so each prompt (system + user) must explain all its terms, labels and references on its own.
ROUNDS_PER_SET = 3   # same as agent.MAX_ROUNDS (kept here to avoid a circular import)
_NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def system_text(name, condition):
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
{_search_steps()}
3. Expand: each anchor is expanded once. A flow expansion ("flow") follows one of the anchor's objects through the object index. A hierarchical expansion ("hier") reads the summaries above the anchor and then the 30-second summaries of one 5-minute window. Each expansion returns 30-second summaries as candidates, each with a one-line note of what it shows.
4. Aggregate: the candidates are kept or dropped, and the evidence is judged. Kept candidates join the evidence. If the evidence does not suffice, the kept candidates become the anchors of the next round, each with an expansion. If a round finds no new candidate, its anchors may be expanded again in another way.
Expand and Aggregate form a round. Each set of anchors chosen in the Anchor step gets up to {_NUM.get(ROUNDS_PER_SET, ROUNDS_PER_SET)} rounds. {'If the evidence still does not suffice, anchors are chosen again once, given what is missing.'}
5. Answer: the answer is written only from the evidence, that is, the anchors and the kept candidates, each with its records and note. A note therefore states in one line the fact that its summary shows.
- The answer must hold at the current time. The latest relevant record before the current time often decides it, and the event that the question asks about may not have finished yet.

OUTPUT
- Reply with a single JSON object exactly in the requested format, and nothing else. Put your reasoning in "why" first. Keep "why" to at most three sentences."""


def _search_steps():
    """System prompt description of search steps 1 and 2."""
    return ("1. Route: the question is rewritten as a statement in the style of the summaries, together with the object it asks about and the time it refers to, if any.\n"
            f"2. Anchor: up to {_NUM.get(K_ANCHORS, K_ANCHORS)} 30-second summaries that match the statement are chosen as anchors, each with its first expansion.")


def _retry_block(prev, step):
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


def p_route(mv, name, question, prev, feedback=None):
    fb = (f"\n\nA statement written for this question before used content words that are not in the question: {', '.join(feedback)}. "
          "Write the statement without them.") if feedback else ""
    return f"""{mv.now_line()}
Question from {name}: {question}{_retry_block(prev, "route")}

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
 "time_range": {{"start": "DAY# HH:MM:SS", "end": "DAY# HH:MM:SS"}} or null, "statement": "<statement>"}}"""


def _rank_query(question, statement, prev):
    """-> (text used to rank candidates, name used for it in the header)."""
    return (statement, "statement")


def _sim_to(src, text):
    return "the question" if src == "question" else f'the {src} "{text}"'


def _candidates_head(mv, info, statement, target=None, owner=None, names=None, src="statement"):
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


def expansion_block(stage):
    """Expansion description. stage = "anchor" (criterion: the question) | "aggregate" (criterion: what is missing)."""
    nodir = True
    obj = "one of the anchor's objects (o#)" + ("" if nodir else ' and a direction ("before", "after" or "both")')
    near = "the episodes nearest in time to the anchor" + ("" if nodir else " in the chosen direction")
    crit = ('Choose "flow" when the question is about what happened to one of the anchor\'s objects, and "hier" when it is about what was going on '
            "around the anchor, such as the situation, the people and the reasons." if stage == "anchor" else
            'Choose "flow" when what is missing is what happened to one of the anchor\'s objects, and "hier" when it is what was going on '
            "around the anchor, such as the situation, the people and the reasons.")
    return f"""Each anchor is then expanded as chosen:
- "flow" (flow expansion) takes {obj}. A later step collects every 30-second summary before the current time that mentions this object, on any day, and groups them into episodes that span at most 5 minutes. It shows {near}, up to five, each summary with its record lines that mention the object. It then picks the summaries that bear on the question as candidates.
- "hier" (hierarchical expansion) takes no object. A later step reads the summaries above the anchor, from its day summary down to its 5-minute summary, and picks a timestamp to check, in the anchor's scene or at another time that day. A second step picks one of the 5-minute windows in the 30-minute window containing that timestamp. A third step reads every 30-second summary of that window with its records and picks those that bear on the question as candidates.
Each candidate comes with a one-line note of what it shows, and the Aggregate step decides which candidates to keep.
{crit}"""


def _expand_json():
    return ('{"action": "flow", "object": "o#"}'
            + ' or {"action": "hier"}')


def p_anchor_select(mv, name, question, cands, head, prev, per):
    lines = []
    for lab, nid in cands:
        ppl = ", ".join(mv.persons(nid)) or "-"
        ob = ", ".join(f"{o} {n}" + (f" [{w}]" if w else "") for o, n, w in per[lab]) or "-"
        lines.append(f"{lab} {mv.tag(nid)} (people: {ppl}; objects: {ob}) {mv.summary(nid)}")
    return f"""{mv.now_line()}
Question from {name}: {question}{_retry_block(prev, "anchor")}

30-SECOND SUMMARIES
{head}
Each line gives a label (n#), the time, the people and the objects (o#) the summary mentions, with recorded owners in brackets, and then the summary.
{chr(10).join(lines)}

TASK
This is the Anchor step. Choose up to {K_ANCHORS} of these summaries as anchors: summaries that matter for the question and show different scenes the answer may need, not repeats of one scene. For each anchor, give a one-line note of what it shows ("note") and its first expansion ("expand").
{expansion_block("anchor")}

Return JSON:
{{"why": "...", "anchors": [{{"node": "n#", "note": "...", "expand": {_expand_json()}}}]}}"""


def find_anchors(llm, mv, emb, embedder, querier, question, prev=None, check_text=None, options=None):
    """prev = {anchors: [(tag, summary)], missing} for a repeated search. check_text = text for the new-word check (default: question). -> ([anchor] (0..K), trace)."""
    r = choose_route(llm, mv, querier, question, prev, check_text, options)
    trace = {"route": r}
    if r["route"] == "index":
        a, t = index_route(llm, mv, emb, embedder, querier, question, r["target"], r["owner"],
                              r.get("statement") or check_text or question, r["time_range"], prev)
        trace["index"] = t
        if a:
            return a, trace
    a, t = semantic_route(llm, mv, emb, embedder, querier, question, r.get("statement") or check_text or question, r["time_range"], prev)
    trace["semantic"] = t
    return a, trace
