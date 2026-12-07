"""schemas.py — JSON schemas for the search calls (enforced by vLLM when llm.JSON_MODE="schema"). Every schema puts "why" (the reasoning) first.
Labels (E#, n#, c#, o#, w#) are restricted by enum to those shown in that call, so the model cannot invent labels.
"""
SEARCH_MAX_TOKENS = 4096   # output token limit for search calls (smaller limits truncate outputs)

OPT_STATES = ["supported", "ruled out", "open"]


def option_labels(question):
    """Parse the 'Options:' lines appended by agent.with_options into ['A', 'B', ...] ([] if there are no options)."""
    i = question.find("\nOptions:\n")
    if i < 0:
        return []
    return [ln[0] for ln in question[i + 10:].split("\n") if len(ln) > 2 and ln[1] == "." and ln[0].isalpha()]




_NODIR_SUBS = [('"flow" (an object o# of that entry and a direction: before, after or both)', '"flow" (an object o# of that entry)'),
               ('{"action": "flow", "object": "o#", "direction": "before|after|both"}', '{"action": "flow", "object": "o#"}'),
               ('to its five nearest mention episodes earlier ("before"), later ("after") or on both sides,', 'to the five mention episodes nearest to it, before or after it,')]


def nodir(text):
    """Remove the direction wording from the prompts that choose an expansion."""
    for a, b in _NODIR_SUBS:
        text = text.replace(a, b)
    return text






STR = {"type": "string"}
NSTR = {"type": ["string", "null"]}
BOOL = {"type": "boolean"}


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def enum(values):
    return {"type": "string", "enum": list(values)}




def arr(item, lo=None, hi=None):
    a = {"type": "array", "items": item}
    if lo is not None:
        a["minItems"] = lo
    if hi is not None:
        a["maxItems"] = hi
    return a


def flow_opt(labels):
    """The flow value of an expansion choice: an object o# only (the code sets the direction to "both")."""
    return obj(action=enum(["flow"]), object=enum(labels))


TIME_RANGE = {"anyOf": [{"type": "null"}, obj(start=STR, end=STR)]}

# Anchor search
ROUTE = obj(why=STR, route=enum(["index", "semantic"]), object=NSTR, owner=NSTR, owner_cue=NSTR, time_range=TIME_RANGE, statement=NSTR)




def route_opt(option_labels):
    """ROUTE plus, for each answer option, the object that option refers to (null if none)."""
    return obj(why=STR, route=enum(["index", "semantic"]), object=NSTR, owner=NSTR, owner_cue=NSTR, time_range=TIME_RANGE, statement=NSTR,
               option_objects=obj(**{k: NSTR for k in option_labels}))


def anchors_index(episode_labels, node_labels, k):
    return obj(why=STR, anchors=arr(obj(episode=enum(episode_labels), node=enum(node_labels), note=STR), 1, k))


def anchors_semantic(node_labels, k):
    return obj(why=STR, anchors=arr(obj(node=enum(node_labels), note=STR), 1, k))


def anchors_v4(node_labels, obj_labels, k):
    """Anchors, each with its first expansion (flow = object o# / hier). The code checks that the object belongs to that anchor."""
    opts = [obj(action=enum(["hier"]))]
    if obj_labels:
        opts.insert(0, flow_opt(obj_labels))
    exp = {"anyOf": opts} if len(opts) > 1 else opts[0]
    return obj(why=STR, anchors=arr(obj(node=enum(node_labels), note=STR, expand=exp), 1, k))


# Expansion (evidence extraction only)
def flow_pick(node_labels):
    return obj(why=STR, added=arr(obj(node=enum(node_labels), note=STR)))


def hier_point(levels):
    return obj(why=STR, point=obj(level=enum(levels), time=STR, what=STR))








def hier_window(window_labels):
    return obj(why=STR, window=enum(window_labels))


def hier_pick(node_labels):
    return obj(why=STR, added=arr(obj(node=enum(node_labels), note=STR)), found=BOOL)


# Assess
def aggregate(objs_by_cand, k, judge, first, keep_only=False, min_k=0, next_first=False, key="next", opt_labels=None, entry_labels=None):
    """next = an object keyed only by the chosen candidates, so no candidate can be chosen twice and the schema limits the count.
    Each key takes flow (an object o# of that candidate only) or hier.
    first=True: the first assess call; every anchor is a required key, so each anchor gets one expansion (no judgment).
    Otherwise: keys are optional, at most k (next anchors <= k). k=0: no next round, so an empty object (judgment only)."""
    props = {}
    for c, own in objs_by_cand.items():
        if keep_only:                                     # last call: add to the evidence only, no expansion
            props[c] = obj(action=enum(["keep"]))
            continue
        opts = []
        if own:
            opts.append(flow_opt(own))
        opts.append(obj(action=enum(["hier"])))
        props[c] = {"anyOf": opts} if len(opts) > 1 else opts[0]
    nxt = {"type": "object", "properties": props, "additionalProperties": False}
    if first or (min_k and min_k == len(props)):             # keeping all candidates also requires every key; more stable than minProperties
        nxt["required"] = list(props)
    else:
        nxt["maxProperties"] = k
        if min_k:
            nxt["minProperties"] = min_k
    out = {"why": STR}
    if next_first:                                        # choose the candidates to keep first, then judge with them included
        out[key] = nxt
    if judge and opt_labels:                              # per-option states come before the sufficiency judgment
        out["options"] = (obj(**{o: obj(state=enum(OPT_STATES), entries=arr(enum(entry_labels))) for o in opt_labels}) if entry_labels
                          else obj(**{o: enum(OPT_STATES) for o in opt_labels}))
    if judge:
        out.update(sufficient=BOOL, missing=NSTR)
    if not next_first:
        out[key] = nxt
    return {"type": "object", "properties": out, "required": list(out), "additionalProperties": False}


def aggregate_by_missing(objs_by_cand, mode, k):
    """Assess schema while rounds remain: why -> keep (pick only, exactly k) -> sufficient -> missing -> expand.
    Two branches: sufficient=true gives missing=null and expand={}; false gives a missing string and expand (all: every candidate required, pick: exactly k, restart: 0 to k).
    expand values: flow (an object o# of that candidate only) or hier."""
    props = {}
    for c, own in objs_by_cand.items():
        opts = ([flow_opt(own)] if own else []) + [obj(action=enum(["hier"]))]
        props[c] = {"anyOf": opts} if len(opts) > 1 else opts[0]
    exp = {"type": "object", "properties": props, "additionalProperties": False}
    if mode == "all":
        exp["required"] = list(props)
    elif mode == "pick":
        exp.update(minProperties=k, maxProperties=k)
    else:
        exp["maxProperties"] = k
    head = {"why": STR}
    if mode == "pick":
        head["keep"] = arr(enum(list(objs_by_cand)), k, k)
    done = dict(head, sufficient={"type": "boolean", "enum": [True]}, missing={"type": "null"},
                expand={"type": "object", "properties": {}, "additionalProperties": False})
    more = dict(head, sufficient={"type": "boolean", "enum": [False]}, missing=STR, expand=exp)
    return {"anyOf": [{"type": "object", "properties": p, "required": list(p), "additionalProperties": False} for p in (done, more)]}


# Name selection for the index route
def name_select(name_labels, k):
    return obj(why=STR, names=arr(enum(name_labels), 1, k))
