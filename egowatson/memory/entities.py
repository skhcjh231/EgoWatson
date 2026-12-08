"""entities.py - rules for entities (people, objects, places). Code checks the lists produced by the LLM against these principles:
  - Objects must be grounded in the records: a name is accepted only if it appears in that version's text or in that 30-second node's original records
  - Owners need a possessive expression in the records: the cue must actually appear in the records or text and express ownership ('used' is not ownership)
  - Previous objects not mentioned by a refinement operation are kept (they do not silently disappear)
Name normalization only lowercases and strips parentheses, articles and possessives (singular names are requested in the prompt; code does not rewrite words).
"""
import re
from egowatson.config import NAMES, PLACES

PERSONS = list(NAMES.values())
PRONOUNS = {"i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his", "she", "her", "hers", "we", "us", "our", "ours",
            "they", "them", "their", "theirs", "someone", "somebody", "everyone", "unknown", "none", "null"}
_LEAD = re.compile(r"^(?:(?:the|a|an|this|that|these|those|my|her|his|their|our|your|" + "|".join(p.lower() for p in PERSONS) + r")(?:'s)?\s+)+")
_OWN = re.compile(r"\b(my|mine|her|hers|his|their|theirs|your|yours|our|ours|own|owns|belongs?|bought|gave me|for me)\b|'s\b")


def norm(name):
    """'Tasha's white power bank' -> 'white power bank' (lowercase; parentheses, articles and possessives removed)."""
    s = re.sub(r"\s*\(.*?\)", "", str(name or "").strip().lower())
    return _LEAD.sub("", s).strip(" .,'\"")


def person(name):
    """Canonical spelling for the six participants, other names unchanged, None for pronouns or unknown people."""
    s = str(name or "").strip()
    for p in PERSONS:
        if s.lower() in (p.lower(), p.lower() + "'s"):
            return p
    return s if s and s.lower() not in PRONOUNS else None


def place(p):
    """The listed spelling for a known place, otherwise 'other:<name>', None if missing."""
    s = str(p or "").strip()
    if not s or s.lower() in ("null", "none"):
        return None
    for x in PLACES:
        if s.lower() == x.lower():
            return x
    return s if s.lower().startswith("other:") else f"other:{s}"


def eid(typ, name, owner=None):
    return f"{typ}|{name}|{owner or ''}"


def _in(text, name):
    return bool(name) and re.search(r"\b" + re.escape(name) + r"(?:s|es)?\b", text.lower()) is not None


def _grounded(name, text, raw_text):
    """The name (or its head word) appears in the text or the records."""
    head = name.split()[-1]
    return _in(text, name) or _in(raw_text, name) or _in(text, head) or _in(raw_text, head)


def _cue_ok(cue, raw_text, text, name):
    """Owner cue: it must be a possessive expression, actually present in the records or text, and attached to the object (object head word within three words after the possessive).
    The 'my' in 'My left hand is holding the pot' is attached to hand, so it is not evidence of who owns the pot."""
    c = str(cue or "").strip().lower()
    if not c or not _OWN.search(c) or not (c in raw_text.lower() or c in text.lower()):
        return False
    head = re.escape(name.split()[-1])
    attached = re.compile(r"(?:\b(?:my|her|his|their|your|our)|\w+'s)\s+(?:[\w-]+\s+){0,3}?" + head + r"(?:s|es)?\b"
                          r"|\b" + head + r"(?:s|es)?\b[^.]{0,30}(?:\b(?:mine|hers|his|theirs|yours|ours|belongs?|bought)\b|\w+'s\b)"
                          r"|\b(?:bought|gave me|for me)\b[^.]{0,30}\b" + head)
    return any(attached.search(t.lower()) for t in (c, raw_text, text) if c in t.lower() or t is c)


def validate_objects(objs, text, raw_text, rid_map):
    """Generated objects -> ([{name, owner, cue, lines(rid)}], [(name, reason dropped)])."""
    keep, drop = {}, []
    for o in objs or []:
        n = norm(o.get("name"))
        if not n:
            continue
        if not _grounded(n, text, raw_text):
            drop.append((n, "not in text/raw")); continue
        owner, cue = person(o.get("owner")), o.get("cue")
        if owner and not _cue_ok(cue, raw_text, text, n):
            drop.append((n, "owner without possessive cue")); owner, cue = None, None
        lines = [rid_map[x] for x in (o.get("lines") or []) if x in rid_map]
        k = (n, owner)
        if k in keep:
            keep[k]["lines"] = sorted(set(keep[k]["lines"]) | set(lines))
        else:
            keep[k] = {"name": n, "owner": owner, "cue": cue if owner else None, "lines": lines}
    return list(keep.values()), drop


def apply_ops(prev, ops, text, raw_text, rid_map, mode=None):
    """Previous version's object list + refinement operations -> (new list, aliases [(old, new, owner)], log). Operations: specify / merge / delete / add (keep is also allowed).
    mode: None = default. "keepdel"/"keep" = keep does not change the name or owner; if the new owner from specify or merge fails the possessive-cue check,
    the previous owner and cue are kept; with "keep", delete is only logged, not applied."""
    by = {p["name"]: dict(p) for p in prev}
    touched, aliases, log, new = set(), [], [], {}
    for op in ops or []:
        kind = str(op.get("op", "")).lower()
        src, dst = norm(op.get("name")), norm(op.get("to"))
        owner, cue = person(op.get("owner")), op.get("cue")
        lines = [rid_map[x] for x in (op.get("lines") or []) if x in rid_map]
        if kind in ("keep", "specify", "merge") and src in by:
            touched.add(src)
            base = by[src]
            if mode and kind == "keep":
                dst, owner, cue = None, None, None
            if mode and owner and not _cue_ok(cue, raw_text, text, dst or src):
                log.append(("owner-kept", src, "new owner without possessive cue")); owner, cue = None, None
            o = {"name": dst or src, "owner": owner or base["owner"], "cue": cue if owner else base.get("cue"),
                 "lines": sorted(set(base["lines"]) | set(lines))}
            if kind in ("specify", "merge") and o["name"] != src:
                aliases.append((src, o["name"], o["owner"]))
            new.setdefault((o["name"], o["owner"]), o)
        elif kind == "delete" and src in by and op.get("reason") and mode == "keep":
            log.append(("ignored-delete", src, op.get("reason")))
        elif kind == "delete" and src in by and op.get("reason"):
            touched.add(src); log.append(("delete", src, op.get("reason")))
        elif kind == "add" and dst:
            new.setdefault((dst, owner), {"name": dst, "owner": owner, "cue": cue, "lines": lines})
        else:
            log.append(("ignored-op", kind, src or dst))
    for name, p in by.items():          # previous objects not mentioned by any operation are kept
        if name not in touched:
            new.setdefault((p["name"], p["owner"]), p)
    out = []
    for o in new.values():              # check: grounded in the records, possessive cue
        if not _grounded(o["name"], text, raw_text):
            log.append(("drop", o["name"], "not in text/raw")); continue
        if o["owner"] and not _cue_ok(o.get("cue"), raw_text, text, o["name"]):
            o = dict(o, owner=None, cue=None); log.append(("owner-drop", o["name"], "no possessive cue"))
        out.append(o)
    return out, aliases, log
