"""prompts.py - prompts for building the hierarchical caption memory.

A single system prompt (system) holds the purpose, record format, hierarchy, definitions, writing rules and editing rules;
the four user prompts (30-second creation / higher-level creation / 30-second sibling editing / higher-level sibling editing) hold only the task, input and output format of that call.
All calls for the same person share the system prompt, so the vLLM prefix cache is reused. All calls output JSON with reasoning off.
"""
import json
from egowatson.config import PLACES
_EDITING_BLOCK = """EDITING
- An edit only replaces pronouns and vague references (e.g. "it", "the box") with the specific person or object when the given context makes it clear, and makes names consistent across entries.
- An edit keeps every fact, adds no fact, and returns the text unchanged if nothing needs to change.

"""

LEVEL_NAME = {"30s": "30-second", "5m": "5-minute", "30m": "30-minute", "3h": "3-hour", "day": "whole-day"}


def system(name, create=False):
    # create is unused: every call includes the EDITING section, which refinement calls refer to ("as described under EDITING").
    _EDITING = _EDITING_BLOCK
    return f"""You build a hierarchical memory of {name}'s week from {name}'s wearable-camera records. An assistant will later use this memory to answer {name}'s questions about past events, objects, people and places.

RECORDS
- 'saw' lines: what {name}'s camera saw, written in the first person ('I' = {name}).
- 'said' lines: speech, with the speaker's name.

HIERARCHY
- A 30-second entry describes what happened in one 30-second segment, from its records.
- Each longer summary (5-minute, 30-minute, 3-hour, day) summarizes the summaries of the level directly below it, event by event.
- Each level is less detailed than the level below: an entry says what the event was, who was involved and how it ended; the course of events stays in the level below.

DEFINITIONS
- Event: something that happened or was done — an activity, a conversation on one topic, an object being handled, moved or handed over, or a plan or decision. An event at a higher level contains the smaller events of the level below that belong to it, so higher levels have fewer, larger events.
- Event summary: one entry per event, in one or two sentences, with its time range; events may overlap in time. Keep the facts that matter at that scale: where objects ended up, who owns or took what, and plans or decisions that were made.
- Person: someone present in the scene or speaking (not someone who is only talked about).
- Object: a physical, movable thing. Places, rooms, buildings, body parts and non-physical things (messages, chats, apps, videos, plans) are not objects. Name each object with a short singular noun phrase as it is called in the records (keep words that only exist in plural, like "glasses").
- Owner: the person an object belongs to — only when the records contain a possessive expression attached to that object (e.g. "my phone", "her cup", "Tasha's bag", "the bag I bought"). Holding or using an object does not make someone its owner.
- Place: where {name} is for most of the segment — one of {json.dumps(PLACES)}, or "other:<name>" if none fits.

WRITING
- English, past tense, third person; use names instead of pronouns (I/me/my -> {name}).
- Use only what the given records and summaries support; never invent. Keep quantities, spoken plans and decisions.

{_EDITING}OUTPUT
- Reply with a single JSON object exactly in the requested format, and nothing else."""


def raw_block(lines):
    """Original records -> 'r1 [10:00:02] (saw) ...' (numbers are valid only within this call)."""
    out = []
    for i, r in enumerate(lines, 1):
        tag = "said" if r["kind"] == "speech" else "saw"
        who = f"{r['speaker']}: " if r["kind"] == "speech" and r.get("speaker") and not str(r["text"]).startswith(str(r["speaker"])) else ""
        out.append(f"r{i} [{r['start'][:8]}] ({tag}) {who}{r['text']}")
    return "\n".join(out)


def create_30s(name, day, start, end, lines, cands):
    """30-second creation - input is only that 30 seconds' original records + the noun-phrase checklist (no dependence on other nodes, so calls run in parallel)."""
    return system(name, create=True), f"""Task: write the 30-second entry for [{day} {start}-{end}] and list its people, place and objects.

Records:
{raw_block(lines)}

Candidate nouns found in these records — check every one: objects go in "objects", people in "persons", {name}'s place in "place"; list every other candidate in "not_relevant":
{", ".join(cands) if cands else "(none)"}

List every object in the records, not only the main one, with the record numbers (r#) where it appears.

Return JSON:
{{"text": "<one to three sentences: who did what with which objects, where>",
 "persons": ["..."], "place": "<place, or null if the records do not show it>",
 "objects": [{{"name": "...", "owner": "<person or null>", "cue": "<the possessive expression, or null>", "lines": ["r1"]}}],
 "not_relevant": ["..."]}}"""


def _summaries(day, items):
    return "\n\n".join(f"[{day} {s}-{e}]\n{t}" for s, e, t in items)


ENTRY = '{"start": "HH:MM:SS", "end": "HH:MM:SS", "what": "..."}'


def create_upper(name, level, day, start, end, children, child_level):
    """Higher-level creation - input is the latest versions of the nodes one level below."""
    return system(name, create=True), f"""Task: write the {LEVEL_NAME[level]} summary of [{day} {start}-{end}] event by event, from these {LEVEL_NAME[child_level]} summaries.

{_summaries(day, children)}

Return JSON:
{{"entries": [{ENTRY}]}}   (chronological; times within [{start}-{end}], taken from the summaries)"""


CTX_MANY = "the higher-level summaries that contain them (from the broadest down to the direct parent) as context"


def render_entries(entries, start=None, end=None):
    """[{start, end, what}] -> 'HH:MM:SS-HH:MM:SS what' lines (chronological). If start and end are given, entries with times outside the span are dropped."""
    out = []
    for x in entries or []:
        if not isinstance(x, dict) or not str(x.get("what") or "").strip():
            continue
        s_, e_ = str(x.get("start", ""))[:8], str(x.get("end", ""))[:8]
        if start and end and not (start <= s_ <= e_ <= end):
            continue
        out.append((s_, f"{s_}-{e_} {str(x['what']).strip()}"))
    return "\n".join(t for _, t in sorted(out))


# ---- 30-second refinement: keep operation, one operation per object, reason first, cue definition, no copying facts from the context, current people, place and cues shown
CTX_ONE = "the new higher-level summary as context"
CONTEXT_RULE = "The higher-level summaries only help resolve references, names and owners; never copy a fact from them that {whose} own evidence does not support."

def _obj_line(o):
    if not o.get("owner"):
        return o["name"]
    return f'{o["name"]} (owner {o["owner"]}, cue "{o["cue"]}")' if o.get("cue") else f'{o["name"]} (owner {o["owner"]})'

def refine_30s(name, parent, siblings, n_ctx=1, mode="keepdel"):
    parts = []
    for s in siblings:
        parts.append(f"### {s['id']}  [{s['day']} {s['start']}-{s['end']}]\ncurrent text: {s['text']}\n"
                     f"current persons: {', '.join(s['persons']) or '(none)'}\ncurrent place: {s['place'] or '(none)'}\n"
                     f"current objects: {', '.join(_obj_line(o) for o in s['objects']) or '(none)'}\nrecords:\n{raw_block(s['lines'])}")
    ctx = CTX_ONE if n_ctx == 1 else CTX_MANY
    ops = ["- keep: the current object stays as it is,",
           '- specify: the current object gets a more specific name ("to") or an owner ("owner" and "cue"),',
           '- merge: the current object is the very same physical item as another name ("to"); never merge different items of a similar kind,']
    if mode == "keepdel":
        ops.append("- delete: the current object is not an object or is not in the records,")
    ops.append('- add: an object in the records that is now identifiable from the context ("to", "lines", and "owner" and "cue" if it has an owner).')
    kinds = "keep|specify|merge|delete|add" if mode == "keepdel" else "keep|specify|merge|add"
    return system(name), f"""Task: edit each 30-second entry below, using {ctx}. Each entry's own records are its evidence.
{CONTEXT_RULE.format(whose="the entry's")}

Context:
{parent}

Entries:
{chr(10).join(parts)}

For each entry, give the edited text, its persons and place, and object operations.
"persons" and "place": the current persons and place, changed only where the context makes them clearer.
Object operations: one for every current object, and one for each added object:
{chr(10).join(ops)}
"cue" is the possessive expression attached to the object, copied word for word from the records (e.g. "my phone"); give an owner only with its cue.
"reason" says why the operation applies, before the operation.

Return JSON:
{{"nodes": [{{"id": "<entry id>", "text": "<edited text>", "persons": ["..."], "place": "<place or null>",
  "object_ops": [{{"name": "<current object name, or null for add>", "reason": "...", "op": "{kinds}", "to": null, "owner": null, "cue": null, "lines": []}}]}}]}}"""

def refine_upper(name, level, parent, siblings, child_level, n_ctx=1):
    parts = []
    for s in siblings:
        parts.append(f"### {s['id']}  [{s['day']} {s['start']}-{s['end']}]\ncurrent summary:\n{s['text']}\n"
                     f"its {LEVEL_NAME[child_level]} summaries:\n{_summaries(s['day'], s['children'])}")
    ctx = CTX_ONE if n_ctx == 1 else CTX_MANY
    return system(name), f"""Task: edit each {LEVEL_NAME[level]} summary below, using {ctx}. Each summary's own {LEVEL_NAME[child_level]} summaries are its evidence. Edit each summary entry by entry as described under EDITING, keeping its entries and their time ranges.
{CONTEXT_RULE.format(whose="the summary's")}

Context:
{parent}

Summaries:
{chr(10).join(parts)}

Return JSON:
{{"nodes": [{{"id": "<summary id>", "entries": [{ENTRY}]}}]}}"""


