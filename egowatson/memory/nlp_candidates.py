#!/usr/bin/env python3
"""nlp_candidates.py - precompute noun-phrase candidates for every original record line (no LLM; spaCy en_core_web_sm).
Candidates = noun-phrase head words + all noun and proper-noun tokens (head words alone miss cases such as 'suitcase handle' and 'the hole puncher').
Excluded = pronouns and the six participants' names (people are handled separately). The list is kept broad; the 30-second creation call receives it as a checklist and classifies each item as object, person, place or not relevant.
Output: data/candidates/<view>.jsonl  {"rid": "<kind>:<key>", "cands": ["power bank", "desk", ...]}
Usage: python -m egowatson.memory.nlp_candidates [--views A3_TASHA ...]
"""
import argparse, json, os
from egowatson import common
from egowatson.config import CAND_DIR, VIEWS, NAMES

PERSON_NAMES = {n.lower() for n in NAMES.values()}


def candidates(doc):
    out = []
    for ch in doc.noun_chunks:
        root = ch.root
        if root.pos_ == "PRON":
            continue
        toks = [t for t in ch if t.pos_ in ("NOUN", "PROPN", "ADJ") and t.dep_ in ("compound", "amod", "nmod") and t.i < root.i]
        phrase = " ".join([t.lemma_.lower() for t in toks if t.pos_ != "ADJ"] + [root.lemma_.lower()])   # compound nouns are kept together (power bank)
        out.append(phrase)
    out += [t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "PROPN")]
    seen, res = set(), []
    for c in out:
        c = c.strip()
        if len(c) < 3 or c in seen or c in PERSON_NAMES or not any(ch.isalpha() for ch in c):
            continue
        seen.add(c); res.append(c)
    return res


def main():
    import spacy
    ap = argparse.ArgumentParser(); ap.add_argument("--views", nargs="*", default=VIEWS); a = ap.parse_args()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    os.makedirs(CAND_DIR, exist_ok=True)
    rows = {v: [] for v in a.views}
    for l in open(common.CORPUS):
        r = json.loads(l)
        if r["view"] in rows:
            rows[r["view"]].append((f"{r['kind']}:{r['key']}", r["text"]))
    for v, rs in rows.items():
        with open(f"{CAND_DIR}/{v}.jsonl", "w") as f:
            for (rid, _), doc in zip(rs, nlp.pipe([t for _, t in rs], batch_size=512)):
                f.write(json.dumps({"rid": rid, "cands": candidates(doc)}) + "\n")
        print(v, len(rs), flush=True)


if __name__ == "__main__":
    main()
