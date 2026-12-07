"""prepare_corpus.py - turn the English EgoLife DenseCaption and Transcript SRT files into one corpus file.

Input folder (one SRT per hour, as in EgoLife):  <src>/DenseCaption/{person}/{DAY}/{person}_{DAY}_{HHMMSSff}.srt
                                                  <src>/Transcript/{person}/{DAY}/{person}_{DAY}_{HHMMSSff}.srt
The last line of each SRT block is read as the English text. Transcript lines start with "<speaker>: ".
Output: one JSON line per block {key, view, day, kind (caption|speech), speaker, start, end, t0, t1, text},
where t0/t1 are seconds since DAY1 00:00:00.
Usage: python prepare_corpus.py --src <EgoLifeCap_en folder> [--out data/egolife/corpus.jsonl]
"""
import argparse, glob, json, os, re
import common

KINDS = [("DenseCaption", "caption"), ("Transcript", "speech")]
_SPEAKER = re.compile(r"^\s*([^:：]{1,20})[:：]")
_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def _sec(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _clock(x):
    h, r = divmod(round(x * 1000), 3600000)
    m, r = divmod(r, 60000)
    s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def read_srt(path, view, day, kind):
    base = int(os.path.basename(path)[:-4].split("_")[-1][:2]) * 3600   # file hour, e.g. ..._11000000.srt -> 11:00:00
    rows = []
    for block in re.split(r"\n\s*\n", open(path, encoding="utf-8-sig").read().strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        if len(lines) < 3:
            continue
        m = _TIME.search(lines[1])
        if not m:
            continue
        d0 = (int(day[3:]) - 1) * 86400
        c0, c1 = base + _sec(*m.groups()[:4]), base + _sec(*m.groups()[4:])
        t0, t1 = d0 + c0, d0 + c1
        text = lines[-1]
        speaker = None
        if kind == "speech":
            m2 = _SPEAKER.match(text)
            speaker = m2.group(1).strip() if m2 else None
        rows.append({"key": f"{os.path.basename(path)}#{lines[0].strip()}", "view": view, "day": day, "kind": kind, "speaker": speaker,
                     "start": _clock(c0), "end": _clock(c1), "t0": round(t0, 3), "t1": round(t1, 3), "text": text})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=common.CORPUS)
    a = ap.parse_args()
    rows = []
    for view in common.VIEWS:
        for folder, kind in KINDS:
            for path in sorted(glob.glob(f"{a.src}/{folder}/{view}/DAY*/*.srt")):
                rows += read_srt(path, view, path.split("/")[-2], kind)
    # per person by start time (captions before speech at the same time)
    rows.sort(key=lambda r: (common.VIEWS.index(r["view"]), r["t0"], r["kind"] != "caption"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} records -> {a.out}")


if __name__ == "__main__":
    main()
