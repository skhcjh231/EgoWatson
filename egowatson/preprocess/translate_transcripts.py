"""translate_transcripts.py - translate the transcript blocks that have no English line.

Most official EgoLife transcript blocks have a Chinese line and an English line, but some have only a Chinese line.
EgoCITE has no transcript translation step, so this script translates those blocks with EgoCITE's translation prompt
(prompt/caption/translate.txt) and LLM client, the same way Step 1 of EgoCITE's preprocessing translates DenseCaption
(one call per block). Only the utterance is translated; the speaker prefix ("Jake: ") is kept, and speaker names written
in Chinese are mapped to English with a fixed table (other Chinese names are kept as they are).

Output (read by prepare_corpus.py --transcript-translated), one JSON line per translated block:
  {"src_file", "block_no", "speaker_zh", "speaker_en", "body_zh", "body_en", "line_en"}
The script resumes from an existing output file.
Usage: python -m egowatson.preprocess.translate_transcripts --egolife <EgoLifeCap folder> --egocite <EgoCITE repository>
"""
import argparse, glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from egowatson import common

CJK = re.compile(r"[一-鿿]")
SP = re.compile(r"^\s*([^:：]{1,20}?)\s*[:：]\s*(.*)$")
# outputs that explain instead of translating (retried)
META = re.compile(r"(?i)(it seems like your|please provide|could you (please )?(provide|clarify)|can be translated|translates to|"
                  r"here is the translation|depending on the context|the correct translation|\*\*|in chinese)")
# speaker names written in Chinese, matched against blocks that have both lines
SPEAKERS = {"其他人": "Others", "其它人": "Others", "其它": "Others", "其他它": "Others",
            "Shure的女友": "Shure's GF", "但Shure的女友": "Shure's GF",
            "男嘉宾": "Male Guest", "女嘉宾": "Female Guest", "刘婷": "Liu Ting",
            "俢硕": "Shure", "修硕（歌声）": "Shure (singing)", "小狗老板": "Dog Boss", "快递员": "Courier"}
RETRIES = 2


def blocks(path):
    for raw in open(path, encoding="utf-8").read().strip().split("\n\n"):
        L = raw.split("\n")
        if len(L) >= 3:
            yield L


def targets(egolife):
    """(file name, SRT block number, speaker or None, Chinese utterance) for blocks with a single Chinese line"""
    out = []
    for f in sorted(glob.glob(f"{egolife}/Transcript/*/*/*.srt")):
        for L in blocks(f):
            t = [x for x in L[2:] if x.strip()]
            if len(t) == 1 and CJK.search(t[0]):
                m = SP.match(t[0])
                spk, body = (m.group(1), m.group(2)) if m else (None, t[0])
                out.append((os.path.basename(f), int(L[0]), spk, body))
    return out


def record(fname, idx, spk, body, en):
    spk_en = SPEAKERS.get(spk, spk) if spk else None
    return {"src_file": fname, "block_no": idx, "speaker_zh": spk, "speaker_en": spk_en,
            "body_zh": body, "body_en": en, "line_en": f"{spk_en}: {en}" if spk_en else en}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egolife", required=True, help="EgoLifeCap folder")
    ap.add_argument("--egocite", required=True, help="EgoCITE repository (for its translation prompt and LLM client)")
    ap.add_argument("--out", default=f"{common.DATA}/egolife/transcript_translated.jsonl")
    ap.add_argument("--model", default=common.VLLM_MODEL)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true", help="only count the blocks to translate")
    a = ap.parse_args()
    todo = targets(a.egolife)
    done = {}
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            r = json.loads(line)
            done[(r["src_file"], r["block_no"])] = r
    todo = [x for x in todo if (x[0], x[1]) not in done]
    print(f"{len(todo) + len(done)} blocks without an English line, {len(done)} already translated, {len(todo)} to translate", flush=True)
    if a.dry_run or not todo:
        return
    sys.path.insert(0, os.path.join(a.egocite, "src"))
    os.environ.setdefault("VLLM_BASE_URL", common.VLLM_URL)
    from models import make_llm      # EgoCITE
    import prompts as egocite_prompts  # EgoCITE
    prompt = egocite_prompts.load("caption/translate")
    llm = make_llm(a.model)

    def one(x):
        fname, idx, spk, body = x
        for _ in range(1 + RETRIES):
            en = llm.generate([{"role": "system", "content": prompt}, {"role": "user", "content": body}]).strip()
            if en and not META.search(en) and "\n" not in en:
                break
        return record(fname, idx, spk, body, en)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as out, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, x) for x in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            out.write(json.dumps(fu.result(), ensure_ascii=False) + "\n")
            if i % 1000 == 0:
                out.flush(); print(f"{i}/{len(todo)}", flush=True)
    print(f"done -> {a.out}")


if __name__ == "__main__":
    main()
