# Baseline: hierarchical memory and search agent

This folder holds the code of the baseline and the scripts that run it on existing multiple-choice EgoLife benchmarks
(EgoLifeQA, EgoMem and Ego-R1-Bench).

## Setup

```bash
conda create -n egowatson python=3.10 -y && conda activate egowatson
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Every LLM call goes to a vLLM server running Qwen3.6-27B-FP8 (install vLLM 0.25.1 in its own environment):

```bash
vllm serve Qwen/Qwen3.6-27B-FP8 --port 8000 --max-model-len 65536 --reasoning-parser qwen3
export EGOWATSON_VLLM_URLS=http://localhost:8000/v1      # several servers: comma-separated
```

Embeddings use `Qwen/Qwen3-Embedding-4B` on a local GPU (downloaded by sentence-transformers on first use).

## Data layout

All paths default to `./data` and can be changed with `EGOWATSON_DATA`.

```
data/
  egolife/corpus.jsonl            # English dense captions and transcripts, built by prepare_corpus.py
  benchmarks/
    Ego-R1-Bench/{manual,gemini}-benchmark/A*.json
    Ego-R1-Data/Ego-QA-4.4K/manual-2.9K/A*.json      # EgoLifeQA, six participants
    EgoMem-Normalized.json                           # EgoMem in first-person form (EgoCITE)
  memory/                         # written by the steps below
```

## English captions

The official EgoLife DenseCaption is in Chinese. Translate it to English with Step 1 of the EgoCITE preprocessing
(`src/preprocess/preprocess_egolife.py` in the EgoCITE repository, with Qwen3.6-27B-FP8 as the translation model and
`--skip-sync`). It writes one `.jsonl` per SRT file to EgoCITE's `output/preprocess/translated/` folder, which
`prepare_corpus.py` reads with `--translated`. Transcripts are read from the official files as they are.

## Steps

```bash
python prepare_corpus.py --egolife <EgoLifeCap folder> --translated <EgoCITE translated folder>
python nlp_candidates.py          # noun-phrase candidates per record (spaCy, CPU)
python build_memory.py            # hierarchical summaries with top-down refinement, one database per person and day
python merge_db.py                # merge into data/memory/memory.sqlite
python embed_index.py             # embed every version of every 30-second summary and every object name
for b in egolifeqa egomem egor1; do
  python run_bench.py --bench $b --workers 150
done
```

Results are written to `results/<bench>/answers.jsonl`, `traces.jsonl` (search trace per question) and `summary.md`
(accuracy by question type and by person). LLM responses are cached in `data/memory/llm_cache.sqlite`, so an
interrupted step resumes without repeating calls.
