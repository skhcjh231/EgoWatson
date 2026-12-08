# My Dear Watson: Benchmarking AI Life Assistants for Real-World Use on Week-Long Egocentric Video

![EgoWatson](assets/teaser.png)

Existing EgoLife benchmarks ask multiple-choice questions whose answer is always determinable and comes without evidence.
**EgoWatson** asks open-ended questions whose answer may not yet be determinable at the time of asking, and requires the
answer to cite the time intervals of its evidence.

> **Release status.** The EgoWatson questions and ground truth will be released soon. This repository currently provides
> the code of our baseline and the scripts to run it on existing EgoLife benchmarks.

- [1. The EgoWatson benchmark](#1-the-egowatson-benchmark)
- [2. Our baseline](#2-our-baseline)
- [3. Running on EgoLifeQA, EgoMem and Ego-R1-Bench](#3-running-on-egolifeqa-egomem-and-ego-r1-bench)
- [4. Results](#4-results)

## 1. The EgoWatson benchmark

EgoWatson evaluates AI life assistants on the week-long egocentric videos of [EgoLife](https://huggingface.co/datasets/lmms-lab/EgoLife),
where six participants record their daily life for seven days. A user asks the assistant about their *personal objects*
and about *time-varying events* whose outcome changes over time. The same event question is asked at up to three query
times, and the answer at each time must report what has happened so far, which may not yet settle the outcome.

![Question examples](assets/questions.png)

**Comparison with existing EgoLife benchmarks**

| Benchmark | Questions | Answer format | Answer length (words) | Temporal grounding | Personal objects (%) | Questions per event | Not yet determinable (%) |
|---|---|---|---|---|---|---|---|
| EgoLifeQA | 2,905 | MC | 2.6 | ✗ | 26.6 | 1.01 | 0.0 |
| Ego-R1-Bench | 300 | MC | 3.9 | ✗ | 21.3 | 1.00 | 0.0 |
| EgoMem | 939 | MC / OE | 6.3 | ✗ | 4.4 | 1.00 | 0.0 |
| EgoMemReason | 500 | MC | – | ✗ | 11.0 | 1.10 | 0.0 |
| **EgoWatson**: personal object | 153 | OE | 37.7 | ✓ | 98.7 | 1.00 | 0.0 |
| **EgoWatson**: time-varying event | 294 | OE | 67.5 | ✓ | 64.6 | 2.65 | 33.0 |

**Metrics**

- **Acc@0.5 / Acc@1.0**: an LLM judge labels each key fact of the ground truth as supported, contradicted or missing in
  the answer. An answer is correct if it contradicts no key fact and supports at least 50% / 100% of them.
- **TR@30 / TP@30**: recall and precision of the cited time intervals, with a 30-second tolerance.
- **Event Acc**: an event counts as correct only if the answers at all of its query times are correct at Acc@0.5 with TR@30 ≥ 0.5.

## 2. Our baseline

The baseline builds a hierarchical memory of each participant's week. 30-second summaries are grouped into 5-minute,
30-minute, 3-hour and day summaries, and a top-down refinement edits the lower summaries once a higher one is written.
An object index links each object to the 30-second summaries that mention it.

![Hierarchical memory](assets/memory.png)

A search agent answers each question in four steps. **Anchor** finds the 30-second summaries where the search starts.
**Expand** follows an object across time (object flow expansion) or moves within the hierarchy (hierarchical expansion)
to collect related evidence. **Assess** decides whether the collected evidence suffices and what is still missing.
**Answer** writes the answer from the evidence board. The same code also runs on multiple-choice benchmarks built on EgoLife.

## 3. Running on EgoLifeQA, EgoMem and Ego-R1-Bench

### Repository layout

```
egowatson/
├── common.py, config.py, llm.py   # paths and settings, shared helpers, vLLM client with a response cache
├── preprocess/                    # build the English input corpus
│   ├── translate_transcripts.py
│   └── prepare_corpus.py
├── memory/                        # build the hierarchical memory and the object index
│   ├── nlp_candidates.py, build_memory.py, merge_db.py, embed_index.py
│   └── prompts.py, entities.py, store.py, memview.py
├── search/                        # search agent: anchor, expand, assess, answer
│   └── agent.py, anchor.py, expand_flow.py, expand_hier.py, board.py, answer.py, schemas.py
└── run_bench.py                   # run on EgoLifeQA, EgoMem and Ego-R1-Bench
assets/                            # figures of this README
```

All commands below are run from the repository root.

### 3.1 Environment

```bash
conda create -n egowatson python=3.10 -y && conda activate egowatson
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3.2 Models

Every LLM call goes to a vLLM server running Qwen3.6-27B-FP8 (install vLLM 0.25.1 in its own environment).
Embeddings use Qwen3-Embedding-4B on a local GPU.

```bash
huggingface-cli download Qwen/Qwen3.6-27B-FP8
huggingface-cli download Qwen/Qwen3-Embedding-4B

# serve the LLM (example: 4 GPUs with data parallelism)
vllm serve Qwen/Qwen3.6-27B-FP8 --port 8000 --data-parallel-size 4 --max-model-len 65536 \
  --gpu-memory-utilization 0.92 --max-num-seqs 48 --reasoning-parser qwen3
export EGOWATSON_VLLM_URLS=http://localhost:8000/v1     # several servers: comma-separated
```

### 3.3 Data

All paths default to `./data` (change with `EGOWATSON_DATA`).

| Data | Source | Put under |
|---|---|---|
| EgoLife dense captions and transcripts (`EgoLifeCap/`) | [lmms-lab/EgoLife](https://huggingface.co/datasets/lmms-lab/EgoLife) | `data/egolife/EgoLifeCap/` |
| Ego-R1-Bench (300 questions) | [Ego-R1/Ego-R1-Bench](https://huggingface.co/datasets/Ego-R1/Ego-R1-Bench) | `data/benchmarks/Ego-R1-Bench/` |
| EgoLifeQA, six participants (2,905 questions, `Ego-QA-4.4K/manual-2.9K/`) | [Ego-R1/Ego-R1-Data](https://huggingface.co/datasets/Ego-R1/Ego-R1-Data) | `data/benchmarks/Ego-R1-Data/` |
| EgoMem (939 questions, first-person form) | `dataset/egomem/EgoMem-Normalized.json` in [EgoCITE](https://github.com/lezhangleonard/EgoCITE), from [LifeDialBench](https://github.com/RayNeo-AI-2025/LifeDialBench) | `data/benchmarks/EgoMem-Normalized.json` |

```bash
huggingface-cli download lmms-lab/EgoLife --repo-type dataset --include 'EgoLifeCap/**' --local-dir data/egolife
huggingface-cli download Ego-R1/Ego-R1-Bench --repo-type dataset --local-dir data/benchmarks/Ego-R1-Bench
huggingface-cli download Ego-R1/Ego-R1-Data --repo-type dataset --local-dir data/benchmarks/Ego-R1-Data
```

**English captions.** The official EgoLife DenseCaption is in Chinese. Translate it to English with Step 1 of the EgoCITE
preprocessing (`src/preprocess/preprocess_egolife.py` in [EgoCITE](https://github.com/lezhangleonard/EgoCITE), with
Qwen3.6-27B-FP8 as the translation model and `--skip-sync`). It writes one `.jsonl` per SRT file to EgoCITE's
`output/preprocess/translated/` folder.

Most official transcript blocks already have an English line, but some have only a Chinese line. EgoCITE has no
transcript translation step, so translate those blocks with `egowatson/preprocess/translate_transcripts.py`, which uses EgoCITE's translation
prompt and LLM client in the same way (clone EgoCITE; the packages its client needs are in `requirements.txt`). Then build the corpus.

```bash
python -m egowatson.preprocess.translate_transcripts --egolife data/egolife/EgoLifeCap --egocite <EgoCITE>
python -m egowatson.preprocess.prepare_corpus --egolife data/egolife/EgoLifeCap --translated <EgoCITE>/output/preprocess/translated
```

### 3.4 Build the memory

```bash
python -m egowatson.memory.nlp_candidates   # noun-phrase candidates per record (spaCy, CPU)
python -m egowatson.memory.build_memory     # hierarchical summaries with top-down refinement, one database per person and day
python -m egowatson.memory.merge_db         # merge into data/memory/memory.sqlite
python -m egowatson.memory.embed_index      # embed every version of every 30-second summary and every object name
```

LLM responses are cached in `data/memory/llm_cache.sqlite`, so an interrupted step resumes without repeating calls.

### 3.5 Run the benchmarks

```bash
for b in egolifeqa egomem egor1; do
  python -m egowatson.run_bench --bench $b --workers 150
done
```

Each question is answered from the memory of the participant who asks, up to the query time. Results are written to
`results/<bench>/answers.jsonl`, `traces.jsonl` (search trace per question) and `summary.md` (accuracy by question type
and by person).

## 4. Results

**Existing EgoLife benchmarks (accuracy, %)**

<table>
<tr><th rowspan="2">Method</th><th colspan="6">EgoLifeQA</th><th colspan="5">EgoMem</th><th>Ego-R1-Bench</th></tr>
<tr><th>EntityLog</th><th>EventRecall</th><th>HabitInsight</th><th>RelationMap</th><th>TaskMaster</th><th>Avg.</th><th>Single event</th><th>Multi event</th><th>Event detail</th><th>Time query</th><th>Avg.</th><th>Avg.</th></tr>
<tr><td>WorldMM</td><td>46.1</td><td>41.3</td><td>49.5</td><td>49.2</td><td>54.6</td><td>46.4</td><td>77.8</td><td>77.3</td><td>84.6</td><td>58.1</td><td>74.8</td><td>66.3</td></tr>
<tr><td>EgoCITE</td><td>62.7</td><td>59.5</td><td><b>58.8</b></td><td>63.6</td><td><b>67.0</b></td><td>61.5</td><td><b>83.5</b></td><td><b>78.2</b></td><td>88.3</td><td>67.6</td><td>79.9</td><td>73.0</td></tr>
<tr><td><b>Ours</b></td><td><b>64.7</b></td><td><b>59.9</b></td><td><b>58.8</b></td><td><b>63.8</b></td><td>65.9</td><td><b>62.0</b></td><td><b>83.5</b></td><td>76.4</td><td><b>89.2</b></td><td><b>72.1</b></td><td><b>80.5</b></td><td><b>75.7</b></td></tr>
</table>

**EgoWatson (average over all 447 questions, %)**

| Method | Acc@0.5 | Acc@1.0 | TR@30 | TP@30 | Event Acc |
|---|---|---|---|---|---|
| SiLVR | 17.9 | 7.6 | 21.7 | 19.7 | 1.8 |
| EgoRAG | 18.6 | 10.3 | 29.2 | 33.2 | 2.7 |
| EM²Mem | 29.5 | 15.9 | 41.8 | 41.2 | 5.4 |
| MAGIC-Video | 39.4 | 21.3 | 53.8 | 45.5 | 7.2 |
| WorldMM | 39.6 | 21.3 | 58.3 | 51.9 | 8.1 |
| EgoCITE | 51.5 | 27.3 | 65.5 | 49.7 | 18.9 |
| **Ours** | **60.4** | **37.8** | **71.1** | **54.2** | **23.4** |

All systems use Qwen3.6-27B.
