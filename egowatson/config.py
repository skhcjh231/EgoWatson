"""config.py - paths, memory levels and model settings of the baseline."""
import os
from egowatson import common

ROOT = os.environ.get("EGOWATSON_MEMORY", f"{common.DATA}/memory")   # memory folder (built by build_memory.py)
BUILD_DIR = f"{ROOT}/build"            # one database per person and day (unit of parallel construction)
MERGED_DB = f"{ROOT}/memory.sqlite"    # merged database read by the search agent
CAND_DIR = f"{ROOT}/candidates"        # spaCy noun-phrase candidates (one jsonl per person)
LLM_CACHE = os.environ.get("EGOWATSON_LLM_CACHE", f"{ROOT}/llm_cache.sqlite")   # cache of LLM responses (resume and re-run without new calls)

LLM_URLS = os.environ.get("EGOWATSON_VLLM_URLS", "http://localhost:8000/v1").split(",")   # one or more vLLM servers, comma-separated
LLM_MODEL = os.environ.get("EGOWATSON_VLLM_MODEL", common.VLLM_MODEL)

# hierarchy: records -> 30 s -> 5 min -> 30 min -> 3 h -> day (spans aligned to the clock)
LEVELS = ["30s", "5m", "30m", "3h", "day"]
SPAN = {"30s": 30, "5m": 300, "30m": 1800, "3h": 10800, "day": 86400}
CHILD = {"5m": "30s", "30m": "5m", "3h": "30m", "day": "3h"}
PARENT = {v: k for k, v in CHILD.items()}

VIEWS = common.VIEWS
NAMES = common.NAMES
PLACES = ["first-floor living room", "second-floor living room", "kitchen", "dining area", "Jake's room", "Alice's room", "Tasha's room",
          "Lucia's room", "Katrina's room", "Shure's room", "bathroom", "stairs", "yard", "entrance", "street", "park",
          "supermarket", "store", "car", "restaurant"]
