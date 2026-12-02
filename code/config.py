"""Settings for the IS 504 simulated reliance study.

Every number that defines the design lives here so the report can cite one place.
Paths come from environment variables so the same code runs locally and on Yokota.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# ---- paths (overridden on Yokota by scripts/yokota/env.sh) ----
SCENARIOS_PATH = REPO / "materials" / "scenarios.json"
OUT_DIR = Path(os.environ.get("IS504_OUT", REPO / "output"))   # decisions, transcripts, tables, figures
RUNS_DIR = OUT_DIR / "runs"

# ---- design (proposal Section 3.1) ----
SEED = 504
ROLES = ["case_manager", "social_worker", "nurse", "physician"]
ROLE_LABELS = {"case_manager": "Case manager", "social_worker": "Social worker",
               "nurse": "Nurse", "physician": "Physician"}
N_PER_ROLE = 8                     # 4 roles x 8 = 32 simulated team members
CONGRUENT_PER_BLOCK = 2            # per block: 2 congruent + 1 optimistic + 1 pessimistic = 4 cases
OPTIMISTIC_PER_BLOCK = 1
PESSIMISTIC_PER_BLOCK = 1
BLOCKS = ["low", "high"]           # workload condition; block order is counterbalanced

# ---- workload manipulation (proposal Section 3.1) ----
HIGH_CASE_LIMIT_S = 90             # high-workload block: seconds allowed per case
TAB_COST_S = 20                    # simulated time to open one chart tab (high block only)
PAGE_COST_S = 30                   # one simulated page per high-block case, handled before the chart
MAX_ACTIONS = 8                    # per case, both blocks; guards against loops

# ---- language model that plays the team members ----
MODEL_NAME = os.environ.get("IS504_MODEL_NAME", "sim")          # name the vLLM server serves
BASE_URL = os.environ.get("IS504_BASE_URL", "http://127.0.0.1:8000/v1")
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_TOKENS = 220
REQUEST_TIMEOUT_S = 300
