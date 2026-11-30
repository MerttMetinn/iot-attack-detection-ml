"""Global configuration: paths, seed, target definitions.

Single source of truth for every notebook / script in this project.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

# --------------------------------------------------------------------------
# CPU budget
# --------------------------------------------------------------------------
# The laptop powered off under a 32-thread load (Kernel-Power 41, 2026-10-19),
# so every parallel step is capped. The BLAS/OpenMP variables only take effect
# when this module is imported before numpy; jobs.cap_threads() enforces the
# same limit at runtime for libraries already loaded.
N_JOBS = 8
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(N_JOBS))

import numpy as np  # noqa: E402

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_STATE = 42


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Fix every RNG we can reach (python, numpy, hash seed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "IOT_intrusion_dataset"
TRAIN_CSV = RAW_DIR / "training-flow.csv"
TEST_CSV = RAW_DIR / "test-flow.csv"

DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
LOGS_DIR = PROJECT_ROOT / "logs"

for _d in (INTERIM_DIR, SPLITS_DIR, RESULTS_DIR, FIGURES_DIR, REPORT_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Targets  (assignment section 4.1 - never used as features)
# --------------------------------------------------------------------------
TARGET_COLUMNS = ["attack_name", "attack_flag", "attack_step"]

TASKS = {
    "binary": {"target": "attack_flag", "n_classes": 2, "metric": "f1"},
    "category": {"target": "attack_step", "n_classes": 5, "metric": "f1_macro"},
    "attack_type": {"target": "attack_name", "n_classes": 34, "metric": "f1_macro"},
}

# Positive class for the binary task
BINARY_POSITIVE_LABEL = 1  # 1 = Attack

N_CANONICAL_CLASSES = 34
