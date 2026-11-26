"""Settings shared by Phase 3 (dataset) and Phase 4 (models)."""
from pathlib import Path

RAW_DIR = Path("data/raw/vitaldb")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("artifacts/models")

SEED = 42
SPLIT_FRACTIONS = {"train": 0.60, "val": 0.20, "test": 0.20}

# Prediction horizon of the six alerts. FREEZE THIS BEFORE TRAINING.
#   None = from the checkpoint until day 7 (hour 168), the Phase 2 alert window.
#   48   = only the 48 hours that follow the checkpoint.
ALERT_HORIZON_H: int | None = None

# Lab tests with at least one result before hour 72 in 20% or more of the cases.
# Excluded for low coverage: ammo, ccr, esr, be.
LAB_TESTS: tuple[str, ...] = (
    "hb", "hct", "wbc", "plt",
    "ptinr", "ptsec", "pt%", "aptt", "fib",
    "cr", "bun", "gfr",
    "na", "k", "cl", "ica", "p", "gluc",
    "ast", "alt", "tbil", "tprot", "alb", "crp",
    "ph", "po2", "pco2", "hco3", "sao2", "lac",
)