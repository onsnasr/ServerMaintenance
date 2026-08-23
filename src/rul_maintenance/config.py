"""Central configuration: every path and hyperparameter the pipeline uses.

Nothing outside this module should hardcode a path or a magic number, so the
project runs the same way on any machine (no more `C:\\MLOPS\\...`).
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_RAW_DIR = ROOT_DIR / "data" / "raw" / "CMaps"
TRAIN_FILE = DATA_RAW_DIR / "train_FD001.txt"
TEST_FILE = DATA_RAW_DIR / "test_FD001.txt"
RUL_FILE = DATA_RAW_DIR / "RUL_FD001.txt"

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "rul_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
TEST_METRICS_PATH = MODELS_DIR / "test_set_metrics.json"

DOCS_DIR = ROOT_DIR / "docs"
MODEL_CARD_PATH = DOCS_DIR / "model_card.md"

# Feature engineering
SENSOR_VARIANCE_THRESHOLD = 1e-5
ROLLING_WINDOW = 5

# Standard C-MAPSS trick (Heimes 2008): engines run near-normally until they're close to
# failure, so the training target is capped — beyond this many cycles from failure, "RUL" is
# just noise to regress on and hurts generalization. Applied to training labels only; the
# held-out test evaluation in scripts/evaluate_on_test_set.py stays uncapped (fair comparison
# against the official RUL_FD001.txt ground truth).
RUL_CAP = 125

# Training
RANDOM_STATE = 42
VALIDATION_SIZE = 0.2
XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}

# API
CORS_ALLOWED_ORIGINS = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]
