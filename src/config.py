"""Shared paths and constants for the CTG fetal-state pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_XLS = ROOT / "data" / "raw" / "CTG.xls"            # original UCI file (never modified)
SUBMISSION = ROOT / "submission"
FINAL_DATASET = SUBMISSION / "Final_Dataset.csv"
ONNX_MODEL = SUBMISSION / "Trained_Model.onnx"
MODEL_INFO = SUBMISSION / "Model_Info.txt"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"
ARTIFACTS = ROOT / "artifacts"                           # local-only files (git-ignored)

SEED = 42

# Exact model input order. AC, FM, UC, DL, DS, DP are per-second rates.
FEATURES = ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV", "MLTV",
            "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
TARGET = "NSP"
CLASSES = {1: "Normal", 2: "Suspect", 3: "Pathological"}

# Final configuration (selected by grouped 5-fold CV, see 04_compare_models.py)
FINAL_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                    random_state=SEED, verbose=-1, n_jobs=1)

for _d in (SUBMISSION, RESULTS, IMAGES, ARTIFACTS):
    _d.mkdir(parents=True, exist_ok=True)
