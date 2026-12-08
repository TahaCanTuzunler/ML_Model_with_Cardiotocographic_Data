"""Minimal example: predict fetal state with the exported ONNX model (no training, no scikit-learn needed).
Usage:  python examples/predict_onnx.py"""
from pathlib import Path
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1] / "submission" / "Trained_Model.onnx"
FEATURES = ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV", "MLTV",
            "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
CLASSES = {1: "Normal", 2: "Suspect", 3: "Pathological"}

# One CTG segment (record CTG0006 of Final_Dataset.csv). AC..DP are per-second rates.
record = {"LB": 134, "AC": 0.001049317943, "FM": 0, "UC": 0.01049317943, "DL": 0.00944386149, "DS": 0,
          "DP": 0.002098635887, "ASTV": 26, "MSTV": 5.9, "ALTV": 0, "MLTV": 0, "Width": 150, "Min": 50, "Max": 200,
          "Nmax": 5, "Nzeros": 3, "Mode": 76, "Mean": 107, "Median": 107, "Variance": 170, "Tendency": 0}

session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
x = np.array([[record[f] for f in FEATURES]], dtype=np.float32)      # shape [1, 21], exact feature order
label, probabilities = session.run(None, {"input": x})
print("Predicted NSP:", int(label[0]), f"({CLASSES[int(label[0])]})")
for c, p in zip((1, 2, 3), probabilities[0]):
    print(f"  P({CLASSES[c]:<12s}) = {p:.4f}")
