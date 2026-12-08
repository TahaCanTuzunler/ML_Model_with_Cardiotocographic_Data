"""Phase 10: reload the saved ONNX file in this fresh process (no fitting) and check it.
Also compares against the source LightGBM model when artifacts/final_lgbm_source.joblib exists.
Writes results/verify_examples.json and results/onnx_verification.txt."""
import json
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from config import ONNX_MODEL, FINAL_DATASET, RESULTS, ARTIFACTS, FEATURES

lines = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

m = onnx.load(ONNX_MODEL)
sess = ort.InferenceSession(str(ONNX_MODEL), providers=["CPUExecutionProvider"])
log("Opsets:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import], "| IR version", m.ir_version)
log("Inputs:", [(i.name, i.type, i.shape) for i in sess.get_inputs()])
log("Outputs:", [(o.name, o.type, o.shape) for o in sess.get_outputs()])

df = pd.read_csv(FINAL_DATASET)
assert list(df.columns[2:23]) == FEATURES, "Final_Dataset column order differs from model input order"
X = df[FEATURES].values.astype(np.float32)

examples = {}
for rid in [df.RecordID.iloc[0], df[df.NSP == 3].RecordID.iloc[0]]:
    row = df[df.RecordID == rid]
    lab, prob = sess.run(None, {"input": row[FEATURES].values.astype(np.float32)})
    examples[rid] = {"input": dict(zip(FEATURES, map(float, row[FEATURES].values[0]))), "true_NSP": int(row.NSP.iloc[0]),
                     "pred_label": int(lab[0]), "prob_[1,2,3]": [round(float(p), 6) for p in prob[0]]}
    log(f"Example {rid}: predicted {int(lab[0])}, probabilities {examples[rid]['prob_[1,2,3]']}, true {examples[rid]['true_NSP']}")

lab, prob = sess.run(None, {"input": X})
log("Batch:", lab.dtype, lab.shape, "|", prob.dtype, prob.shape)
log("Labels within {1,2,3}:", set(np.unique(lab).tolist()) <= {1, 2, 3})
log("Probability rows sum to 1:", bool(np.allclose(prob.sum(1), 1, atol=1e-5)))
log("argmax(probabilities) matches label with class order [1,2,3]:", bool((np.array([1, 2, 3])[prob.argmax(1)] == lab).all()))
for name, bad in [("20 columns", X[:1, :20]), ("float64 dtype", X[:1].astype(np.float64))]:
    try:
        sess.run(None, {"input": bad}); log(f"Wrong input ({name}): ACCEPTED")
    except Exception as e:
        log(f"Wrong input ({name}): rejected ({type(e).__name__})")

src = ARTIFACTS / "final_lgbm_source.joblib"
if src.exists():
    import joblib
    clf = joblib.load(src)["model"]
    log(f"ONNX vs source LightGBM: label agreement {int((clf.predict(X) == lab).sum())}/{len(lab)}, "
        f"max |probability difference| {np.abs(clf.predict_proba(X) - prob).max():.2e}")
json.dump(examples, open(RESULTS / "verify_examples.json", "w"), indent=2)
(RESULTS / "onnx_verification.txt").write_text("\n".join(lines) + "\n")
