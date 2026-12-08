"""Phase 8-9: refit the approved configuration on ALL eligible records (SMOTE during training only)
and export the LightGBM classifier to ONNX -> submission/Trained_Model.onnx."""
import warnings
import joblib
import numpy as np
import pandas as pd
import onnx, onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from config import FINAL_DATASET, ONNX_MODEL, ARTIFACTS, RESULTS, FEATURES, TARGET, SEED, FINAL_PARAMS
warnings.filterwarnings("ignore")

df = pd.read_csv(FINAL_DATASET)
X = df[FEATURES].values.astype(np.float32); y = df[TARGET].values.astype(np.int64)
Xs, ys = SMOTE(random_state=SEED).fit_resample(X, y)          # training-time only; not part of the saved model
print("Real records:", len(y), np.bincount(y)[1:].tolist(), "| after SMOTE:", np.bincount(ys)[1:].tolist())
clf = LGBMClassifier(**FINAL_PARAMS).fit(Xs, ys)

joblib.dump({"model": clf, "features": FEATURES}, ARTIFACTS / "final_lgbm_source.joblib")   # local reference for the ONNX check
pd.DataFrame({"feature": FEATURES, "gain": clf.booster_.feature_importance("gain"),
              "splits": clf.booster_.feature_importance("split")}).to_csv(RESULTS / "feature_importance.csv", index=False)

onx = onnxmltools.convert_lightgbm(clf, initial_types=[("input", FloatTensorType([None, len(FEATURES)]))],
                                   zipmap=False, target_opset=15)
for o in onx.graph.output:                       # declare a dynamic batch dimension on every output
    dims = o.type.tensor_type.shape.dim
    if o.name == "label":
        del dims[:]; dims.add().dim_param = "N"
    else:
        dims[0].dim_param = "N"
onx.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
onx.doc_string = ("CTG fetal state (NSP) classifier: LightGBM trained with SMOTE on 2114 records. "
                  'Input "input": float32 [N,21] in order ' + ",".join(FEATURES) +
                  ". Outputs: label int64 (1=Normal, 2=Suspect, 3=Pathological), probabilities float32 [N,3] in class order 1,2,3.")
onx.producer_name = "onnxmltools-lightgbm"
onnx.checker.check_model(onx)
onnx.save(onx, ONNX_MODEL)
print("Saved", ONNX_MODEL)
