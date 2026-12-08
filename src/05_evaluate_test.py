"""Phase 7: train the CV-selected configuration (LightGBM + SMOTE) on the training split and
evaluate it ONCE on the grouped held-out test set. Writes results/test_metrics.json and
results/test_predictions.csv."""
import json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, log_loss, classification_report)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from config import FINAL_DATASET, RESULTS, FEATURES, TARGET, SEED, FINAL_PARAMS
warnings.filterwarnings("ignore")

df = pd.read_csv(FINAL_DATASET); sp = pd.read_csv(RESULTS / "split.csv")
assert (df.RecordID == sp.RecordID).all()
tr = sp.is_test.values == 0; te = ~tr
Xtr, ytr = df.loc[tr, FEATURES].values.astype(np.float32), df.loc[tr, TARGET].values
Xte, yte = df.loc[te, FEATURES].values.astype(np.float32), df.loc[te, TARGET].values

pipe = Pipeline([("smote", SMOTE(random_state=SEED)), ("clf", LGBMClassifier(**FINAL_PARAMS))]).fit(Xtr, ytr)
ptr, pte, prob = pipe.predict(Xtr), pipe.predict(Xte), pipe.predict_proba(Xte)
classes = list(pipe.classes_)
cm = confusion_matrix(yte, pte, labels=[1, 2, 3])

def spec(k):
    tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]; fp = cm[:, k].sum() - cm[k, k]
    return tn / (tn + fp)

per = lambda fn, c: fn(yte, pte, labels=[c], average="macro")
out = {
    "train_accuracy": accuracy_score(ytr, ptr), "train_balanced_accuracy": balanced_accuracy_score(ytr, ptr),
    "test_accuracy": accuracy_score(yte, pte), "test_balanced_accuracy": balanced_accuracy_score(yte, pte),
    "test_precision_macro": precision_score(yte, pte, average="macro"), "test_recall_macro": recall_score(yte, pte, average="macro"),
    "test_f1_macro": f1_score(yte, pte, average="macro"),
    "test_precision_weighted": precision_score(yte, pte, average="weighted"), "test_recall_weighted": recall_score(yte, pte, average="weighted"),
    "test_f1_weighted": f1_score(yte, pte, average="weighted"),
    "test_roc_auc_ovr_macro": roc_auc_score(yte, prob, multi_class="ovr", average="macro", labels=classes),
    "test_roc_auc_ovr_weighted": roc_auc_score(yte, prob, multi_class="ovr", average="weighted", labels=classes),
    "test_log_loss": log_loss(yte, prob, labels=classes),
    "per_class": {int(c): {"precision": per(precision_score, c), "recall_sensitivity": per(recall_score, c),
                           "specificity": spec(k), "f1": per(f1_score, c),
                           "roc_auc_ovr": roc_auc_score((yte == c).astype(int), prob[:, classes.index(c)]),
                           "support": int((yte == c).sum())} for k, c in enumerate([1, 2, 3])},
    "confusion_matrix_rows_true_cols_pred_[1,2,3]": cm.tolist(),
    "n_train": int(tr.sum()), "n_test": int(te.sum()),
    "n_train_groups": int(df.loc[tr, "GroupID"].nunique()), "n_test_groups": int(df.loc[te, "GroupID"].nunique()),
    "smote_train_class_counts_after_resampling": {int(k): int(v) for k, v in zip(*np.unique(SMOTE(random_state=SEED).fit_resample(Xtr, ytr)[1], return_counts=True))},
    "calibration_mean_pred_vs_observed": {int(c): [float(prob[:, i].mean()), float((yte == c).mean())] for i, c in enumerate(classes)},
}
json.dump(out, open(RESULTS / "test_metrics.json", "w"), indent=2, default=float)
pd.DataFrame({"RecordID": df.loc[te, "RecordID"].values, "true_NSP": yte, "pred_NSP": pte,
              "p_normal": prob[:, 0], "p_suspect": prob[:, 1], "p_pathological": prob[:, 2]}
             ).to_csv(RESULTS / "test_predictions.csv", index=False, float_format="%.6f")
print(classification_report(yte, pte, digits=4, target_names=["Normal", "Suspect", "Pathological"]))
print(f"Train acc {out['train_accuracy']:.4f} | Test acc {out['test_accuracy']:.4f} | Test bal acc {out['test_balanced_accuracy']:.4f}"
      f" | ROC-AUC {out['test_roc_auc_ovr_macro']:.4f}")
