"""Phase 4-6: compare algorithms x imbalance strategies with grouped stratified 5-fold CV
on the TRAINING split only. SMOTE runs inside each training fold (imblearn Pipeline).
Writes results/cv_comparison.csv."""
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import make_scorer, recall_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from config import FINAL_DATASET, RESULTS, FEATURES, TARGET, SEED
warnings.filterwarnings("ignore")

df = pd.read_csv(FINAL_DATASET); sp = pd.read_csv(RESULTS / "split.csv")
assert (df.RecordID == sp.RecordID).all()
tr = sp.is_test.values == 0
X = df.loc[tr, FEATURES].values.astype(np.float32); y = df.loc[tr, TARGET].values; g = df.loc[tr, "GroupID"].values
cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g))
scoring = {"bal_acc": "balanced_accuracy", "f1_macro": "f1_macro", "acc": "accuracy",
           "rec_path": make_scorer(recall_score, labels=[3], average="macro"),
           "rec_susp": make_scorer(recall_score, labels=[2], average="macro")}

def pipe(est, scale=False, smote=False):
    steps = ([("scale", StandardScaler())] if scale else []) + ([("smote", SMOTE(random_state=SEED))] if smote else [])
    return Pipeline(steps + [("clf", est)])

cands = []
for imb in ["none", "balanced", "smote"]:
    cw = "balanced" if imb == "balanced" else None; sm = imb == "smote"
    cands += [
        ("LogReg", imb, pipe(LogisticRegression(max_iter=5000, class_weight=cw, random_state=SEED), True, sm), {"clf__C": [0.1, 1, 10]}),
        ("RandomForest", imb, pipe(RandomForestClassifier(n_estimators=300, class_weight=cw, random_state=SEED, n_jobs=1), False, sm),
         {"clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 3]}),
        ("ExtraTrees", imb, pipe(ExtraTreesClassifier(n_estimators=300, class_weight=cw, random_state=SEED, n_jobs=1), False, sm),
         {"clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 3]}),
        ("HistGB", imb, pipe(HistGradientBoostingClassifier(max_iter=300, class_weight=cw, random_state=SEED), False, sm),
         {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]}),
        ("LightGBM", imb, pipe(LGBMClassifier(n_estimators=300, class_weight=cw, random_state=SEED, verbose=-1, n_jobs=1), False, sm),
         {"clf__learning_rate": [0.05, 0.1], "clf__num_leaves": [15, 31]}),
        ("SVM-RBF", imb, pipe(SVC(kernel="rbf", class_weight=cw, random_state=SEED), True, sm), {"clf__C": [1, 10, 100]}),
    ]
    if imb != "balanced":   # these estimators have no class_weight option
        cands += [
            ("KNN", imb, pipe(KNeighborsClassifier(weights="distance"), True, sm), {"clf__n_neighbors": [5, 11, 21]}),
            ("MLP", imb, pipe(MLPClassifier(max_iter=2000, random_state=SEED), True, sm),
             {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-3, 1e-2]}),
        ]

rows = []
for name, imb, p, grid in cands:
    t = time.time()
    gs = GridSearchCV(p, grid, scoring=scoring, refit="bal_acc", cv=cv, n_jobs=4).fit(X, y)
    i, r = gs.best_index_, gs.cv_results_
    rows.append({"model": name, "imbalance": imb,
                 "best_params": json.dumps({k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in gs.best_params_.items()}),
                 "cv_bal_acc": r["mean_test_bal_acc"][i], "cv_bal_acc_sd": r["std_test_bal_acc"][i],
                 "cv_f1_macro": r["mean_test_f1_macro"][i], "cv_acc": r["mean_test_acc"][i],
                 "cv_rec_susp": r["mean_test_rec_susp"][i], "cv_rec_path": r["mean_test_rec_path"][i]})
    print(f"{name:13s} {imb:9s} bal_acc={rows[-1]['cv_bal_acc']:.4f} ± {rows[-1]['cv_bal_acc_sd']:.4f}  ({time.time() - t:.1f}s)", flush=True)

res = pd.DataFrame(rows).sort_values("cv_bal_acc", ascending=False)
res.to_csv(RESULTS / "cv_comparison.csv", index=False)
print("\nBest:", res.iloc[0][["model", "imbalance", "best_params", "cv_bal_acc"]].to_dict())
