"""Phase 5: grouped, stratified 80/20 holdout (no patient group in both train and test).
The test fold is chosen only by class-distribution similarity, never by model results."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import FINAL_DATASET, RESULTS, SEED, TARGET

df = pd.read_csv(FINAL_DATASET)
y, g = df[TARGET].values, df["GroupID"].values
overall = np.bincount(y, minlength=4)[1:] / len(y)
best = None
for i, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y, g)):
    dev = np.abs(np.bincount(y[te], minlength=4)[1:] / len(te) - overall).sum()
    if best is None or dev < best[0]:
        best = (dev, i, te)
is_test = np.zeros(len(df), dtype=int); is_test[best[2]] = 1
assert not set(g[is_test == 0]) & set(g[is_test == 1])
pd.DataFrame({"RecordID": df.RecordID, "is_test": is_test}).to_csv(RESULTS / "split.csv", index=False)
print(f"Fold {best[1]} held out | train {int((is_test == 0).sum())} records / {len(set(g[is_test == 0]))} groups"
      f" | test {int(is_test.sum())} records / {len(set(g[is_test == 1]))} groups")
print("Train NSP:", np.bincount(y[is_test == 0])[1:].tolist(), "| Test NSP:", np.bincount(y[is_test == 1])[1:].tolist())
