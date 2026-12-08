"""Phase 2-3: build the cleaned, de-identified dataset -> submission/Final_Dataset.csv.
The original data/raw/CTG.xls is only read, never modified."""
import re
import pandas as pd
from config import RAW_XLS, FINAL_DATASET, FEATURES, TARGET

data = pd.read_excel(RAW_XLS, "Data", header=1).iloc[0:2126].reset_index(drop=True)
raw = pd.read_excel(RAW_XLS, "Raw Data", header=0).iloc[1:2127].reset_index(drop=True)
assert (data["b"].values == raw["b"].values).all() and (data["NSP"].values == raw["NSP"].values).all()

# AC/FM/UC/DL/DS/DP: the Data sheet's per-second columns (AC.1 ... DP.1), not the raw counts
source_col = {f: f for f in FEATURES} | {c: c + ".1" for c in ["AC", "FM", "UC", "DL", "DS", "DP"]}
df = pd.DataFrame({f: data[source_col[f]].astype(float) for f in FEATURES})
df[TARGET] = data["NSP"].astype(int)

# Patient proxy: examination file name without extension and trailing _N, stored only as an anonymous integer
prefix = raw["FileName"].astype(str).map(lambda s: re.sub(r"_\d+$", "", re.sub(r"\.\w+$", "", s)))
df.insert(0, "GroupID", pd.factorize(prefix)[0] + 1)
df.insert(0, "RecordID", raw["SegFile"].astype(str).str.replace(".txt", "", regex=False))

# Remove exact duplicate copies (same group, identical features and label); keep the first occurrence
dup = df.duplicated(FEATURES + [TARGET, "GroupID"], keep="first")
print("Removed exact duplicate copies:", int(dup.sum()), df.loc[dup, "RecordID"].tolist())
df = df.loc[~dup].reset_index(drop=True)
print("Eligible records:", len(df), "| groups:", df.GroupID.nunique(),
      "| NSP:", df[TARGET].value_counts().sort_index().to_dict())
df[["RecordID", "GroupID"] + FEATURES + [TARGET]].to_csv(FINAL_DATASET, index=False, float_format="%.10g")
print("Saved", FINAL_DATASET)
