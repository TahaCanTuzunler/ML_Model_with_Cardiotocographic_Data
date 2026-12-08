"""Phase 1-2: data quality assessment of the original CTG.xls (read-only).
Writes results/data_assessment.txt."""
import re
import numpy as np
import pandas as pd
from config import RAW_XLS, RESULTS

lines = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

data = pd.read_excel(RAW_XLS, "Data", header=1).iloc[0:2126]          # rows below 2126 are column summaries
data = data.loc[:, ~data.columns.astype(str).str.startswith("Unnamed")]
raw = pd.read_excel(RAW_XLS, "Raw Data", header=0).iloc[1:2127].reset_index(drop=True)
d = data.rename(columns={"AC.1": "AC_s", "FM.1": "FM_s", "UC.1": "UC_s", "DL.1": "DL_s", "DS.1": "DS_s", "DP.1": "DP_s"})
F = ["LB", "AC_s", "FM_s", "UC_s", "DL_s", "DS_s", "DP_s", "ASTV", "MSTV", "ALTV", "MLTV", "Width", "Min", "Max",
     "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
X = d[F].astype(float)

log("== Shape and alignment ==")
log("Data sheet:", data.shape, "| Raw Data sheet:", raw.shape)
log("Sheets aligned (b, e, NSP identical):", bool((d.b.values == raw.b.values).all() and (d.NSP.values == raw.NSP.values).all()))
dur = d.e - d.b
log("Per-second columns == count / (e - b):", all(np.allclose(d[c] / dur, d[c + "_s"]) for c in ["AC", "FM", "UC", "DL", "DS", "DP"]))

log("\n== Missing values ==")
log("Missing cells in 21 features + NSP:", int(d[F + ["NSP"]].isna().sum().sum()))

log("\n== Descriptive statistics (21 features) ==")
log(X.describe().T[["mean", "std", "min", "50%", "max"]].round(5).to_string())

log("\n== Target NSP ==")
vc = d.NSP.value_counts().sort_index()
for k, v in vc.items():
    log(f"  {int(k)}: {v} ({v / len(d) * 100:.2f}%)")

log("\n== Constant / near-constant ==")
log("DR unique values:", d.DR.unique().tolist())
for c in F:
    top = X[c].value_counts(normalize=True).iloc[0]
    if top > 0.9:
        log(f"  {c}: {top:.1%} of records share the value {X[c].value_counts().index[0]}")

log("\n== Duplicates ==")
full = X.assign(NSP=d.NSP)
log("Extra exact copies (21 features + NSP):", int(full.duplicated().sum()))
log("Extra copies of feature vectors ignoring NSP:", int(X.duplicated().sum()))
g = full[X.duplicated(keep=False)].groupby(F).NSP.nunique()
log("Duplicate feature groups with conflicting NSP:", int((g > 1).sum()))

log("\n== Plausibility ==")
bad = (X.Min > X[["Mode", "Mean", "Median"]].min(axis=1)) | (X.Max < X[["Mode", "Mean", "Median"]].max(axis=1))
log("Records with Mode/Mean/Median outside [Min, Max]:", raw.SegFile[bad].tolist())
log("Width == Max - Min for all records:", bool((X.Width == X.Max - X.Min).all()))
log("ASTV and ALTV within 0-100 %:", bool(X.ASTV.between(0, 100).all() and X.ALTV.between(0, 100).all()))

log("\n== Leakage check: expert pattern CLASS vs NSP ==")
log(pd.crosstab(d.CLASS.astype(int), d.NSP.astype(int)).to_string())
log("LBE identical to LB:", bool((raw.LBE == raw.LB).all()))

log("\n== Repeated measurements ==")
log("Unique examination files:", raw.FileName.nunique(), "for", len(raw), "records")
ov = sum(int((g.sort_values("b").b.values[1:] < g.sort_values("b").e.values[:-1]).sum())
         for _, g in d.assign(F=raw.FileName).groupby("F"))
log("Overlapping consecutive segments within files:", ov)
prefix = raw.FileName.astype(str).map(lambda s: re.sub(r"_\d+$", "", re.sub(r"\.\w+$", "", s)))
log("Patient-proxy groups (file name without trailing _N):", prefix.nunique())
log("Files whose segments carry more than one NSP label:",
    int((d.assign(F=raw.FileName).groupby("F").NSP.nunique() > 1).sum()))

(RESULTS / "data_assessment.txt").write_text("\n".join(lines) + "\n")
