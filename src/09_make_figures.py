"""Figures for the README (static PNG, light surface). Colors: validated categorical slots 1-3
for the three NSP classes, a single blue ramp for magnitude, neutral inks for all text."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve
from config import RESULTS, IMAGES, FINAL_DATASET, CLASSES

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CLASS_COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}       # categorical slots 1-3 (validator: all checks pass)
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DPI = 100            # layout in CSS-like px; saved at 2x
plt.rcParams.update({"font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": AXIS, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14})

def style(ax, grid_axis="x"):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.spines["left" if grid_axis == "x" else "bottom"].set_color(AXIS)
    ax.spines["bottom" if grid_axis == "x" else "left"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1, linestyle="-"); ax.set_axisbelow(True)
    ax.tick_params(length=0)

def px_to_data(ax, px_x, px_y):
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (px_x, px_y)])
    return abs(x1 - x0), abs(y1 - y0)

def rounded_hbar(ax, y, value, thickness, color, r_px=4, left=0.0):
    """Horizontal bar: square at the baseline, 4px rounded data-end."""
    rx, ry = px_to_data(ax, r_px, r_px); h = thickness / 2
    rx = min(rx, (value - left)); k = 0.5523
    x1, y0, y1 = left + value - left, y - h, y + h
    verts = [(left, y0), (x1 - rx, y0), (x1 - rx + k * rx, y0), (x1, y0 + ry - k * ry), (x1, y0 + ry),
             (x1, y1 - ry), (x1, y1 - ry + k * ry), (x1 - rx + k * rx, y1), (x1 - rx, y1), (left, y1), (left, y0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=3))

def bar_thickness(ax, px=20):
    return px_to_data(ax, 0, px)[1]

def save(fig, name):
    fig.savefig(IMAGES / name, dpi=DPI * 2, bbox_inches="tight", facecolor=SURFACE); plt.close(fig)
    print("saved", name)

df = pd.read_csv(FINAL_DATASET)
t = json.load(open(RESULTS / "test_metrics.json"))
cv = pd.read_csv(RESULTS / "cv_comparison.csv")
pred = pd.read_csv(RESULTS / "test_predictions.csv")
fi = pd.read_csv(RESULTS / "feature_importance.csv")

# 1. Class distribution -------------------------------------------------------------------------
counts = df.NSP.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=DPI)
ax.set_xlim(0, counts.max() * 1.18); ax.set_ylim(-0.6, 2.6); ax.invert_yaxis(); fig.canvas.draw()
th = bar_thickness(ax, 22)
for i, (c, n) in enumerate(counts.items()):
    rounded_hbar(ax, i, n, th, CLASS_COLOR[c])
    ax.text(n + counts.max() * 0.015, i, f"{n:,}", va="center", color=INK, fontsize=10.5)
ax.set_yticks(range(3), [f"{CLASSES[c]} ({c}) · {n / len(df):.1%}" for c, n in counts.items()]); ax.set_xlabel("Records")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
style(ax); ax.set_title(f"Class distribution of the target NSP  ·  {len(df):,} eligible records")
save(fig, "class_distribution.png")

# 2. CV comparison (dot plot) -------------------------------------------------------------------
order = cv.groupby("model").cv_bal_acc.max().sort_values().index.tolist()
marks = {"none": dict(marker="o", s=60, facecolor=SURFACE, edgecolor="#9c9c9c", label="No correction"),
         "balanced": dict(marker="s", s=56, facecolor="#9c9c9c", edgecolor=SURFACE, label="Class weights"),
         "smote": dict(marker="D", s=60, facecolor="#257de0", edgecolor=SURFACE, label="SMOTE (inside training folds)")}
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=DPI)
for j, m in enumerate(order):
    sub = cv[cv.model == m].set_index("imbalance").cv_bal_acc
    ax.plot([sub.min(), sub.max()], [j, j], color=GRID, linewidth=2, solid_capstyle="round", zorder=1)
for imb, kw in marks.items():
    sub = cv[cv.imbalance == imb].set_index("model").reindex(order)
    ax.scatter(sub.cv_bal_acc, range(len(order)), linewidths=2, zorder=3, **kw)
best = cv.iloc[0]
ax.text(best.cv_bal_acc + 0.0015, order.index(best.model) + 0.42,
        f"Selected: {best.model} + SMOTE  {best.cv_bal_acc:.3f} ± {best.cv_bal_acc_sd:.3f}",
        ha="right", va="bottom", fontsize=10, color=INK)
ax.set_yticks(range(len(order)), order); ax.set_xlabel("Balanced accuracy (grouped 5-fold CV, training split)")
ax.set_xlim(0.72, 0.90); ax.set_ylim(-0.6, len(order) - 0.1); style(ax)
ax.legend(loc="lower right", frameon=False, labelcolor=INK2, fontsize=9.5)
ax.set_title("Model comparison: 8 algorithms × 3 imbalance strategies")
save(fig, "cv_model_comparison.png")

# 3. Confusion matrix -----------------------------------------------------------------------------
cm = np.array(t["confusion_matrix_rows_true_cols_pred_[1,2,3]"]); rowp = cm / cm.sum(1, keepdims=True)
cmap = LinearSegmentedColormap.from_list("blue", ["#f4f9ff"] + BLUE_RAMP)
fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=DPI)
ax.imshow(rowp, cmap=cmap, vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        dark = rowp[i, j] > 0.55
        ax.text(j, i - 0.09, f"{cm[i, j]}", ha="center", va="center", fontsize=15, fontweight="bold", color="#ffffff" if dark else INK)
        ax.text(j, i + 0.2, f"{rowp[i, j]:.1%}", ha="center", va="center", fontsize=9.5, color="#ffffff" if dark else INK2)
names = [CLASSES[c] for c in (1, 2, 3)]
ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True)
ax.grid(which="minor", color=SURFACE, linewidth=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"Confusion matrix · held-out test set ({t['n_test']} records)\nShading = share of the true class (row)", fontsize=12)
save(fig, "confusion_matrix.png")

# 4. Per-class metrics (grouped bars, colored by class) -------------------------------------------
metrics = [("recall_sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("precision", "Precision"), ("f1", "F1-score")]
fig, ax = plt.subplots(figsize=(8, 4.8), dpi=DPI)
ax.set_xlim(0, 1.13); ax.set_ylim(len(metrics) - 0.35, -0.65); fig.canvas.draw()
th = bar_thickness(ax, 14); gap = bar_thickness(ax, 2)
for i, (key, lab) in enumerate(metrics):
    for k, c in enumerate((1, 2, 3)):
        v = t["per_class"][str(c)][key]; y = i + (k - 1) * (th + gap)
        rounded_hbar(ax, y, v, th, CLASS_COLOR[c])
        ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(metrics)), [m[1] for m in metrics]); ax.set_xlabel("Score (one-vs-rest, held-out test set)")
style(ax)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=CLASS_COLOR[c], label=CLASSES[c]) for c in (1, 2, 3)], loc="lower left",
          frameon=False, labelcolor=INK2, fontsize=9.5, ncol=3, bbox_to_anchor=(-0.01, 1.0), handlelength=1.2)
ax.set_title("Per-class test performance", pad=34)
save(fig, "per_class_metrics.png")

# 5. ROC curves -----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=DPI)
ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=1)
pcol = {1: "p_normal", 2: "p_suspect", 3: "p_pathological"}
for c in (1, 2, 3):
    fpr, tpr, _ = roc_curve((pred.true_NSP == c).astype(int), pred[pcol[c]])
    ax.plot(fpr, tpr, color=CLASS_COLOR[c], linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3,
            label=f"{CLASSES[c]}  AUC {t['per_class'][str(c)]['roc_auc_ovr']:.3f}")
ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect("equal")
ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(color=GRID, linewidth=1); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(loc="lower right", frameon=False, labelcolor=INK2, fontsize=10)
ax.set_title(f"ROC curves, one-vs-rest · test set\nMacro ROC-AUC {t['test_roc_auc_ovr_macro']:.3f}", fontsize=12)
save(fig, "roc_curves.png")

# 6. Feature importance (final model) ---------------------------------------------------------------
fi = fi.assign(share=fi.gain / fi.gain.sum()).sort_values("share", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=DPI)
ax.set_xlim(0, fi.share.max() * 1.16); ax.set_ylim(len(fi) - 0.4, -0.6); fig.canvas.draw()
th = bar_thickness(ax, 14)
for i, r in fi.iterrows():
    rounded_hbar(ax, i, r.share, th, "#257de0")
    if i < 5: ax.text(r.share + fi.share.max() * 0.012, i, f"{r.share:.1%}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(range(len(fi)), fi.feature); ax.set_xlabel("Share of total split gain (final model)")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); style(ax)
ax.set_title("Feature importance · LightGBM final model (gain)")
save(fig, "feature_importance.png")
