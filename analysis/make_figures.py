"""
Figures 2-6 of the paper (dataset, resampling, feature selection, classifiers, importance).

The plotted values are those printed by bee_health_pipeline.py (resampling, feature-selection
and classifier tables); they are written out below so that the figures can be redrawn without
re-running the pipeline.
Feature importances are recomputed with the identical v1 settings
(StandardScaler -> stratified 80/20 split, random_state=42 -> SMOTE-ENN ->
RandomForest(100, random_state=42)); the script checks that the top feature
matches the original v1 importance chart.

Run:  python analysis/make_figures.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent.parent          # repository root
DATA = BASE / "data"
OUT = BASE / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ── Style (light, print) ─────────────────────────────────────
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HI, MUTED = "#257de0", "#b3b3b3"                         # highlight / de-emphasis
FAM = {"Colour": "#257de0", "Shape": "#f47230", "Texture": "#00b894"}  # validated slots 1-3
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.fontsize": 7.5, "legend.frameon": False, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def clean_axes(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("saved", name)


def dot_panels(df, label_col, highlight, metrics, titles, xlim, name, note=None):
    """Small multiples: one panel per metric, one dot per method, highlight one."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.1, 0.34 * len(df) + 0.9), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, m, t in zip(axes, metrics, titles):
        clean_axes(ax)
        is_hi = (df[label_col] == highlight).values
        ax.hlines(y, xlim[0], df[m], color=GRID, lw=0.8, zorder=1)
        ax.scatter(df[m][~is_hi], y[~is_hi], s=26, color=MUTED, zorder=2, linewidths=0)
        ax.scatter(df[m][is_hi], y[is_hi], s=46, color=HI, zorder=3, edgecolors="white", linewidths=1.2)
        best = df[m].max()
        ax.axvline(best, color=AXIS, lw=0.6, zorder=0)
        v = float(df[m][is_hi].iloc[0])
        ax.annotate(f"{v:.3f}", (v, y[is_hi][0]), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.2, color=INK, fontweight="bold")
        ax.set_xlim(*xlim)
        ax.set_title(t, loc="left")
        ax.set_yticks(y)
        ax.set_yticklabels(df[label_col])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == highlight:
            lab.set_fontweight("bold")
            lab.set_color(HI)
    if note:
        fig.text(0.01, -0.02, note, fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(w_pad=1.2)
    save(fig, name)


# ── Fig. 2 · Resampling comparison (RF, all 561 features) ────
res = pd.DataFrame({
    "Method": ["No resampling", "SMOTE", "ADASYN", "Borderline-SMOTE", "SMOTE-Tomek", "SMOTE-ENN", "SMOTE-NC"],
    "accuracy": [0.9720, 0.9758, 0.9720, 0.9691, 0.9758, 0.9739, 0.9758],
    "balanced_accuracy": [0.9442, 0.9543, 0.9481, 0.9415, 0.9543, 0.9584, 0.9543],
    "f1_macro": [0.9580, 0.9606, 0.9556, 0.9502, 0.9606, 0.9603, 0.9606],
    "g_mean": [0.9672, 0.9738, 0.9701, 0.9664, 0.9738, 0.9760, 0.9738],
})
dot_panels(res, "Method", "SMOTE-ENN",
           ["accuracy", "balanced_accuracy", "f1_macro", "g_mean"],
           ["Accuracy", "Balanced accuracy", "Macro F1", "G-mean"],
           (0.935, 0.980), "fig2_resampling")

# ── Fig. 3 · Feature selection: size vs. performance ────────
fs = pd.DataFrame({
    "Method": ["All features", "Variance threshold", "Mutual information", "ANOVA F-test",
               "RF importance (top 25%)", "Extra-Trees SFM"],
    "n": [561, 552, 100, 100, 141, 170],
    "accuracy": [0.9749, 0.9749, 0.9710, 0.9681, 0.9768, 0.9720],
    "f1_macro": [0.9621, 0.9613, 0.9553, 0.9364, 0.9645, 0.9591],
    "g_mean": [0.9762, 0.9766, 0.9728, 0.9566, 0.9779, 0.9753],
})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6))
offsets = {"All features": (6, 6), "Variance threshold": (6, -11), "Mutual information": (6, -12),
           "ANOVA F-test": (6, 3), "RF importance (top 25%)": (6, 5), "Extra-Trees SFM": (6, 5)}
for ax, m, t in zip(axes, ["accuracy", "f1_macro"], ["Accuracy", "Macro F1"]):
    clean_axes(ax, grid_axis="both")
    hi = fs["Method"].str.startswith("RF importance").values
    ax.scatter(fs["n"][~hi], fs[m][~hi], s=30, color=MUTED, linewidths=0, zorder=2)
    ax.scatter(fs["n"][hi], fs[m][hi], s=52, color=HI, edgecolors="white", linewidths=1.2, zorder=3)
    for _, r in fs.iterrows():
        bold = r["Method"].startswith("RF importance")
        ax.annotate(r["Method"], (r["n"], r[m]), xytext=offsets[r["Method"]], textcoords="offset points",
                    fontsize=7, color=HI if bold else INK2, fontweight="bold" if bold else "normal")
    ax.set_xlim(40, 760)
    ax.set_xlabel("Number of selected features")
    ax.set_title(t, loc="left")
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax.tick_params(axis="y", labelcolor=INK2)
axes[0].set_ylim(0.965, 0.980)
axes[1].set_ylim(0.930, 0.970)
fig.tight_layout(w_pad=2.5)
save(fig, "fig3_feature_selection")

# ── Fig. 4 · Classifier comparison (health, 6 classes) ───────
clf = pd.DataFrame({
    "Classifier": ["Random Forest", "Extra Trees", "Gradient Boosting", "SVM (RBF)", "k-NN (k = 7)", "Decision Tree"],
    "accuracy": [0.9739, 0.9749, 0.9565, 0.9729, 0.9333, 0.9227],
    "balanced_accuracy": [0.9593, 0.9622, 0.9239, 0.9660, 0.9419, 0.8796],
    "f1_macro": [0.9604, 0.9622, 0.9277, 0.9608, 0.9123, 0.8794],
    "g_mean": [0.9765, 0.9782, 0.9568, 0.9802, 0.9645, 0.9295],
})
dot_panels(clf, "Classifier", "SVM (RBF)",
           ["accuracy", "balanced_accuracy", "f1_macro", "g_mean"],
           ["Accuracy", "Balanced accuracy", "Macro F1", "G-mean"],
           (0.86, 0.99), "fig4_classifiers")

# ── Fig. 5 · Confusion matrix of SVM (RBF) ───────────────────
names = ["Varroa, small\nhive beetles", "Ant problems", "Few varroa,\nhive beetles",
         "Healthy", "Hive being\nrobbed", "Missing\nqueen"]
cm = np.array([[88, 0, 7, 0, 0, 0],
               [0, 90, 0, 0, 1, 0],
               [10, 0, 106, 0, 0, 0],
               [0, 3, 6, 668, 0, 0],
               [0, 0, 0, 1, 49, 0],
               [0, 0, 0, 0, 0, 6]])
assert cm.sum() == 1035 and np.trace(cm) == 1007
rown = cm / cm.sum(axis=1, keepdims=True)
from matplotlib.colors import LinearSegmentedColormap
blues = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(4.9, 4.2))
im = ax.imshow(rown, cmap=blues, vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        if cm[i, j] == 0:
            continue
        dark = rown[i, j] > 0.55
        ax.text(j, i - 0.12, f"{rown[i, j]*100:.1f}%", ha="center", va="center", fontsize=7.6,
                color="white" if dark else INK, fontweight="bold")
        ax.text(j, i + 0.2, f"n = {cm[i, j]}", ha="center", va="center", fontsize=6.4,
                color="white" if dark else INK2)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels(names, fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
ax.set_yticklabels(names, fontsize=7)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-.5, 6, 1), minor=True); ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=0)
cb.set_label("Row-normalised rate (recall on the diagonal)", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig5_confusion_matrix")

# ── Fig. 6 · Feature importance (recomputed with v1 settings) ─
print("Recomputing RF importances with the v1 settings …")
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

META = ["file", "health", "health_encoded", "pollen_carrying", "pollen_encoded",
        "combined_label", "combined_encoded", "sub_encoded"]
feat_df = pd.read_csv(DATA / "extracted_features.csv")
feat_cols = [c for c in feat_df.columns if c not in META]
X = np.nan_to_num(feat_df[feat_cols].values.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
y = feat_df["health_encoded"].values
Xs = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)
counts = np.bincount(y_tr); k = max(1, min(5, counts[counts > 0].min() - 1))
X_r, y_r = SMOTEENN(smote=SMOTE(random_state=42, k_neighbors=k), random_state=42).fit_resample(X_tr, y_tr)
print("SMOTE-ENN training class counts:", np.bincount(y_r).tolist(), "total", len(y_r))
imp = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(X_r, y_r).feature_importances_
order = np.argsort(imp)[::-1]
top = feat_cols[order[0]]
print("Top feature:", top, round(float(imp[order[0]]), 4))
assert top == "hist_hsv_S_21", "importances do not reproduce the v1 chart"
sel = imp >= np.percentile(imp, 75)
print("Selected features:", int(sel.sum()))


def family(c):
    if c.startswith(("hist_rgb", "hist_hsv", "stat_")):
        return "Colour"
    if c.startswith("lbp"):
        return "Texture"
    return "Shape"


def pretty(c):
    p = c.split("_")
    if c.startswith("hist_rgb"):
        # v1 computes these histograms on the OpenCV BGR array but names the columns R, G, B,
        # so column "R" holds the blue channel and column "B" the red channel (verified in
        # extra_analysis.py). Labels below use the true channel.
        true_ch = {"R": "Blue", "G": "Green", "B": "Red"}[p[2]]
        return f"{true_ch} hist., bin {p[3]}"
    if c.startswith("hist_"):
        return f"{p[1].upper()} hist. {p[2]}, bin {p[3]}"
    if c.startswith("stat_"):
        return f"{p[1].upper()} {p[2]} {p[3]}"
    if c.startswith("lbp"):
        return f"LBP bin {p[1]}"
    if c.startswith("hog"):
        return f"HOG {p[1]}"
    if c.startswith("hu"):
        return f"Hu moment {p[1]}"
    return c.replace("_", " ")


fam = np.array([family(c) for c in feat_cols])
fam_tbl = pd.DataFrame({
    "family": list(FAM),
    "total": [int((fam == f).sum()) for f in FAM],
    "selected": [int(((fam == f) & sel).sum()) for f in FAM],
    "importance": [float(imp[fam == f].sum()) for f in FAM],
})
fam_tbl.to_csv(OUT / "feature_family_summary.csv", index=False)
print(fam_tbl)
pd.DataFrame({"feature": np.array(feat_cols)[order[:30]], "importance": imp[order[:30]],
              "family": fam[order[:30]]}).to_csv(OUT / "top30_features.csv", index=False)

fig = plt.figure(figsize=(7.1, 3.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.55)
ax = fig.add_subplot(gs[0])
clean_axes(ax)
n_top = 20
idx = order[:n_top][::-1]
ax.barh(range(n_top), imp[idx], height=0.68, color=[FAM[fam[i]] for i in idx], linewidth=0)
ax.set_yticks(range(n_top)); ax.set_yticklabels([pretty(feat_cols[i]) for i in idx], fontsize=7)
ax.set_xlabel("Mean decrease in impurity")
ax.set_title("Top-20 features (Random Forest)", loc="left")
ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=c, label=f, markersize=6) for f, c in FAM.items()],
          loc="lower right")
ax2 = fig.add_subplot(gs[1])
clean_axes(ax2)
yy = np.arange(len(fam_tbl))[::-1]
ax2.barh(yy, fam_tbl["importance"], height=0.55, color=[FAM[f] for f in fam_tbl["family"]], linewidth=0)
for yv, r in zip(yy, fam_tbl.itertuples()):
    ax2.text(r.importance + 0.012, yv, f"{r.importance*100:.1f}%\n{r.selected} of {r.total} selected",
             va="center", fontsize=7, color=INK)
ax2.set_yticks(yy); ax2.set_yticklabels(fam_tbl["family"])
ax2.set_xlim(0, 1.0)
ax2.set_xlabel("Share of total importance")
ax2.set_title("By descriptor family", loc="left")
save(fig, "fig6_feature_importance")
print("done")
