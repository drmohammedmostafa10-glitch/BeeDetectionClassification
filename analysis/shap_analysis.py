"""
Explainability analysis (BeeHealth-XAI) of the v1 health-classification models.

No part of the v1 pipeline is changed. The script re-creates the exact v1 training set
(StandardScaler -> stratified 80/20 split, seed 42 -> SMOTE-ENN -> RF-importance top 25 %,
141 features), re-trains the v1 extra-trees and RBF-SVM models, ASSERTS that they reproduce
the v1 hold-out accuracies, and then explains them:
  * exact TreeSHAP values of the extra-trees model for all 1,035 hold-out images
  * permutation importance of the RBF-SVM (drop in balanced accuracy, 10 repeats)
  * group (family-level) permutation importance for both models
Figures: fig_shap_classwise, fig_shap_beeswarm, fig_shap_local, fig_permutation.

Run:  python analysis/shap_analysis.py   (SHAP values are cached in outputs/results/shap_cache.npz;
      the images are needed for the thumbnails of fig_shap_local)
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

BASE = Path(__file__).resolve().parent.parent          # repository root
DATA = BASE / "data"
IMG_DIR = Path(os.environ.get("BEE_IMG_DIR", DATA / "bee_imgs" / "bee_imgs"))
FIG = BASE / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
OUT = BASE / "outputs" / "results"
OUT.mkdir(parents=True, exist_ok=True)
RS = 42

# ── style (same as the other paper figures) ──────────────────────────────────
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HI, MUTED, HI2 = "#257de0", "#b3b3b3", "#f47230"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.fontsize": 7.5, "legend.frameon": False, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
# diverging map for feature values: blue (low) - neutral grey - orange (high)
DIV = LinearSegmentedColormap.from_list("div", [HI, "#d9d9d9", HI2])


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("saved", name, flush=True)


def family(c):
    if c.startswith(("hist_rgb", "hist_hsv", "stat_")):
        return "Colour"
    if c.startswith("lbp"):
        return "Texture"
    return "Shape"


def pretty(c):
    p = c.split("_")
    if c.startswith("hist_rgb"):   # v1 histograms were computed on the BGR array: R<->B swapped
        return f"{ {'R': 'Blue', 'G': 'Green', 'B': 'Red'}[p[2]] } hist., bin {p[3]}"
    if c.startswith("hist_hsv"):
        return f"{p[2]} hist., bin {p[3]}"
    if c.startswith("stat_bgr"):
        ch = {"B": "Blue", "G": "Green", "R": "Red"}[p[2]]
        return f"{ch} { {'mean': 'mean', 'std': 'SD', 'skew': 'skewness', 'kurt': 'kurtosis'}[p[3]]}"
    if c.startswith("stat_hsv"):
        return f"{p[2]} { {'mean': 'mean', 'std': 'SD', 'skew': 'skewness', 'kurt': 'kurtosis'}[p[3]]}"
    if c.startswith("lbp"):
        return f"LBP bin {p[1]}"
    if c.startswith("hog"):
        return f"HOG {p[1]}"
    if c.startswith("hu"):
        return f"Hu moment {p[1]}"
    return {"edge_mean": "Edge mean", "edge_std": "Edge SD", "edge_max": "Edge max",
            "edge_density": "Edge density"}.get(c, c)


# ── 1. v1 data, selection and models ─────────────────────────────────────────
META = ["file", "health", "health_encoded", "pollen_carrying", "pollen_encoded",
        "combined_label", "combined_encoded", "sub_encoded"]
feat_df = pd.read_csv(DATA / "extracted_features.csv")
feat_cols = [c for c in feat_df.columns if c not in META]
X = np.nan_to_num(feat_df[feat_cols].values.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
y = feat_df["health_encoded"].values
CLASSES = sorted(feat_df["health"].unique())
NAME = {"Varroa, Small Hive Beetles": "Varroa, small hive beetles", "ant problems": "Ant problems",
        "few varrao, hive beetles": "Few Varroa, hive beetles", "healthy": "Healthy",
        "hive being robbed": "Hive being robbed", "missing queen": "Missing queen"}
LBL = [NAME[c] for c in CLASSES]
K = len(CLASSES)

Xs = StandardScaler().fit_transform(X)
idx = np.arange(len(y))
X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(Xs, y, idx, test_size=0.2,
                                                      random_state=RS, stratify=y)
X_res, y_res = SMOTEENN(smote=SMOTE(random_state=RS, k_neighbors=5),
                        random_state=RS).fit_resample(X_tr, y_tr)
assert np.bincount(y_res).tolist() == [2705, 2707, 2701, 2227, 2707, 2707]
imp = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RS).fit(X_res, y_res).feature_importances_
mask = imp >= np.percentile(imp, 75)
assert mask.sum() == 141
Xtr_s, Xte_s = X_res[:, mask], X_te[:, mask]
sel_cols = [c for c, m in zip(feat_cols, mask) if m]
sel_names = [pretty(c) for c in sel_cols]
sel_fam = np.array([family(c) for c in sel_cols])

et = ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RS).fit(Xtr_s, y_res)
svm = SVC(kernel="rbf", random_state=RS, probability=True, cache_size=500).fit(Xtr_s, y_res)
p_et, p_svm = et.predict(Xte_s), svm.predict(Xte_s)
assert round(accuracy_score(y_te, p_et), 4) == 0.9749, accuracy_score(y_te, p_et)
assert round(accuracy_score(y_te, p_svm), 4) == 0.9729, accuracy_score(y_te, p_svm)
print("v1 models reproduced: ET 0.9749, SVM 0.9729", flush=True)

# ── 2. TreeSHAP for extra trees (exact, path-dependent) ──────────────────────
CACHE = OUT / "shap_cache.npz"
if CACHE.exists():
    z = np.load(CACHE)
    sv, base_val = z["sv"], z["base"]
    print("loaded cached SHAP values", sv.shape, flush=True)
else:
    expl = shap.TreeExplainer(et)
    t0 = time.perf_counter()
    chunks = []
    for s in range(0, len(Xte_s), 45):
        chunks.append(np.asarray(expl.shap_values(Xte_s[s:s + 45], check_additivity=False)))
        print(f"  SHAP {min(s + 45, len(Xte_s))}/{len(Xte_s)}  {time.perf_counter() - t0:.0f}s", flush=True)
    sv = np.concatenate(chunks, axis=0)              # (n, features, classes)
    base_val = np.asarray(expl.expected_value)
    np.savez(CACHE, sv=sv, base=base_val)
assert sv.shape == (len(Xte_s), 141, K), sv.shape
# local accuracy check: base + sum(phi) == predicted probability
proba_et = et.predict_proba(Xte_s)
recon = base_val[None, :] + sv.sum(axis=1)
print("max |additivity error|:", float(np.abs(recon - proba_et).max()), flush=True)

abs_mean = np.abs(sv).mean(axis=0)                   # (features, classes)
glob = abs_mean.mean(axis=1)                         # mean over classes
fam_share = {f: float(glob[sel_fam == f].sum() / glob.sum()) for f in ["Colour", "Shape", "Texture"]}
order_glob = np.argsort(glob)[::-1]
pd.DataFrame({"feature": sel_cols, "label": sel_names, "family": sel_fam, "mean_abs_shap": glob,
              **{f"mean_abs_shap_{LBL[k]}": abs_mean[:, k] for k in range(K)}}) \
    .sort_values("mean_abs_shap", ascending=False).to_csv(OUT / "shap_importance_et.csv", index=False)

# ── 3. Permutation importance (SVM features; families for SVM and ET) ────────
PI_CSV = OUT / "permutation_svm.csv"
if PI_CSV.exists():
    pi_df = pd.read_csv(PI_CSV)
else:
    t0 = time.perf_counter()
    pi = permutation_importance(svm, Xte_s, y_te, scoring="balanced_accuracy", n_repeats=10,
                                random_state=RS, n_jobs=-1)
    pi_df = pd.DataFrame({"feature": sel_cols, "label": sel_names, "family": sel_fam,
                          "drop_mean": pi.importances_mean, "drop_sd": pi.importances_std})
    pi_df.to_csv(PI_CSV, index=False)
    print(f"permutation importance done in {time.perf_counter() - t0:.0f}s", flush=True)


def group_perm(model, n_rep=10):
    rng = np.random.default_rng(RS)
    base = balanced_accuracy_score(y_te, model.predict(Xte_s))
    res = {}
    for f in ["Colour", "Shape", "Texture"]:
        cols = np.where(sel_fam == f)[0]
        drops = []
        for _ in range(n_rep):
            Xp = Xte_s.copy()
            Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]   # permute the whole block jointly
            drops.append(base - balanced_accuracy_score(y_te, model.predict(Xp)))
        res[f] = (float(np.mean(drops)), float(np.std(drops)))
    return base, res


b_svm, g_svm = group_perm(svm)
b_et, g_et = group_perm(et)
info = {"shap_family_share_et": fam_share, "svm_bacc": b_svm, "et_bacc": b_et,
        "group_perm_svm": g_svm, "group_perm_et": g_et,
        "n_selected_by_family": {f: int((sel_fam == f).sum()) for f in ["Colour", "Shape", "Texture"]},
        "top10_shap_et": [sel_names[j] for j in order_glob[:10]],
        "top10_perm_svm": pi_df.sort_values("drop_mean", ascending=False).label.head(10).tolist()}
json.dump(info, open(OUT / "xai_summary.json", "w"), indent=2)
print(json.dumps(info, indent=2), flush=True)

# ── 4. Figures ───────────────────────────────────────────────────────────────
FAMC = {"Colour": HI, "Shape": HI2, "Texture": "#00b894"}

# 4a. class-wise SHAP importance (small multiples)
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
TOPN = 8
xmax = abs_mean.max() * 1.18
for k, ax in enumerate(axes.ravel()):
    o = np.argsort(abs_mean[:, k])[::-1][:TOPN][::-1]
    ax.barh(range(TOPN), abs_mean[o, k], color=[FAMC[sel_fam[j]] for j in o], height=0.66)
    ax.set_yticks(range(TOPN))
    ax.set_yticklabels([sel_names[j] for j in o], fontsize=7)
    ax.set_xlim(0, xmax)
    ax.set_title(LBL[k], fontsize=8)
    clean(ax)
    if k >= 3:
        ax.set_xlabel("Mean |SHAP value|")
from matplotlib.patches import Patch
fig.legend([Patch(color=FAMC[f]) for f in FAMC], list(FAMC), loc="lower center", ncol=3,
           bbox_to_anchor=(0.55, -0.02), title=None)
fig.subplots_adjust(wspace=1.05, hspace=0.42, bottom=0.14, left=0.17)
save(fig, "fig_shap_classwise")


# 4b. beeswarm for the two Varroa categories
def beeswarm(ax, k, tag, topn=10):
    o = np.argsort(abs_mean[:, k])[::-1][:topn]
    rng = np.random.default_rng(0)
    for r, j in enumerate(o[::-1]):
        v = sv[:, j, k]
        f = Xte_s[:, j]
        lo, hi = np.percentile(f, [5, 95])
        c = np.clip((f - lo) / (hi - lo + 1e-12), 0, 1)
        # simple density-based jitter
        bins = np.histogram(v, bins=40)[0]
        dens = bins[np.clip(np.digitize(v, np.histogram_bin_edges(v, 40)) - 1, 0, 39)]
        jit = (rng.random(len(v)) - 0.5) * 0.7 * dens / dens.max()
        ax.scatter(v, r + jit, c=c, cmap=DIV, s=4, linewidths=0, rasterized=True)
    ax.axvline(0, color=AXIS, lw=0.6)
    ax.set_yticks(range(topn))
    ax.set_yticklabels([sel_names[j] for j in o[::-1]], fontsize=7)
    ax.set_title(f"({tag}) {LBL[k]}", fontsize=8.5, loc="left")
    ax.set_xlabel("SHAP value (impact on class probability)")
    clean(ax)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
beeswarm(axes[0], 0, "a")
beeswarm(axes[1], 2, "b")
sm = plt.cm.ScalarMappable(cmap=DIV)
cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02, ticks=[0, 1])
cb.ax.set_yticklabels(["Low", "High"], fontsize=7)
cb.set_label("Feature value", fontsize=7.5, color=INK2)
cb.outline.set_visible(False)
fig.subplots_adjust(wspace=0.62, left=0.17, right=0.87)
save(fig, "fig_shap_beeswarm")

# 4c. local explanations of three hold-out images
files = feat_df["file"].values
cand = {
    "a": np.where((y_te == 0) & (p_et == 0))[0],
    "b": np.where((y_te == 3) & (p_et == 3))[0],
    "c": np.where((y_te == 0) & (p_et == 2))[0],
}
pick = {"a": cand["a"][np.argmax(proba_et[cand["a"], 0])],
        "b": cand["b"][np.argmax(proba_et[cand["b"], 3])],
        "c": cand["c"][np.argmax(proba_et[cand["c"], 2])]}
titles = {"a": "(a) Varroa, small hive beetles: correctly classified",
          "b": "(b) Healthy: correctly classified",
          "c": "(c) Varroa, small hive beetles: misclassified as few Varroa"}
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(3, 3, width_ratios=[1, 0.95, 3.2], hspace=0.62, wspace=0.0)
local_info = {}
for r, key in enumerate(["a", "b", "c"]):
    i = pick[key]
    k = int(p_et[i])
    ax_im = fig.add_subplot(gs[r, 0])
    im = Image.open(IMG_DIR / files[i_te[i]]).convert("RGB")
    ax_im.imshow(im)
    ax_im.set_xticks([]); ax_im.set_yticks([])
    for s in ax_im.spines.values():
        s.set_color(AXIS); s.set_linewidth(0.6)
    ax = fig.add_subplot(gs[r, 2])
    phi = sv[i, :, k]
    srt = np.argsort(phi)
    o = np.r_[srt[:3], srt[::-1][:5][::-1]]          # 3 strongest opposing (bottom) + 5 strongest supporting (top)
    ax.barh(range(8), phi[o], color=[HI if v > 0 else HI2 for v in phi[o]], height=0.62)
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"{sel_names[j]} = {Xte_s[i, j]:+.2f}" for j in o], fontsize=7)
    ax.axvline(0, color=AXIS, lw=0.6)
    clean(ax)
    ax.set_title(f"{titles[key]}\nP({LBL[k]}) = {proba_et[i, k]:.2f};  base value = {base_val[k]:.2f}",
                 fontsize=8, loc="left")
    if r == 2:
        ax.set_xlabel("SHAP contribution to the predicted class probability")
    local_info[key] = {"file": str(files[i_te[i]]), "true": LBL[int(y_te[i])], "pred": LBL[k],
                       "p": float(proba_et[i, k]), "base": float(base_val[k]),
                       "p_true": float(proba_et[i, int(y_te[i])]),
                       "top": [(sel_names[j], float(phi[j])) for j in o[::-1][:5]],
                       "oppose": [(sel_names[j], float(phi[j])) for j in o[:3]]}
from matplotlib.patches import Patch as _P
fig.legend([_P(color=HI), _P(color=HI2)], ["Supports the predicted class", "Opposes the predicted class"],
           loc="lower center", ncol=2, bbox_to_anchor=(0.62, 0.0))
fig.subplots_adjust(bottom=0.1, left=0.01, right=0.98)
save(fig, "fig_shap_local")
json.dump(local_info, open(OUT / "xai_local_examples.json", "w"), indent=2)
print(json.dumps(local_info, indent=2), flush=True)

# 4d. permutation importance (SVM) and family-level permutation
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
top = pi_df.sort_values("drop_mean", ascending=False).head(15).iloc[::-1]
ax = axes[0]
ax.barh(range(len(top)), top.drop_mean, xerr=top.drop_sd, color=[FAMC[f] for f in top.family],
        height=0.66, error_kw={"elinewidth": 0.6, "ecolor": INK2, "capsize": 0})
ax.set_yticks(range(len(top)))
ax.set_yticklabels(top.label, fontsize=7)
ax.set_xlabel("Decrease in balanced accuracy")
ax.set_title("(a) RBF-SVM: 15 most important features", fontsize=8.5, loc="left")
clean(ax)
ax = axes[1]
fams = ["Colour", "Shape", "Texture"]
yy = np.arange(3)[::-1]
ax.barh(yy + 0.19, [g_svm[f][0] for f in fams], xerr=[g_svm[f][1] for f in fams], height=0.36,
        color=HI, label="RBF-SVM", error_kw={"elinewidth": 0.6, "ecolor": INK2})
ax.barh(yy - 0.19, [g_et[f][0] for f in fams], xerr=[g_et[f][1] for f in fams], height=0.36,
        color=MUTED, label="Extra trees", error_kw={"elinewidth": 0.6, "ecolor": INK2})
for j, f in zip(yy, fams):
    ax.text(g_svm[f][0] + g_svm[f][1] + 0.025, j + 0.19, f"{g_svm[f][0]:.3f}", va="center", fontsize=6.8, color=INK)
    ax.text(g_et[f][0] + g_et[f][1] + 0.025, j - 0.19, f"{g_et[f][0]:.3f}", va="center", fontsize=6.8, color=INK2)
ax.set_yticks(yy)
ax.set_yticklabels([f"{f} ({int((sel_fam == f).sum())})" for f in fams])
ax.set_xlabel("Decrease in balanced accuracy")
ax.set_title("(b) Descriptor families", fontsize=8.5, loc="left")
ax.set_xlim(0, max(max(v[0] for v in g_svm.values()), max(v[0] for v in g_et.values())) * 1.35)
ax.set_ylim(-0.6, 2.6)
h_b, l_b = ax.get_legend_handles_labels()
fig.legend(h_b, l_b, loc="lower center", ncol=2, bbox_to_anchor=(0.82, -0.06))
clean(ax)
fig.legend([Patch(color=FAMC[f]) for f in FAMC], list(FAMC), loc="lower center", ncol=3,
           bbox_to_anchor=(0.33, -0.06))
fig.subplots_adjust(wspace=0.5, bottom=0.2)
save(fig, "fig_permutation")
print("done", flush=True)
