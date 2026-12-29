"""
Extended analyses of the v1 health-classification models.

No part of the v1 pipeline is changed. The script re-creates the exact v1 models
(StandardScaler on all features -> stratified 80/20 split, random_state=42 ->
SMOTE-ENN (k=5) -> RF-importance top-25% (141 features) -> six classifiers with the
v1 settings), ASSERTS that they reproduce the v1 hold-out metrics, and then derives
additional diagnostics from those same models:
  * MCC, Cohen's kappa, one-vs-rest ROC-AUC and average precision
  * stratified-bootstrap 95% CIs for balanced accuracy and macro-F1
  * pairwise exact McNemar tests
  * fit / predict times
  * figures: dataset samples, class distribution, descriptor illustration, t-SNE,
    confusion matrices of all models, per-class F1 heatmap, ROC and PR curves.

Run:  python analysis/extended_evaluation.py   (needs the images for the sample/descriptor figures)
"""
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import cv2
from scipy.stats import binomtest
from skimage.color import rgb2gray
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, matthews_corrcoef, cohen_kappa_score, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve,
                             confusion_matrix, precision_recall_fscore_support)
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from imblearn.metrics import geometric_mean_score

BASE = Path(__file__).resolve().parent.parent          # repository root
DATA = BASE / "data"
IMG_DIR = Path(os.environ.get("BEE_IMG_DIR", DATA / "bee_imgs" / "bee_imgs"))
FIG = BASE / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
OUT = BASE / "outputs" / "results"
OUT.mkdir(parents=True, exist_ok=True)
RS = 42

# ── style (same as make_figures.py) ──────────────────────────────────────────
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
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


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


# ── 1. Re-create the v1 data and models ──────────────────────────────────────
META = ["file", "health", "health_encoded", "pollen_carrying", "pollen_encoded",
        "combined_label", "combined_encoded", "sub_encoded"]
feat_df = pd.read_csv(DATA / "extracted_features.csv")
feat_cols = [c for c in feat_df.columns if c not in META]
X = np.nan_to_num(feat_df[feat_cols].values.astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
y = feat_df["health_encoded"].values
CLASSES = sorted(feat_df["health"].unique())                       # LabelEncoder order
for i, c in enumerate(CLASSES):
    assert (feat_df.loc[feat_df.health_encoded == i, "health"] == c).all()
NAME = {"Varroa, Small Hive Beetles": "Varroa, small hive beetles", "ant problems": "Ant problems",
        "few varrao, hive beetles": "Few Varroa, hive beetles", "healthy": "Healthy",
        "hive being robbed": "Hive being robbed", "missing queen": "Missing queen"}
LBL = [NAME[c] for c in CLASSES]
SHORT = ["Varroa+SHB", "Ant", "Few Varroa", "Healthy", "Robbed", "No queen"]
K = len(CLASSES)

Xs = StandardScaler().fit_transform(X)
idx = np.arange(len(y))
X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(Xs, y, idx, test_size=0.2,
                                                      random_state=RS, stratify=y)
X_res, y_res = SMOTEENN(smote=SMOTE(random_state=RS, k_neighbors=5),
                        random_state=RS).fit_resample(X_tr, y_tr)
assert np.bincount(y_res).tolist() == [2705, 2707, 2701, 2227, 2707, 2707], np.bincount(y_res)
rf_sel = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RS).fit(X_res, y_res)
imp = rf_sel.feature_importances_
mask = imp >= np.percentile(imp, 75)
assert mask.sum() == 141
Xtr_s, Xte_s = X_res[:, mask], X_te[:, mask]

CLFS = {
    "Random forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RS),
    "Extra trees": ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RS),
    "Gradient boosting": GradientBoostingClassifier(n_estimators=100, random_state=RS),
    "SVM (RBF)": SVC(kernel="rbf", random_state=RS, probability=True, cache_size=500),
    "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    "Decision tree": DecisionTreeClassifier(random_state=RS),
}
V1_ACC = {"Random forest": .9739, "Extra trees": .9749, "Gradient boosting": .9565,
          "SVM (RBF)": .9729, "KNN (k=7)": .9333, "Decision tree": .9227}

pred, proba, times = {}, {}, {}
CACHE = OUT / "predictions_cache.npz"
if CACHE.exists():                                   # predictions of the same v1 models (first run)
    z = np.load(CACHE, allow_pickle=True)
    assert np.array_equal(z["y_te"], y_te)
    times = json.loads(str(z["times"]))
    for i, name in enumerate(CLFS):
        pred[name], proba[name] = z[f"pred_{i}"], z[f"proba_{i}"]
else:
    for name, clf in CLFS.items():
        t0 = time.perf_counter(); clf.fit(Xtr_s, y_res); t1 = time.perf_counter()
        pred[name] = clf.predict(Xte_s); t2 = time.perf_counter()
        proba[name] = clf.predict_proba(Xte_s)
        times[name] = {"fit_s": t1 - t0, "predict_ms_per_image": 1000 * (t2 - t1) / len(y_te)}
    np.savez(CACHE, y_te=y_te, times=json.dumps(times),
             **{f"pred_{i}": pred[n] for i, n in enumerate(CLFS)},
             **{f"proba_{i}": proba[n] for i, n in enumerate(CLFS)})
for name in CLFS:
    acc = accuracy_score(y_te, pred[name])
    assert round(acc, 4) == V1_ACC[name], (name, acc)
    print(f"{name:<18} acc={acc:.4f}  fit={times[name]['fit_s']:.1f}s  (v1 reproduced)", flush=True)

# ── 2. Extended metrics ──────────────────────────────────────────────────────
rng = np.random.default_rng(RS)
cls_idx = [np.where(y_te == k)[0] for k in range(K)]
B = 2000
boot = [np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in cls_idx]) for _ in range(B)]

rows, perclass = [], []
for name in CLFS:
    yp, pr = pred[name], proba[name]
    ap_k = [average_precision_score((y_te == k).astype(int), pr[:, k]) for k in range(K)]
    auc_k = [roc_auc_score((y_te == k).astype(int), pr[:, k]) for k in range(K)]
    bacc_b = [balanced_accuracy_score(y_te[b], yp[b]) for b in boot]
    f1_b = [f1_score(y_te[b], yp[b], average="macro", zero_division=0) for b in boot]
    rows.append({
        "classifier": name,
        "accuracy": accuracy_score(y_te, yp),
        "balanced_accuracy": balanced_accuracy_score(y_te, yp),
        "f1_macro": f1_score(y_te, yp, average="macro", zero_division=0),
        "g_mean": geometric_mean_score(y_te, yp, average="macro"),
        "mcc": matthews_corrcoef(y_te, yp),
        "kappa": cohen_kappa_score(y_te, yp),
        "auc_macro_ovr": roc_auc_score(y_te, pr, multi_class="ovr", average="macro"),
        "ap_macro": float(np.mean(ap_k)),
        "bacc_ci": np.percentile(bacc_b, [2.5, 97.5]).tolist(),
        "f1_ci": np.percentile(f1_b, [2.5, 97.5]).tolist(),
        **times[name],
    })
    p, r, f, s = precision_recall_fscore_support(y_te, yp, zero_division=0)
    for k in range(K):
        perclass.append({"classifier": name, "class": LBL[k], "precision": p[k], "recall": r[k],
                         "f1": f[k], "support": int(s[k]), "auc": auc_k[k], "ap": ap_k[k]})
ext = pd.DataFrame(rows)
pc = pd.DataFrame(perclass)
ext.to_csv(OUT / "extended_metrics.csv", index=False)
pc.to_csv(OUT / "per_class_all_classifiers.csv", index=False)

names = list(CLFS)
correct = {n: pred[n] == y_te for n in names}
mc = []
for i, a in enumerate(names):
    for b_ in names[i + 1:]:
        b = int(np.sum(correct[a] & ~correct[b_])); c = int(np.sum(~correct[a] & correct[b_]))
        p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
        mc.append({"A": a, "B": b_, "A_only_correct": b, "B_only_correct": c, "chi2_cc": chi2, "p_exact": p})
mcn = pd.DataFrame(mc)
mcn.to_csv(OUT / "mcnemar.csv", index=False)

cms = {n: confusion_matrix(y_te, pred[n], labels=range(K)) for n in names}
info = {"cpu": "Intel Core Ultra 9 275HX (24 logical cores)", "ram_gb": 31,
        "python": platform.python_version(), "n_test": int(len(y_te)),
        "svm_cm": cms["SVM (RBF)"].tolist()}
(OUT / "run_info.json").write_text(json.dumps(info, indent=2))
with pd.option_context("display.width", 200, "display.max_columns", 30):
    print(ext.round(4).to_string()); print(mcn.round(4).to_string())
    print(pc[pc.classifier == "SVM (RBF)"].round(4).to_string())

# ── 3. Figures ───────────────────────────────────────────────────────────────
order = names                                   # display order of classifiers
SV = "SVM (RBF)"

# 3a. Dataset samples: 5 images per class, from different videos where possible
files = feat_df["file"].values
video = pd.Series(files).str.split("_").str[0].values
srng = np.random.default_rng(7)
fig, axes = plt.subplots(K, 5, figsize=(5.6, 7.0))
for k in range(K):
    ix = np.where(y == k)[0]
    vids = list(dict.fromkeys(srng.permutation(video[ix])))
    chosen = []
    while len(chosen) < 5:
        for v in vids:
            cand = [j for j in ix if video[j] == v and j not in chosen]
            if cand and len(chosen) < 5:
                chosen.append(srng.choice(cand))
    for j, ax in enumerate(axes[k]):
        im = Image.open(IMG_DIR / files[chosen[j]]).convert("RGB")
        w, h = im.size; s = max(w, h)
        canvas = Image.new("RGB", (s, s), (255, 255, 255)); canvas.paste(im, ((s - w) // 2, (s - h) // 2))
        ax.imshow(canvas.resize((160, 160), Image.LANCZOS)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(AXIS); sp.set_linewidth(0.5)
    n_k = int((y == k).sum()); nv = len(set(video[ix]))
    axes[k, 0].set_ylabel(f"{LBL[k]}\n(n = {n_k:,}; {nv} video{'s' if nv > 1 else ''})",
                          rotation=0, ha="right", va="center", fontsize=7.5, color=INK, labelpad=6)
fig.subplots_adjust(wspace=0.06, hspace=0.08)
save(fig, "fig_samples")

# 3b. Class distribution: dataset and training set before/after SMOTE-ENN
n_all = np.bincount(y, minlength=K); n_tr = np.bincount(y_tr, minlength=K); n_rs = np.bincount(y_res, minlength=K)
nvid = [len(set(video[y == k])) for k in range(K)]
ordk = np.argsort(n_all)                       # ascending -> largest at top in barh
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"wspace": 0.75})
yy = np.arange(K)
a1.barh(yy, n_all[ordk], color=HI, height=0.62)
for yi, k in zip(yy, ordk):
    a1.text(n_all[k] + 40, yi, f"{n_all[k]:,}  ({nvid[k]} vid.)", va="center", fontsize=7, color=INK)
a1.set_yticks(yy); a1.set_yticklabels([LBL[k] for k in ordk]); a1.set_xlim(0, 4600)
a1.set_xlabel("Number of images"); a1.set_title("(a) Full dataset (5,172 images)", loc="left"); clean(a1)
h = 0.38
a2.barh(yy + h / 2, n_tr[ordk], height=h, color=MUTED, label="Before resampling")
a2.barh(yy - h / 2, n_rs[ordk], height=h, color=HI, label="After SMOTE-ENN")
for yi, k in zip(yy, ordk):
    a2.text(n_tr[k] + 30, yi + h / 2, f"{n_tr[k]:,}", va="center", fontsize=6.5, color=INK2)
    a2.text(n_rs[k] + 30, yi - h / 2, f"{n_rs[k]:,}", va="center", fontsize=6.5, color=INK)
a2.set_yticks(yy); a2.set_yticklabels([LBL[k] for k in ordk]); a2.set_xlim(0, 3300)
a2.set_xlabel("Number of training samples"); a2.set_title("(b) Training set", loc="left")
a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, fontsize=7); clean(a2)
save(fig, "fig_class_distribution")

# 3c. Descriptor illustration on one Varroa image (same operations as the v1 extractor)
ex_file = "038_066.png"
im = Image.open(IMG_DIR / ex_file).convert("RGB")
im64 = im.resize((64, 64), Image.LANCZOS)
rgb = np.array(im64, dtype=np.uint8); bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
gray = rgb2gray(rgb); gray_u8 = (gray * 255).astype(np.uint8)
sx = cv2.Sobel(gray_u8.astype(np.float32), cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(gray_u8.astype(np.float32), cv2.CV_64F, 0, 1, ksize=3)
hog_vec, hog_img = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                       visualize=True, feature_vector=True)
lbp = local_binary_pattern(gray, 8, 1, method="uniform")
# check: our recomputed blue-channel histogram equals the stored "hist_rgb_R" columns (BGR order in v1)
row = feat_df.loc[feat_df.file == ex_file]
h_b, _ = np.histogram(bgr[:, :, 0], bins=32, range=(0, 256)); h_b = h_b / h_b.sum()
stored_R = row[[f"hist_rgb_R_{i}" for i in range(32)]].values.ravel()
CHANNEL_ORDER_NOTE = bool(np.allclose(h_b, stored_R, atol=1e-5))
print("hist_rgb_R columns hold the BLUE channel:", CHANNEL_ORDER_NOTE, flush=True)
assert np.allclose(hog_vec, row[[f"hog_{i}" for i in range(324)]].values.ravel(), atol=1e-4)

panels = [(np.array(im), "Original crop", None), (rgb, "Resized 64 × 64", None),
          (hsv[:, :, 0], "Hue (H)", "twilight"), (hsv[:, :, 1], "Saturation (S)", "gray"),
          (hsv[:, :, 2], "Value (V)", "gray"),
          (gray, "Grayscale", "gray"), (np.sqrt(sx ** 2 + sy ** 2), "Sobel magnitude", "gray_r"),
          (hog_img, "HOG orientations", "gray_r"), (lbp, "LBP codes", "viridis")]
fig = plt.figure(figsize=(7.1, 3.35))
gs = fig.add_gridspec(2, 5, wspace=0.22, hspace=0.32)
for i, (arr, title, cmap) in enumerate(panels):
    ax = fig.add_subplot(gs[i // 5, i % 5])
    ax.imshow(arr, cmap=cmap, interpolation="nearest" if i else "antialiased")
    ax.set_title(title, fontsize=7.5, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(AXIS); sp.set_linewidth(0.5)
ax = fig.add_subplot(gs[1, 4])
lh, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10)); lh = lh / lh.sum()
ax.bar(np.arange(10), lh, color=HI, width=0.7)
ax.set_title("LBP histogram", fontsize=7.5, fontweight="bold")
ax.set_xticks(range(0, 10, 3)); ax.tick_params(labelsize=6.5); ax.yaxis.tick_right(); clean(ax, grid="y")
save(fig, "fig_descriptors")

# 3d. t-SNE of the hold-out images in the 141-feature space (small multiples, one class highlighted)
emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
           random_state=RS).fit_transform(Xte_s)
np.save(OUT / "tsne_test.npy", emb)
fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.6), sharex=True, sharey=True)
for k, ax in enumerate(axes.ravel()):
    ax.scatter(emb[:, 0], emb[:, 1], s=3, c="#d9d9d9", lw=0)
    m = y_te == k
    ax.scatter(emb[m, 0], emb[m, 1], s=7, c=HI, lw=0.3, edgecolors="white")
    ax.set_title(f"{LBL[k]} (n = {m.sum()})", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(AXIS); sp.set_linewidth(0.5)
fig.subplots_adjust(wspace=0.05, hspace=0.18)
save(fig, "fig_tsne")

# 3e. Confusion matrices of all six classifiers (row-normalised)
fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.0))
for ax, n in zip(axes.ravel(), order):
    cm = cms[n]; cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap=BLUES, vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            if cm[i, j]:
                ax.text(j, i, f"{100*cmn[i,j]:.0f}" if cmn[i, j] >= 0.005 else "<1", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.55 else INK)
    acc = accuracy_score(y_te, pred[n]); ba = balanced_accuracy_score(y_te, pred[n])
    ax.set_title(f"{n}\nAcc {acc:.3f} · BAcc {ba:.3f}", fontsize=7.5,
                 color=HI if n == SV else INK)
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(SHORT, rotation=45, ha="right", fontsize=6)
    ax.set_yticklabels(SHORT, fontsize=6); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
for ax in axes[:, 1:].ravel():
    ax.set_yticklabels([])
for ax in axes[0]:
    ax.set_xticklabels([])
fig.text(0.5, 0.0, "Predicted class", ha="center", color=INK2, fontsize=8)
fig.text(0.0, 0.5, "True class", va="center", rotation=90, color=INK2, fontsize=8)
fig.subplots_adjust(wspace=0.08, hspace=0.32)
save(fig, "fig_confusion_all")

# 3f. Per-class F1 heatmap (classifier x class)
F = np.array([[pc[(pc.classifier == n) & (pc["class"] == LBL[k])].f1.item() for k in range(K)] for n in order])
Fm = np.column_stack([F, F.mean(1)])
fig, ax = plt.subplots(figsize=(7.1, 2.7))
VMIN = 0.75
ax.imshow(Fm, cmap=BLUES, vmin=VMIN, vmax=1.0, aspect="auto")
for i in range(Fm.shape[0]):
    for j in range(Fm.shape[1]):
        ax.text(j, i, f"{Fm[i,j]:.3f}", ha="center", va="center", fontsize=7,
                color="white" if (Fm[i, j] - VMIN) / (1 - VMIN) > 0.55 else INK, fontweight="bold" if j == K else None)
ax.axvline(K - 0.5, color="white", lw=3)
WRAP = ["Varroa, small\nhive beetles", "Ant\nproblems", "Few Varroa,\nhive beetles", "Healthy", "Hive being\nrobbed", "Missing\nqueen", "Macro\naverage"]
ax.set_xticks(range(K + 1)); ax.set_xticklabels(WRAP, fontsize=7)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=7.5); ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
save(fig, "fig_f1_heatmap")


# 3g/3h. ROC and precision-recall curves per class (SVM highlighted, other models muted)
def curve_panels(kind, name):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.9), sharex=True, sharey=True)
    for k, ax in enumerate(axes.ravel()):
        yk = (y_te == k).astype(int)
        for n in order:
            if kind == "roc":
                xs, ys, _ = roc_curve(yk, proba[n][:, k])
            else:
                ys, xs, _ = precision_recall_curve(yk, proba[n][:, k])
            if n == SV:
                sv = (xs, ys)
            else:
                ax.plot(xs, ys, color=MUTED, lw=0.8, drawstyle="steps-post" if kind == "pr" else "default")
        ax.plot(*sv, color=HI, lw=1.8, drawstyle="steps-post" if kind == "pr" else "default")
        row_ = pc[(pc.classifier == SV) & (pc["class"] == LBL[k])]
        if kind == "roc":
            ax.text(0.29, 0.53, f"SVM AUC = {row_.auc.item():.3f}", ha="right", fontsize=7, color=INK)
        else:
            prev = yk.mean()
            ax.axhline(prev, ls=":", color=AXIS, lw=0.8)
            ax.text(0.04, 0.24, f"SVM AP = {row_.ap.item():.3f}", ha="left", fontsize=7, color=INK)
        ax.set_title(f"{LBL[k]} (n = {yk.sum()})", fontsize=7.8)
        if kind == "roc":
            ax.set_xlim(-0.005, 0.3); ax.set_ylim(0.5, 1.01); ax.set_xticks([0, 0.1, 0.2, 0.3])
        else:
            ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.03); ax.set_xticks([0, 0.5, 1])
        clean(ax, grid="both")
    xl, yl = ("False-positive rate", "True-positive rate") if kind == "roc" else ("Recall", "Precision")
    for ax in axes[1]:
        ax.set_xlabel(xl)
    for ax in axes[:, 0]:
        ax.set_ylabel(yl)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=HI, lw=1.8), Line2D([], [], color=MUTED, lw=0.8)]
    labels = ["SVM (RBF)", "Other five classifiers"]
    if kind == "pr":  # the chance diagonal of ROC lies outside the zoomed ROC axes
        handles.append(Line2D([], [], color=AXIS, lw=0.8, ls=":")); labels.append("Class prevalence")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(wspace=0.14, hspace=0.3, bottom=0.14)
    save(fig, name)


curve_panels("roc", "fig_roc")
curve_panels("pr", "fig_pr")
print("done", flush=True)
