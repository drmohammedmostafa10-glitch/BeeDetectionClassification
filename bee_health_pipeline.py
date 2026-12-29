# %% [markdown]
"""
# ============================================================
#   BeeHealth-XAI: HONEY BEE HEALTH CLASSIFICATION PIPELINE
# ============================================================
# Phase 1 : Preprocessing & Imbalanced Dataset Handling
#           (SMOTE, ADASYN, SMOTE-NC, Borderline-SMOTE,
#            SMOTE-Tomek, SMOTE-ENN)
# Phase 2 : Feature Extraction (Color, Texture, HOG, LBP, Hu)
# Phase 3 : Feature Selection
# Phase 4 : Multi-class Classification (Health, Pollen Carrying)
#
# Run:  python bee_health_pipeline.py
# Uses data/extracted_features.csv when present; otherwise the
# descriptors are extracted from data/bee_imgs/bee_imgs/ using
# data/bee_data.csv (BeeImage dataset, see README.md).
# ============================================================
"""

# %% ── CELL 0 : IMPORTS & CONFIGURATION ──────────────────────
import os, sys, time, json, copy, random, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Image
from PIL import Image
import cv2
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray, rgb2hsv
from scipy.stats import skew, kurtosis as sp_kurtosis

# Sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score,
    recall_score, balanced_accuracy_score, roc_auc_score
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import (
    mutual_info_classif, SelectKBest, SelectFromModel,
    f_classif, VarianceThreshold
)

# Imbalanced-learn
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, SMOTENC
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.metrics import geometric_mean_score

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent
DATA_DIR       = BASE_DIR / "data"
IMG_DIR        = Path(os.environ.get("BEE_IMG_DIR", DATA_DIR / "bee_imgs" / "bee_imgs"))
CSV_PATH       = DATA_DIR / "bee_data.csv"
FEATURES_CACHE = DATA_DIR / "extracted_features.csv"
RESULTS_DIR    = BASE_DIR / "outputs" / "pipeline"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE      = (64, 64)
RANDOM_STATE  = 42

np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

print("=" * 60)
print("  BEE MULTI-CLASS CLASSIFICATION PIPELINE  ")
print("=" * 60)
print(f"Base directory : {BASE_DIR}")
print(f"Image directory: {IMG_DIR}  (exists={IMG_DIR.exists()})")
print(f"CSV            : {CSV_PATH}  (exists={CSV_PATH.exists()})")
print(f"Results dir    : {RESULTS_DIR}")


# %% ── CELL 1 : DATA LOADING & EDA ────────────────────────────
print("\n" + "=" * 60)
print("STEP 1 – DATA LOADING & EDA")
print("=" * 60)

HAVE_CSV = CSV_PATH.exists()
if HAVE_CSV:
    df = pd.read_csv(CSV_PATH)
    print(f"\nDataset shape : {df.shape}")
    print(f"Columns       : {df.columns.tolist()}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())

    # ── Class distributions ────────────────────────────────────────
    print("\n── Health class distribution ──")
    health_dist = df["health"].value_counts()
    print(health_dist)

    print("\n── Pollen carrying distribution ──")
    pollen_dist = df["pollen_carrying"].value_counts()
    print(pollen_dist)

    print("\n── Subspecies distribution ──")
    print(df["subspecies"].value_counts())

    # ── Visualise ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    health_dist.plot(kind="bar", ax=axes[0], color="steelblue", edgecolor="black")
    axes[0].set_title("Health Class Distribution", fontweight="bold")
    axes[0].set_xlabel("Health Status")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=45)

    pollen_dist.plot(kind="bar", ax=axes[1], color="coral", edgecolor="black")
    axes[1].set_title("Pollen Carrying Distribution", fontweight="bold")
    axes[1].set_xlabel("Pollen Carrying")
    axes[1].set_ylabel("Count")

    df["subspecies"].value_counts().plot(kind="bar", ax=axes[2],
        color="seagreen", edgecolor="black", alpha=0.8)
    axes[2].set_title("Subspecies Distribution", fontweight="bold")
    axes[2].set_xlabel("Subspecies")
    axes[2].set_ylabel("Count")
    axes[2].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "00_class_distributions.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print("Distribution plot → 00_class_distributions.png")

    # ── Encode targets ─────────────────────────────────────────────
    le_health = LabelEncoder()
    df["health_encoded"] = le_health.fit_transform(df["health"])

    # pollen_carrying may be bool or string
    pc = df["pollen_carrying"]
    if pc.dtype == object:
        df["pollen_encoded"] = pc.str.upper().map({"TRUE": 1, "FALSE": 0}).fillna(0).astype(int)
    else:
        df["pollen_encoded"] = pc.astype(int)

    df["combined_label"] = df["health"].astype(str) + "__pollen" + df["pollen_encoded"].astype(str)
    le_combined = LabelEncoder()
    df["combined_encoded"] = le_combined.fit_transform(df["combined_label"])

    le_sub = LabelEncoder()
    df["sub_encoded"] = le_sub.fit_transform(df["subspecies"].fillna("unknown"))

    print(f"\nHealth classes ({len(le_health.classes_)}): {list(le_health.classes_)}")
    print(f"Combined classes ({len(le_combined.classes_)}): {list(le_combined.classes_)}")


else:
    print("\nbee_data.csv not found: EDA skipped, labels are read from the feature file.")

# %% ── CELL 2 : FEATURE EXTRACTION FUNCTIONS ─────────────────
print("\n" + "=" * 60)
print("PHASE 2 – FEATURE EXTRACTION FUNCTIONS")
print("=" * 60)

def extract_color_histogram(img_bgr, bins=32):
    """RGB colour histograms, normalised."""
    feats = []
    for ch in range(3):
        h, _ = np.histogram(img_bgr[:, :, ch], bins=bins, range=(0, 256))
        h = h.astype(np.float32) / (h.sum() + 1e-8)
        feats.extend(h)
    return np.array(feats, dtype=np.float32)   # 96


def extract_hsv_histogram(img_bgr, bins=32):
    """HSV colour histograms, normalised."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    feats = []
    for ch in range(3):
        h, _ = np.histogram(hsv[:, :, ch], bins=bins, range=(0, 256))
        h = h.astype(np.float32) / (h.sum() + 1e-8)
        feats.extend(h)
    return np.array(feats, dtype=np.float32)   # 96


def extract_color_stats(img_bgr):
    """Mean, std, skewness, kurtosis for each BGR & HSV channel."""
    feats = []
    for ch in range(3):
        v = img_bgr[:, :, ch].astype(np.float32).ravel()
        feats += [v.mean(), v.std(), skew(v), float(sp_kurtosis(v))]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    for ch in range(3):
        v = hsv[:, :, ch].astype(np.float32).ravel()
        feats += [v.mean(), v.std(), skew(v), float(sp_kurtosis(v))]
    return np.array(feats, dtype=np.float32)   # 24


def extract_hog_features(gray):
    """HOG descriptor."""
    h = hog(gray, orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            visualize=False, feature_vector=True)
    return h.astype(np.float32)               # 324 for 64×64


def extract_lbp_features(gray, P=8, R=1):
    """Uniform LBP histogram."""
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    n_bins = P + 2
    h, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    h = h.astype(np.float32) / (h.sum() + 1e-8)
    return h                                  # 10


def extract_hu_moments(gray_uint8):
    """Log-transformed Hu moments."""
    m = cv2.moments(gray_uint8)
    hu = cv2.HuMoments(m).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu.astype(np.float32)              # 7


def extract_edge_features(gray_f32):
    """Sobel edge magnitude statistics."""
    sx = cv2.Sobel(gray_f32, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray_f32, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    return np.array([mag.mean(), mag.std(), mag.max(),
                     (mag > mag.mean()).mean()],
                    dtype=np.float32)         # 4


def extract_all_features(img_path):
    """Extract feature vector from one image file. Returns (vec, True) or (None, False)."""
    try:
        img_pil = Image.open(img_path).convert("RGB")
        img_pil = img_pil.resize(IMG_SIZE, Image.LANCZOS)
        img_rgb = np.array(img_pil, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        gray    = rgb2gray(img_rgb)                   # float64 [0,1]
        gray_u8 = (gray * 255).astype(np.uint8)
        gray_f  = gray_u8.astype(np.float32)

        parts = [
            extract_color_histogram(img_bgr),   # 96
            extract_hsv_histogram(img_bgr),     # 96
            extract_color_stats(img_bgr),       # 24
            extract_hog_features(gray),         # 324
            extract_lbp_features(gray),         # 10
            extract_hu_moments(gray_u8),        # 7
            extract_edge_features(gray_f),      # 4
        ]
        return np.concatenate(parts), True
    except Exception:
        return None, False


# Feature names helper
def build_feature_names(n_hog):
    # Note: the colour histograms are computed on the OpenCV BGR array, so the columns
    # hist_rgb_R/G/B hold the blue/green/red channels, respectively. The 8-bit OpenCV hue
    # spans 0-179, so hist_hsv_H_23 ... hist_hsv_H_31 are always zero. Names are kept
    # unchanged for compatibility with data/extracted_features.csv.
    names = []
    for ch in ["R", "G", "B"]:
        for i in range(32): names.append(f"hist_rgb_{ch}_{i}")
    for ch in ["H", "S", "V"]:
        for i in range(32): names.append(f"hist_hsv_{ch}_{i}")
    for ch in ["B", "G", "R"]:
        for s in ["mean", "std", "skew", "kurt"]: names.append(f"stat_bgr_{ch}_{s}")
    for ch in ["H", "S", "V"]:
        for s in ["mean", "std", "skew", "kurt"]: names.append(f"stat_hsv_{ch}_{s}")
    for i in range(n_hog): names.append(f"hog_{i}")
    for i in range(10): names.append(f"lbp_{i}")
    for i in range(7):  names.append(f"hu_{i}")
    for s in ["edge_mean", "edge_std", "edge_max", "edge_density"]:
        names.append(s)
    return names


# %% ── CELL 3 : LOAD OR EXTRACT FEATURES ─────────────────────
META_COLS = ["file", "health", "health_encoded",
             "pollen_carrying", "pollen_encoded",
             "combined_label", "combined_encoded", "sub_encoded"]

if FEATURES_CACHE.exists():
    print("\nLoading cached features …")
    feat_df = pd.read_csv(FEATURES_CACHE)
    print(f"Loaded {len(feat_df)} rows from cache.")
else:
    if not HAVE_CSV:
        sys.exit("Neither data/extracted_features.csv nor data/bee_data.csv was found (see README.md).")
    print("\nExtracting features from images …")
    rows, valid_idx, failed = [], [], 0
    t0 = time.time()

    for pos, (idx, row) in enumerate(df.iterrows()):
        vec, ok = extract_all_features(IMG_DIR / row["file"])
        if ok:
            rows.append(vec)
            valid_idx.append(idx)
        else:
            failed += 1
        if (pos + 1) % 200 == 0:
            elapsed = time.time() - t0
            print(f"  {pos+1}/{len(df)} | {elapsed:.0f}s | failed={failed}")

    X_raw    = np.array(rows, dtype=np.float32)
    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    n_hog    = X_raw.shape[1] - 96 - 96 - 24 - 10 - 7 - 4
    col_names = build_feature_names(n_hog)

    feat_df = pd.DataFrame(X_raw, columns=col_names)
    for c in META_COLS:
        feat_df[c] = df_valid[c].values

    feat_df.to_csv(FEATURES_CACHE, index=False)
    print(f"\nExtraction complete  | shape={X_raw.shape} | failed={failed}")
    print(f"Features saved → {FEATURES_CACHE}")

if not HAVE_CSV:                      # label encoders from the feature file (same sorted classes)
    df = feat_df
    le_health   = LabelEncoder().fit(feat_df["health"])
    le_combined = LabelEncoder().fit(feat_df["combined_label"])

# ── Prepare arrays ─────────────────────────────────────────────
feat_cols   = [c for c in feat_df.columns if c not in META_COLS]
X_raw_arr   = feat_df[feat_cols].values.astype(np.float32)
y_health    = feat_df["health_encoded"].values
y_pollen    = feat_df["pollen_encoded"].values
y_combined  = feat_df["combined_encoded"].values
sub_encoded = feat_df["sub_encoded"].values

# Sanitise
X_raw_arr = np.nan_to_num(X_raw_arr, nan=0.0, posinf=1e6, neginf=-1e6)

print(f"\nFeature matrix : {X_raw_arr.shape}")
print(f"Health target  : {len(np.unique(y_health))} classes")
print(f"Pollen target  : {len(np.unique(y_pollen))} classes")
print(f"Combined target: {len(np.unique(y_combined))} classes")


# %% ── CELL 4 : PREPROCESSING ────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 1 (a) – PREPROCESSING")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw_arr)

# For SMOTE-NC: append subspecies (categorical) as the last column
X_scaled_nc = np.column_stack([X_scaled, sub_encoded])
CAT_IDX      = [X_scaled_nc.shape[1] - 1]   # index of categorical column

# Train / test split (stratified on health)
X_tr, X_te, y_tr_h, y_te_h = train_test_split(
    X_scaled, y_health, test_size=0.2,
    random_state=RANDOM_STATE, stratify=y_health)

X_tr_nc, X_te_nc, y_tr_nc, y_te_nc = train_test_split(
    X_scaled_nc, y_health, test_size=0.2,
    random_state=RANDOM_STATE, stratify=y_health)

print(f"Train : {X_tr.shape[0]}  | Test: {X_te.shape[0]}")
print("\nClass distribution in TRAINING set:")
u, c = np.unique(y_tr_h, return_counts=True)
for cls, cnt in zip(u, c):
    lbl = le_health.inverse_transform([cls])[0]
    print(f"  [{cls}] {lbl:<35}: {cnt:4d}  ({cnt/len(y_tr_h)*100:.1f}%)")

# Imbalance ratio
majority = c.max(); minority = c.min()
print(f"\nImbalance ratio (majority/minority): {majority/minority:.1f}:1")


# %% ── CELL 5 : IMBALANCED DATASET HANDLING ─────────────────
print("\n" + "=" * 60)
print("PHASE 1 (b) – IMBALANCED DATASET HANDLING")
print("=" * 60)

# ── helper: evaluate RF on resampled data ─────────────────────
def quick_eval(X_train_r, y_train_r, X_test_r, y_test_r):
    """Train a baseline RF and return metrics dict."""
    clf = RandomForestClassifier(n_estimators=150, n_jobs=-1,
                                  random_state=RANDOM_STATE)
    clf.fit(X_train_r, y_train_r)
    yp = clf.predict(X_test_r)
    return {
        "accuracy"         : accuracy_score(y_test_r, yp),
        "balanced_accuracy": balanced_accuracy_score(y_test_r, yp),
        "f1_macro"         : f1_score(y_test_r, yp, average="macro",     zero_division=0),
        "f1_weighted"      : f1_score(y_test_r, yp, average="weighted",  zero_division=0),
        "precision_macro"  : precision_score(y_test_r, yp, average="macro", zero_division=0),
        "recall_macro"     : recall_score(y_test_r, yp,    average="macro", zero_division=0),
        "g_mean"           : geometric_mean_score(y_test_r, yp, average="macro"),
    }


# ── safe minimum k_neighbors ──────────────────────────────────
def safe_k(y, k=5):
    min_cls = min(np.bincount(y)[np.bincount(y) > 0])
    return max(1, min(k, min_cls - 1))


# ── resampling catalogue ──────────────────────────────────────
def build_resamplers(y_tr):
    k = safe_k(y_tr)
    return {
        "SMOTE"           : (SMOTE(random_state=RANDOM_STATE, k_neighbors=k),            X_tr,    y_tr_h),
        "ADASYN"          : (ADASYN(random_state=RANDOM_STATE, n_neighbors=k),           X_tr,    y_tr_h),
        "Borderline-SMOTE": (BorderlineSMOTE(random_state=RANDOM_STATE, k_neighbors=k),  X_tr,    y_tr_h),
        "SMOTE-Tomek"     : (SMOTETomek(smote=SMOTE(random_state=RANDOM_STATE, k_neighbors=k),
                                         random_state=RANDOM_STATE),                     X_tr,    y_tr_h),
        "SMOTE-ENN"       : (SMOTEENN(smote=SMOTE(random_state=RANDOM_STATE, k_neighbors=k),
                                       random_state=RANDOM_STATE),                       X_tr,    y_tr_h),
        "SMOTE-NC"        : (SMOTENC(categorical_features=CAT_IDX,
                                      k_neighbors=k,
                                      random_state=RANDOM_STATE),                        X_tr_nc, y_tr_nc),
    }


resamplers = build_resamplers(y_tr_h)

# ── baseline ─────────────────────────────────────────────────
baseline_metrics = quick_eval(X_tr, y_tr_h, X_te, y_te_h)
results = {"Baseline (No Resampling)": {
    "metrics": baseline_metrics, "X_res": X_tr, "y_res": y_tr_h}}

HDR = f"{'Method':<24} {'Acc':>8} {'BalAcc':>8} {'F1-Mac':>8} {'F1-Wt':>8} {'GMean':>8}"
print(f"\n{HDR}")
print("─" * len(HDR))

bm = baseline_metrics
print(f"{'Baseline (No Resampling)':<24} {bm['accuracy']:>8.4f} "
      f"{bm['balanced_accuracy']:>8.4f} {bm['f1_macro']:>8.4f} "
      f"{bm['f1_weighted']:>8.4f} {bm['g_mean']:>8.4f}")

for name, (sampler, X_in, y_in) in resamplers.items():
    try:
        X_res, y_res = sampler.fit_resample(X_in, y_in)
        # For SMOTE-NC remove the categorical column before evaluation
        X_eval = X_res[:, :-1] if name == "SMOTE-NC" else X_res
        m = quick_eval(X_eval, y_res, X_te, y_te_h)
        results[name] = {"metrics": m, "X_res": X_eval, "y_res": y_res}
        print(f"{name:<24} {m['accuracy']:>8.4f} "
              f"{m['balanced_accuracy']:>8.4f} {m['f1_macro']:>8.4f} "
              f"{m['f1_weighted']:>8.4f} {m['g_mean']:>8.4f}")
    except Exception as e:
        print(f"{name:<24} FAILED → {e}")

print("─" * len(HDR))

# ── Composite score & best method ─────────────────────────────
compare_rows = [{"Method": k, **v["metrics"]} for k, v in results.items()]
df_cmp = pd.DataFrame(compare_rows)
df_cmp["composite"] = (
    df_cmp["balanced_accuracy"] * 0.35 +
    df_cmp["f1_macro"]          * 0.35 +
    df_cmp["g_mean"]            * 0.30
)
df_cmp.to_csv(RESULTS_DIR / "01_resampling_comparison.csv", index=False)

best_row      = df_cmp.loc[df_cmp["composite"].idxmax()]
BEST_METHOD   = best_row["Method"]
BEST_ACC      = best_row["accuracy"]
X_best_train  = results[BEST_METHOD]["X_res"]
y_best_train  = results[BEST_METHOD]["y_res"]

print(f"\n★  Best resampling method : {BEST_METHOD}")
print(f"   Composite score        : {best_row['composite']:.4f}")
print(f"   Accuracy               : {BEST_ACC:.4f}")
print(f"   Balanced Accuracy      : {best_row['balanced_accuracy']:.4f}")
print(f"   F1 Macro               : {best_row['f1_macro']:.4f}")
print(f"   G-Mean                 : {best_row['g_mean']:.4f}")

# ── Visualise comparison ──────────────────────────────────────
metrics_plt = ["accuracy","balanced_accuracy","f1_macro","f1_weighted",
               "precision_macro","g_mean"]
metric_lbls = ["Accuracy","Bal. Accuracy","F1 Macro","F1 Weighted",
               "Precision Macro","G-Mean"]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
palette = plt.cm.tab10(np.linspace(0, 1, len(df_cmp)))

for ax, met, lbl in zip(axes.flatten(), metrics_plt, metric_lbls):
    bars = ax.bar(df_cmp["Method"], df_cmp[met], color=palette, edgecolor="k", lw=0.5)
    ax.set_title(lbl, fontweight="bold")
    ax.set_ylabel(lbl)
    ax.tick_params(axis="x", rotation=40)
    ax.set_ylim(0, 1.12)
    for bar, val in zip(bars, df_cmp[met]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

plt.suptitle("Resampling Methods Comparison (RF Baseline Classifier)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "01_resampling_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nResampling comparison chart → 01_resampling_comparison.png")


# %% ── CELL 6 : FEATURE SELECTION ────────────────────────────
print("\n" + "=" * 60)
print("PHASE 3 – FEATURE SELECTION")
print("=" * 60)

Xfs = X_best_train        # resampled training features
yfs = y_best_train        # resampled training labels
n_total = Xfs.shape[1]
K_SELECT = min(100, n_total)

print(f"Input features : {n_total}")
print(f"K to select    : {K_SELECT}")

# 1) Variance Threshold
var_sel = VarianceThreshold(threshold=0.01)
var_sel.fit(Xfs)
var_mask   = var_sel.get_support()
X_var_tr   = Xfs[:, var_mask]
X_var_te   = X_te[:, var_mask]
print(f"\n1. Variance Threshold  → {var_mask.sum()} features retained")

# 2) Mutual Information
mi_scores    = mutual_info_classif(Xfs, yfs, random_state=RANDOM_STATE)
mi_idx       = np.argsort(mi_scores)[::-1][:K_SELECT]
X_mi_tr      = Xfs[:, mi_idx]
X_mi_te      = X_te[:, mi_idx]
print(f"2. Mutual Information  → top {K_SELECT} features")

# 3) ANOVA F-test
f_sel = SelectKBest(f_classif, k=K_SELECT)
X_fk_tr = f_sel.fit_transform(Xfs, yfs)
X_fk_te = f_sel.transform(X_te)
print(f"3. ANOVA F-test        → top {K_SELECT} features")

# 4) RF Feature Importance (top 25 %)
rf_imp_clf   = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                       random_state=RANDOM_STATE)
rf_imp_clf.fit(Xfs, yfs)
importances  = rf_imp_clf.feature_importances_
thr_25       = np.percentile(importances, 75)
rf_mask      = importances >= thr_25
X_rf_tr      = Xfs[:, rf_mask]
X_rf_te      = X_te[:, rf_mask]
print(f"4. RF Importance (25%) → {rf_mask.sum()} features retained")

# 5) ExtraTrees SelectFromModel (mean threshold)
et_sel = SelectFromModel(
    ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
    threshold="mean")
X_et_tr = et_sel.fit_transform(Xfs, yfs)
X_et_te = et_sel.transform(X_te)
print(f"5. ExtraTrees SFM      → {X_et_tr.shape[1]} features retained")

# ── Compare FS methods ────────────────────────────────────────
FS_METHODS = {
    "All Features"             : (Xfs,      X_te),
    "Variance Threshold"       : (X_var_tr, X_var_te),
    "Mutual Information"       : (X_mi_tr,  X_mi_te),
    "ANOVA F-test"             : (X_fk_tr,  X_fk_te),
    "RF Importance (top 25%)"  : (X_rf_tr,  X_rf_te),
    "ExtraTrees SelectFromModel": (X_et_tr,  X_et_te),
}

fs_results = {}
HDR2 = f"{'Method':<30} {'N':>6} {'Acc':>8} {'F1-Mac':>8} {'GMean':>8}"
print(f"\n{HDR2}")
print("─" * len(HDR2))

for mname, (Xtr_m, Xte_m) in FS_METHODS.items():
    clf_tmp = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                      random_state=RANDOM_STATE)
    clf_tmp.fit(Xtr_m, yfs)
    yp_tmp = clf_tmp.predict(Xte_m)
    m_acc  = accuracy_score(y_te_h, yp_tmp)
    m_f1   = f1_score(y_te_h, yp_tmp, average="macro", zero_division=0)
    m_gm   = geometric_mean_score(y_te_h, yp_tmp, average="macro")
    fs_results[mname] = {
        "n": Xtr_m.shape[1], "accuracy": m_acc,
        "f1_macro": m_f1, "g_mean": m_gm,
        "X_train": Xtr_m, "X_test": Xte_m,
    }
    print(f"{mname:<30} {Xtr_m.shape[1]:>6} {m_acc:>8.4f} {m_f1:>8.4f} {m_gm:>8.4f}")

# ── Pick best FS method ───────────────────────────────────────
best_fs = max(fs_results,
    key=lambda k: (fs_results[k]["accuracy"] * 0.4
                   + fs_results[k]["f1_macro"] * 0.4
                   + fs_results[k]["g_mean"] * 0.2))
print(f"\n★  Best FS method : {best_fs}")
print(f"   Features       : {fs_results[best_fs]['n']}")
print(f"   Accuracy       : {fs_results[best_fs]['accuracy']:.4f}")

X_sel_tr = fs_results[best_fs]["X_train"]
X_sel_te = fs_results[best_fs]["X_test"]

# ── Feature importance bar chart ──────────────────────────────
feat_arr   = np.array([c for c in feat_df.columns if c not in META_COLS])
top30_idx  = np.argsort(importances)[::-1][:30]
plt.figure(figsize=(14, 5))
plt.bar(range(30), importances[top30_idx], color="steelblue", edgecolor="black")
plt.xticks(range(30), feat_arr[top30_idx] if len(feat_arr) > top30_idx.max()
           else [f"f{i}" for i in top30_idx],
           rotation=90, fontsize=7)
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.title("Top 30 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "03_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Feature importance chart → 03_feature_importance.png")


# %% ── CELL 7 : MULTI-CLASS CLASSIFICATION ────────────────────
print("\n" + "=" * 60)
print("PHASE 4 – MULTI-CLASS CLASSIFICATION")
print("=" * 60)

# ── Classifier registry ───────────────────────────────────────
CLFS = {
    "Random Forest"      : RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                   random_state=RANDOM_STATE),
    "Extra Trees"        : ExtraTreesClassifier(n_estimators=200, n_jobs=-1,
                                                random_state=RANDOM_STATE),
    "Gradient Boosting"  : GradientBoostingClassifier(n_estimators=100,
                                                       random_state=RANDOM_STATE),
    "SVM (RBF)"          : SVC(kernel="rbf", random_state=RANDOM_STATE,
                                probability=True, cache_size=500),
    "K-NN (k=7)"         : KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    "Decision Tree"      : DecisionTreeClassifier(random_state=RANDOM_STATE),
}

# ── Full evaluation helper ────────────────────────────────────
def full_eval(clf, Xtr, ytr, Xte, yte):
    clf.fit(Xtr, ytr)
    yp = clf.predict(Xte)
    m  = {
        "accuracy"         : accuracy_score(yte, yp),
        "balanced_accuracy": balanced_accuracy_score(yte, yp),
        "f1_macro"         : f1_score(yte, yp, average="macro",     zero_division=0),
        "f1_micro"         : f1_score(yte, yp, average="micro",     zero_division=0),
        "f1_weighted"      : f1_score(yte, yp, average="weighted",  zero_division=0),
        "precision_macro"  : precision_score(yte, yp, average="macro", zero_division=0),
        "recall_macro"     : recall_score(yte, yp,    average="macro", zero_division=0),
        "g_mean"           : geometric_mean_score(yte, yp, average="macro"),
    }
    return m, yp, clf


# ── Task A : HEALTH classification ───────────────────────────
print("\n── Task A: HEALTH Classification ────────────────────────")
HDR3 = (f"{'Classifier':<22} {'Acc':>7} {'BalAcc':>8} {'F1-M':>7} "
        f"{'F1-W':>7} {'Prec':>7} {'Rec':>7} {'GMean':>8}")
print(HDR3)
print("─" * len(HDR3))

health_results = {}
for cname, clf in CLFS.items():
    try:
        m, yp, trained = full_eval(copy.deepcopy(clf),
                                    X_sel_tr, y_best_train,
                                    X_sel_te, y_te_h)
        health_results[cname] = {"metrics": m, "y_pred": yp, "clf": trained}
        print(f"{cname:<22} {m['accuracy']:>7.4f} {m['balanced_accuracy']:>8.4f} "
              f"{m['f1_macro']:>7.4f} {m['f1_weighted']:>7.4f} "
              f"{m['precision_macro']:>7.4f} {m['recall_macro']:>7.4f} {m['g_mean']:>8.4f}")
    except Exception as e:
        print(f"{cname:<22} FAILED → {e}")

# ── Task B : POLLEN CARRYING classification ───────────────────
print("\n── Task B: POLLEN CARRYING Classification ───────────────")

# Resample pollen training data
Xtr_p, Xte_p, ytr_p, yte_p = train_test_split(
    X_scaled, y_pollen, test_size=0.2,
    random_state=RANDOM_STATE, stratify=y_pollen)

try:
    k_p = safe_k(ytr_p)
    Xtr_p_res, ytr_p_res = SMOTE(random_state=RANDOM_STATE,
                                   k_neighbors=k_p).fit_resample(Xtr_p, ytr_p)
except Exception:
    Xtr_p_res, ytr_p_res = Xtr_p, ytr_p

# Apply same feature mask (rf_mask)
Xtr_p_sel = Xtr_p_res[:, rf_mask]
Xte_p_sel = Xte_p[:, rf_mask]

HDR4 = f"{'Classifier':<22} {'Acc':>7} {'BalAcc':>8} {'F1-M':>7} {'F1-W':>7} {'GMean':>8}"
print(HDR4)
print("─" * len(HDR4))

pollen_results = {}
for cname, clf in CLFS.items():
    try:
        m, yp, _ = full_eval(copy.deepcopy(clf),
                              Xtr_p_sel, ytr_p_res, Xte_p_sel, yte_p)
        pollen_results[cname] = {"metrics": m, "y_pred": yp}
        print(f"{cname:<22} {m['accuracy']:>7.4f} {m['balanced_accuracy']:>8.4f} "
              f"{m['f1_macro']:>7.4f} {m['f1_weighted']:>7.4f} {m['g_mean']:>8.4f}")
    except Exception as e:
        print(f"{cname:<22} FAILED → {e}")

# ── Task C : COMBINED Health+Pollen classification ────────────
print("\n── Task C: COMBINED (Health × Pollen) Classification ────")

# For combined task, drop classes with fewer than 2 members so stratified split works
_comb_counts = pd.Series(y_combined).value_counts()
_comb_valid  = _comb_counts[_comb_counts >= 2].index
_comb_mask   = pd.Series(y_combined).isin(_comb_valid).values
_X_comb      = X_scaled[_comb_mask]
_y_comb      = y_combined[_comb_mask]
try:
    Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(
        _X_comb, _y_comb, test_size=0.2,
        random_state=RANDOM_STATE, stratify=_y_comb)
except ValueError:
    Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(
        _X_comb, _y_comb, test_size=0.2,
        random_state=RANDOM_STATE)

try:
    k_c = safe_k(ytr_c)
    Xtr_c_res, ytr_c_res = SMOTE(random_state=RANDOM_STATE,
                                   k_neighbors=k_c).fit_resample(Xtr_c, ytr_c)
except Exception:
    Xtr_c_res, ytr_c_res = Xtr_c, ytr_c

Xtr_c_sel = Xtr_c_res[:, rf_mask]
Xte_c_sel = Xte_c[:, rf_mask]

best_clf_c = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                     random_state=RANDOM_STATE)
m_c, yp_c, _ = full_eval(best_clf_c, Xtr_c_sel, ytr_c_res, Xte_c_sel, yte_c)
print("\nCombined (Health+Pollen) – Random Forest:")
for k_m, v_m in m_c.items():
    print(f"  {k_m:<22}: {v_m:.4f}")


# %% ── CELL 8 : BEST CLASSIFIER ANALYSIS ─────────────────────
print("\n" + "=" * 60)
print("DETAILED ANALYSIS – BEST HEALTH CLASSIFIER")
print("=" * 60)

best_h_name = max(health_results,
    key=lambda k: health_results[k]["metrics"]["balanced_accuracy"])
best_h_m    = health_results[best_h_name]["metrics"]
best_h_yp   = health_results[best_h_name]["y_pred"]
cls_names   = le_health.classes_

print(f"\nBest classifier : {best_h_name}")
for k_m, v_m in best_h_m.items():
    print(f"  {k_m:<22}: {v_m:.4f}")

print("\nClassification Report:")
print(classification_report(y_te_h, best_h_yp,
      target_names=cls_names, zero_division=0))

# ── Confusion matrix ──────────────────────────────────────────
cm = confusion_matrix(y_te_h, best_h_yp)
fig, ax = plt.subplots(figsize=(max(8, len(cls_names)), max(6, len(cls_names) - 1)))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=cls_names, yticklabels=cls_names, ax=ax)
ax.set_title(f"Confusion Matrix – {best_h_name}\n(Health Multi-class)",
             fontweight="bold")
ax.set_ylabel("True Label")
ax.set_xlabel("Predicted Label")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "04_confusion_matrix_health.png", dpi=150,
            bbox_inches="tight")
plt.close()
print("\nConfusion matrix → 04_confusion_matrix_health.png")

# ── Classifier comparison bar chart ──────────────────────────
if health_results:
    h_df = pd.DataFrame([{"Classifier": k, **v["metrics"]}
                          for k, v in health_results.items()])
    h_df = h_df.sort_values("balanced_accuracy", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    cols = plt.cm.plasma(np.linspace(0.1, 0.9, len(h_df)))
    bars = axes[0].barh(h_df["Classifier"], h_df["balanced_accuracy"],
                        color=cols, edgecolor="k")
    axes[0].set_xlabel("Balanced Accuracy")
    axes[0].set_title("Health Classification\nBalanced Accuracy", fontweight="bold")
    for bar, val in zip(bars, h_df["balanced_accuracy"]):
        axes[0].text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=9)

    met_names = ["accuracy","balanced_accuracy","f1_macro","f1_weighted",
                 "precision_macro","recall_macro","g_mean"]
    met_short = ["Acc","BalAcc","F1-M","F1-W","Prec","Rec","GMean"]
    vals = [best_h_m[m] for m in met_names]
    bars2 = axes[1].bar(met_short, vals, color="steelblue", edgecolor="k", alpha=0.85)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Score")
    axes[1].set_title(f"Best Classifier: {best_h_name}\nAll Metrics", fontweight="bold")
    for bar, val in zip(bars2, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "05_classification_comparison.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    print("Classification comparison → 05_classification_comparison.png")


# %% ── CELL 9 : FINAL SUMMARY REPORT ────────────────────────
print("\n" + "=" * 70)
print("  FINAL PIPELINE SUMMARY REPORT")
print("=" * 70)

print(f"""
Dataset
  Total images       : {len(df)}
  Image size         : {IMG_SIZE}
  Raw features       : {X_raw_arr.shape[1]}

Health Classes ({len(le_health.classes_)})
  {', '.join(le_health.classes_)}

Combined Classes : {len(le_combined.classes_)}
""")

print("─" * 70)
print("PHASE 1 – Imbalanced Dataset Handling")
print("─" * 70)
print(f"  Methods tested  : SMOTE, ADASYN, SMOTE-NC, Borderline-SMOTE,")
print(f"                    SMOTE-Tomek, SMOTE-ENN")
print(f"  Best method     : {BEST_METHOD}")

print("\n─" * 35)
print("PHASE 2 – Feature Extraction")
print("─" * 70)
print(f"  Colour histograms (RGB) : 96")
print(f"  Colour histograms (HSV) : 96")
print(f"  Colour statistics       : 24")
print(f"  HOG descriptor          : 324")
print(f"  LBP histogram           : 10")
print(f"  Hu moments              : 7")
print(f"  Edge features           : 4")
print(f"  Total                   : {X_raw_arr.shape[1]}")

print("\n─" * 35)
print("PHASE 3 – Feature Selection")
print("─" * 70)
print(f"  Methods  : Variance Threshold, Mutual Information, ANOVA F-test,")
print(f"             RF Importance, ExtraTrees SelectFromModel")
print(f"  Best     : {best_fs}")
print(f"  Selected : {fs_results[best_fs]['n']} features")

print("\n─" * 35)
print("PHASE 4 – Multi-class Classification")
print("─" * 70)
print(f"\n  [A] HEALTH ({len(cls_names)}-class) – Best: {best_h_name}")
for k_m, v_m in best_h_m.items():
    print(f"      {k_m:<22}: {v_m:.4f}")

if pollen_results:
    best_p_name = max(pollen_results,
        key=lambda k: pollen_results[k]["metrics"]["accuracy"])
    best_p_m = pollen_results[best_p_name]["metrics"]
    print(f"\n  [B] POLLEN CARRYING – Best: {best_p_name}")
    for k_m, v_m in best_p_m.items():
        print(f"      {k_m:<22}: {v_m:.4f}")

print(f"\n  [C] COMBINED (Health × Pollen)")
for k_m, v_m in m_c.items():
    print(f"      {k_m:<22}: {v_m:.4f}")

# ── Save JSON summary ─────────────────────────────────────────
summary = {
    "dataset_size"            : int(len(df)),
    "n_raw_features"          : int(X_raw_arr.shape[1]),
    "n_selected_features"     : int(fs_results[best_fs]["n"]),
    "health_classes"          : list(le_health.classes_),
    "n_combined_classes"      : int(len(le_combined.classes_)),
    "best_resampling_method"  : BEST_METHOD,
    "best_feature_selection"  : best_fs,
    "best_health_classifier"  : best_h_name,
    "health_metrics"          : {k: float(v) for k, v in best_h_m.items()},
    "combined_metrics"        : {k: float(v) for k, v in m_c.items()},
}
with open(RESULTS_DIR / "summary.json", "w") as fp:
    json.dump(summary, fp, indent=2)

print("\n" + "=" * 70)
print(f"All outputs saved to: {RESULTS_DIR}")
print("Files:")
for f in sorted(RESULTS_DIR.iterdir()):
    print(f"  {f.name}")
print("=" * 70)
print("PIPELINE COMPLETE!")
