"""Checks behind the XAI statements in the paper: edge strength of the misclassified Varroa images and
family permutation restricted to the two Varroa categories. Run:  python analysis/xai_varroa_check.py"""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = (HERE / "shap_analysis.py").read_text(encoding="utf-8")
# run only the data/selection/model part of the analysis script (before the SHAP section)
cut = src.index('CACHE = OUT / "shap_cache.npz"')
g = {"__file__": str(HERE / "shap_analysis.py"), "__name__": "chk"}
exec(compile(src[:cut], "shap_part1", "exec"), g)
X, y, et, svm = g["Xte_s"], g["y_te"], g["et"], g["svm"]
cols, fam = list(g["sel_cols"]), np.array(g["sel_fam"])
from scipy.stats import mannwhitneyu
em, ex, es = [cols.index(c) for c in ("edge_mean", "edge_max", "edge_std")]
print("classes", g["LBL"])
for name, m in (("ET", et), ("SVM", svm)):
    p = m.predict(X)
    print("\n==", name, "errors", int((p != y).sum()))
    for a, b in ((0, 2), (2, 0)):
        e = (y == a) & (p == b); c = (y == a) & (p == a)
        print(f" true {a} -> pred {b}: n={e.sum()} edge_mean err median {np.median(X[e,em]):+.2f} vs correct {np.median(X[c,em]):+.2f}"
              f"  MWU p={mannwhitneyu(X[e,em], X[c,em]).pvalue:.3f};  edge_max {np.median(X[e,ex]):+.2f} vs {np.median(X[c,ex]):+.2f}")
    allc = p == y
    print(f" all errors edge_mean median {np.median(X[~allc,em]):+.2f} vs correct {np.median(X[allc,em]):+.2f}")
    # what separates the two Varroa levels: permute family among Varroa test images only
    v = np.where(np.isin(y, (0, 2)))[0]
    base = (p[v] == y[v]).mean()
    nc = np.where(fam != "Colour")[0]; co = np.where(fam == "Colour")[0]
    r = np.random.default_rng(42)
    for lab, cc in (("colour", co), ("edge+texture", nc)):
        acc, swap = [], []
        for _ in range(30):
            Z = X[v].copy(); Z[:, cc] = Z[r.permutation(len(v))][:, cc]
            q = m.predict(Z); acc.append((q == y[v]).mean())
            swap.append((((y[v] == 0) & (q == 2)) | ((y[v] == 2) & (q == 0))).mean())
        print(f" Varroa images: base acc {base:.3f}; permute {lab:13s} acc {np.mean(acc):.3f}, mutual confusion {np.mean(swap):.3f}")
