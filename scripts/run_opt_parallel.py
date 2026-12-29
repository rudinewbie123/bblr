#!/usr/bin/env python3
"""Run one optimizer variant in its own process, or merge & plot all 4."""
import sys, os, time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import recall_score, f1_score, roc_auc_score, average_precision_score
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
DATA_PATH = "/home/antigravity/upload/7711359f-7a10-4fec-8f17-9212cdee1e24/dataset_BBLR_Ibu_Hamil.xlsx"
RES_DIR = "/home/antigravity/revision_results"
FIG_DIR = "/home/antigravity/revision_figures"
OPT_DIR = os.path.join(RES_DIR, "opt_parts")
os.makedirs(OPT_DIR, exist_ok=True)

def decode(u):
    return dict(
        learning_rate=float(10 ** (-2.0 + u[0] * (np.log10(0.30) + 2.0))),
        n_estimators=int(round(30 + u[1] * 170)),
        max_depth=int(round(2 + u[2] * 8)),
        subsample=float(0.5 + u[3] * 0.5),
        colsample_bytree=float(0.5 + u[4] * 0.5),
        reg_alpha=float(10 ** (-5.0 + u[5] * 6.0)),
        min_child_weight=float(1.0 + u[6] * 9.0),
    )

def opt_one(variant, obj, dim=7, N=10, T=12, seed=42):
    rng = np.random.default_rng(seed)
    if variant == "RandomSearch":
        hist, bf, bx = [], np.inf, None
        for ev in range(N * (T + 1)):
            x = rng.uniform(0, 1, size=dim)
            f = obj(x)
            if f < bf: bf, bx = f, x.copy()
            if (ev + 1) % N == 0: hist.append(-bf)
        return bx, -bf, np.array(hist)
    a1, a2, lmin, lmax = 2.0, 1.0, 0.10, 1.00
    Xp = rng.uniform(0, 1, size=(N, dim))
    fit = np.array([obj(x) for x in Xp])
    bi = int(np.argmin(fit)); bx, bf = Xp[bi].copy(), fit[bi]
    hist = [-bf]
    for it in range(1, T + 1):
        order = np.argsort(fit); top4 = Xp[order[:4]]
        pool = np.vstack([top4, top4.mean(axis=0)])
        t = (1 - it / T) ** (a2 * it / T)
        a1_t = a1 * (1 - it / T) + 0.5 * (it / T)
        fmin, fmax = float(fit.min()), float(fit.max())
        den = (fmax - fmin) if (fmax - fmin) > 1e-12 else 1.0
        for i in range(N):
            Ceq = pool[rng.integers(0, 5)]
            r = rng.uniform(0, 1, size=dim)
            if variant == "AEO_Eq7_AdaptiveLambda":
                lam = np.full(dim, lmin + (lmax - lmin) * (fit[i] - fmin) / den)
            else:
                lam = rng.uniform(lmin, lmax, size=dim)
            F = a1_t * np.sign(r - 0.5) * (np.exp(-lam * t) - 1.0)
            if variant == "AEO_Modified_F2":
                G = 0.5 * (Ceq - lam * Xp[i]) * (F ** 2)
            else:
                gcp = 0.5 * rng.uniform(0, 1) if rng.uniform(0, 1) >= 0.5 else 0.0
                G = gcp * (Ceq - lam * Xp[i]) * F
            xn = np.clip(Ceq + (Xp[i] - Ceq) * F + (G / lam) * (1.0 - F), 0.0, 1.0)
            fn = obj(xn)
            if fn < fit[i]: Xp[i], fit[i] = xn, fn
        ci = int(np.argmin(fit))
        if fit[ci] < bf: bf, bx = fit[ci], Xp[ci].copy()
        hist.append(-bf)
    return bx, -bf, np.array(hist)

def run_variant(v):
    df = pd.read_excel(DATA_PATH, sheet_name=0).dropna().reset_index(drop=True)
    feat_cols = [c for c in df.columns if c != "Kategori"]
    X = df[feat_cols].values.astype(np.float64)
    y = df["Kategori"].astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    cat_idx = [feat_cols.index("V8"), feat_cols.index("V9")]
    rows, curves = [], []
    for seed in [42, 43, 44, 45, 46]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [(SMOTENC(cat_idx, random_state=seed).fit_resample(X_tr[tr], y_tr[tr]), X_tr[va], y_tr[va])
                 for tr, va in skf.split(X_tr, y_tr)]
        def obj(u):
            p = decode(u)
            rs, fs = [], []
            for (xr, yr), xv, yv in folds:
                c = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                  tree_method="exact", n_jobs=1, verbosity=0, random_state=seed, **p)
                c.fit(xr, yr)
                pr = c.predict(xv)
                rs.append(recall_score(yv, pr, zero_division=0))
                fs.append(f1_score(yv, pr, zero_division=0))
            return -(0.5 * np.mean(rs) + 0.5 * np.mean(fs))
        t0 = time.time()
        bu, bcv, h = opt_one(v, obj, seed=seed)
        el = time.time() - t0
        bp = decode(bu)
        curves.append(h)
        xr, yr = SMOTENC(cat_idx, random_state=seed).fit_resample(X_tr, y_tr)
        c = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          tree_method="exact", n_jobs=1, verbosity=0, random_state=seed, **bp)
        c.fit(xr, yr)
        pte = c.predict_proba(X_te)[:, 1]
        rows.append(dict(optimizer=v, seed=seed, best_cv=float(bcv),
                         test_auc=float(roc_auc_score(y_te, pte)),
                         test_auprc=float(average_precision_score(y_te, pte)),
                         time_sec=float(el), **bp))
    pd.DataFrame(rows).to_csv(os.path.join(OPT_DIR, f"{v}.csv"), index=False)
    np.save(os.path.join(OPT_DIR, f"{v}_curves.npy"), np.array(curves))
    print(f"[DONE] {v:24s} | CV={np.mean([r['best_cv'] for r in rows]):.3f}±{np.std([r['best_cv'] for r in rows]):.3f} "
          f"| AUC={np.mean([r['test_auc'] for r in rows]):.3f} | AUPRC={np.mean([r['test_auprc'] for r in rows]):.3f}", flush=True)

def merge():
    variants = ["AEO_Modified_F2", "AEO_Standard", "AEO_Eq7_AdaptiveLambda", "RandomSearch"]
    dfs = [pd.read_csv(os.path.join(OPT_DIR, f"{v}.csv")) for v in variants]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(os.path.join(RES_DIR, "optimizer_comparison.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for v in variants:
        mat = np.load(os.path.join(OPT_DIR, f"{v}_curves.npy"))
        m, s = mat.mean(0), mat.std(0)
        ax.plot(np.arange(len(m)), m, label=v, lw=2)
        ax.fill_between(np.arange(len(m)), m - s, m + s, alpha=0.14)
    ax.set_xlabel("Iteration (10 particles/iter; 130 total evaluations)")
    ax.set_ylabel("Best CV Objective (0.5×Recall + 0.5×F1, thr=0.50)")
    ax.set_title("Optimizer Convergence Comparison (XGBoost + SMOTENC, Widened Search Space)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_optimizer_convergence.png"), dpi=300); plt.close(fig)
    print(df.groupby("optimizer")[["best_cv", "test_auc", "test_auprc", "learning_rate", "reg_alpha", "max_depth", "colsample_bytree"]].agg(["mean", "std"]).round(3).to_string())

if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        run_variant(sys.argv[1])
