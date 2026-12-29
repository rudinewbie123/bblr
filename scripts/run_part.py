#!/usr/bin/env python3
"""Fast, isolated, process-safe runner for all BBLR revision experiments."""
import sys, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, precision_recall_curve, roc_curve
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import shap

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 220, "font.size": 9})

DATA_PATH = "/home/antigravity/upload/7711359f-7a10-4fec-8f17-9212cdee1e24/dataset_BBLR_Ibu_Hamil.xlsx"
RES_DIR = "/home/antigravity/revision_results"
FIG_DIR = "/home/antigravity/revision_figures"
POOLED_DIR = os.path.join(RES_DIR, "pooled")
os.makedirs(POOLED_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

FEAT_LABELS = {
    "V1": "Body weight (kg)", "V2": "Height (cm)",
    "V3": "Systolic BP (mmHg)", "V4": "Diastolic BP (mmHg)",
    "V5": "MUAC (cm)", "V6": "Fundal height (cm)",
    "V7": "Fetal heart rate (bpm)", "V8": "TT immunization (0/1)",
    "V9": "Iron suppl. (0/1/2)", "V10": "Maternal age (yr)",
    "V11": "Gravidity (n)",
}

def load_data():
    df = pd.read_excel(DATA_PATH, sheet_name=0).dropna().reset_index(drop=True)
    feat_cols = [c for c in df.columns if c != "Kategori"]
    return df, df[feat_cols].values.astype(np.float64), df["Kategori"].astype(int).values, feat_cols

def tune_threshold(oof_proba, y_oof, target_recall=0.80):
    prec, rec, thr = precision_recall_curve(y_oof, oof_proba)
    prec, rec = prec[:-1], rec[:-1]
    valid = rec >= target_recall
    if not valid.any():
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        return float(thr[int(np.argmax(f1s))])
    return float(thr[int(np.argmax(np.where(valid, prec, -1)))])

def bootstrap_ci(y_true, proba, preds, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rec, pre, sp, f1, auc, ap, br, fp1k, fn1k = [], [], [], [], [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        pb, pr = proba[idx], preds[idx]
        tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
        r = tp / (tp + fn)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec.append(r); pre.append(p)
        sp.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        f1.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
        auc.append(roc_auc_score(yt, pb))
        ap.append(average_precision_score(yt, pb))
        br.append(brier_score_loss(yt, pb))
        fp1k.append(1000.0 * fp / n); fn1k.append(1000.0 * fn / n)
    def ci(a): return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
    return dict(rec=ci(rec), pre=ci(pre), sp=ci(sp), f1=ci(f1), auc=ci(auc),
                ap=ci(ap), br=ci(br), fp1k=ci(fp1k), fn1k=ci(fn1k))

def make_sampler(strategy, cat_indices, seed):
    if strategy in ("None", "ClassWeight"):
        return None
    if strategy in ("SMOTE-Tomek", "Scaled+SMOTE-Tomek"):
        return SMOTETomek(random_state=seed,
                          smote=SMOTE(random_state=seed, k_neighbors=5),
                          tomek=TomekLinks(sampling_strategy="majority"))
    if strategy in ("SMOTENC", "Scaled+SMOTENC"):
        if not cat_indices:
            return SMOTE(random_state=seed, k_neighbors=5)
        return SMOTENC(categorical_features=cat_indices, random_state=seed, k_neighbors=5)
    raise ValueError(strategy)

def make_model(name, strat, spw, seed):
    cw = (strat == "ClassWeight")
    if name == "LogReg":
        return LogisticRegression(C=1.0, max_iter=1000, class_weight=("balanced" if cw else None), random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=3,
                                      class_weight=("balanced" if cw else None), n_jobs=1, random_state=seed)
    if name == "SVM":
        return SVC(C=1.0, kernel="rbf", gamma="scale", probability=True,
                   class_weight=("balanced" if cw else None), random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                             learning_rate=0.05, n_estimators=100, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0,
                             scale_pos_weight=(spw if cw else 1.0),
                             tree_method="exact", n_jobs=1, verbosity=0, random_state=seed)
    if name == "LightGBM":
        return LGBMClassifier(learning_rate=0.05, n_estimators=100, max_depth=4,
                              num_leaves=15, min_child_samples=10,
                              subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0,
                              scale_pos_weight=(spw if cw else 1.0),
                              n_jobs=1, verbose=-1, random_state=seed)
    if name == "CatBoost":
        return CatBoostClassifier(learning_rate=0.05, iterations=100, depth=4, l2_leaf_reg=3.0,
                                  scale_pos_weight=(spw if cw else 1.0),
                                  verbose=0, thread_count=1, random_seed=seed)
    raise ValueError(name)

def build_pipe(name, strat, cat_idx, spw, seed):
    steps = []
    if name in ("LogReg", "SVM") or strat.startswith("Scaled+"):
        steps.append(("scaler", StandardScaler()))
    s = make_sampler(strat, cat_idx, seed)
    if s is not None:
        steps.append(("sampler", s))
    steps.append(("clf", make_model(name, strat, spw, seed)))
    return ImbPipeline(steps)

def count_params(clf, name):
    if name == "LogReg": return int(clf.coef_.size + clf.intercept_.size)
    if name == "SVM": return int(clf.support_vectors_.size + len(clf.dual_coef_.ravel()))
    if name == "RF": return int(sum(t.tree_.node_count for t in clf.estimators_))
    if name == "XGBoost": return int(sum(d.count("\n") for d in clf.get_booster().get_dump()))
    if name == "LightGBM": return int(sum(t["num_leaves"] for t in clf.booster_.dump_model()["tree_info"]))
    if name == "CatBoost": return int(clf.tree_count_)
    return -1

def eval_combo(X, y, feat_cols, model_name, strat, tag="full_11feat", n_splits=5, n_repeats=5, cat_names=("V8", "V9")):
    cat_idx = [feat_cols.index(c) for c in cat_names if c in feat_cols]
    t0 = time.time()
    all_y, all_p, all_pr, all_thr = [], [], [], []
    rep_auc, rep_ap, rep_rec, rep_f1 = [], [], [], []
    lbw_folds = []
    pcount = -1

    for rep in range(n_repeats):
        seed = 42 + rep
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        rp = np.zeros(len(y))
        rpr = np.zeros(len(y), dtype=int)
        for fidx, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
            lbw_folds.append(int(y_te.sum()))
            spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fidx * 100)
            oof = np.zeros(len(y_tr))
            for itr, iva in inner.split(X_tr, y_tr):
                ispw = float((y_tr[itr] == 0).sum() / max((y_tr[itr] == 1).sum(), 1))
                ip = build_pipe(model_name, strat, cat_idx, ispw, seed + fidx)
                ip.fit(X_tr[itr], y_tr[itr])
                oof[iva] = ip.predict_proba(X_tr[iva])[:, 1]
            thr = tune_threshold(oof, y_tr, 0.80)
            pipe = build_pipe(model_name, strat, cat_idx, spw, seed + fidx)
            pipe.fit(X_tr, y_tr)
            pb = pipe.predict_proba(X_te)[:, 1]
            pr = (pb >= thr).astype(int)
            rp[te], rpr[te] = pb, pr
            all_thr.append(thr)
            if rep == 0 and fidx == 0:
                pcount = count_params(pipe.named_steps["clf"], model_name)
        rep_auc.append(float(roc_auc_score(y, rp)))
        rep_ap.append(float(average_precision_score(y, rp)))
        rep_rec.append(float(recall_score(y, rpr, zero_division=0)))
        rep_f1.append(float(f1_score(y, rpr, zero_division=0)))
        all_y.append(y); all_p.append(rp); all_pr.append(rpr)

    elapsed = time.time() - t0
    yp, pp, prp = np.concatenate(all_y), np.concatenate(all_p), np.concatenate(all_pr)
    tn, fp, fn, tp = confusion_matrix(yp, prp, labels=[0, 1]).ravel()
    n_tot = len(yp)
    mean_p = np.mean(all_p, axis=0)
    maj_pr = (np.mean(all_pr, axis=0) >= 0.5).astype(int)
    ci = bootstrap_ci(y, mean_p, maj_pr, n_boot=2000, seed=42)

    rec = tp / (tp + fn); prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    spec = tn / (tn + fp)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    row = dict(
        tag=tag, model=model_name, strategy=strat, n_features=len(feat_cols),
        n_folds=n_splits * n_repeats, lbw_fold_min=min(lbw_folds), lbw_fold_max=max(lbw_folds),
        roc_auc=float(roc_auc_score(yp, pp)), roc_auc_lo=ci["auc"][0], roc_auc_hi=ci["auc"][1],
        roc_auc_rep_sd=float(np.std(rep_auc)),
        auprc=float(average_precision_score(yp, pp)), auprc_lo=ci["ap"][0], auprc_hi=ci["ap"][1],
        auprc_rep_sd=float(np.std(rep_ap)),
        recall=float(rec), recall_lo=ci["rec"][0], recall_hi=ci["rec"][1],
        recall_rep_sd=float(np.std(rep_rec)),
        specificity=float(spec), specificity_lo=ci["sp"][0], specificity_hi=ci["sp"][1],
        precision=float(prec), precision_lo=ci["pre"][0], precision_hi=ci["pre"][1],
        f1=float(f1), f1_lo=ci["f1"][0], f1_hi=ci["f1"][1], f1_rep_sd=float(np.std(rep_f1)),
        brier=float(brier_score_loss(yp, pp)), brier_lo=ci["br"][0], brier_hi=ci["br"][1],
        tp_per_1k=1000.0 * tp / n_tot, fn_per_1k=1000.0 * fn / n_tot, fp_per_1k=1000.0 * fp / n_tot,
        fp_1k_lo=ci["fp1k"][0], fp_1k_hi=ci["fp1k"][1],
        fn_1k_lo=ci["fn1k"][0], fn_1k_hi=ci["fn1k"][1],
        mean_thr=float(np.mean(all_thr)), std_thr=float(np.std(all_thr)),
        param_count=pcount, time_sec=float(elapsed),
    )
    out_csv = os.path.join(RES_DIR, f"bench_{tag}.csv")
    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
    np.savez_compressed(
        os.path.join(POOLED_DIR, f"{tag}__{model_name}__{strat}.npz"),
        y=yp, proba=pp, pred=prp,
        rep_auc=rep_auc, rep_ap=rep_ap, rep_rec=rep_rec, rep_f1=rep_f1,
    )
    print(f"  [{tag}] {model_name:8s} | {strat:18s} | AUC={row['roc_auc']:.3f} | AUPRC={row['auprc']:.3f} "
          f"| Rec={row['recall']:.3f} | Prec={row['precision']:.3f} | F1={row['f1']:.3f} "
          f"| Brier={row['brier']:.3f} | FP/1k={row['fp_per_1k']:5.1f} | {elapsed:.1f}s", flush=True)

def run_optimizer():
    df, X, y, feat_cols = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    cat_idx = [feat_cols.index("V8"), feat_cols.index("V9")]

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
            order = np.argsort(fit)
            top4 = Xp[order[:4]]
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

    variants = ["AEO_Modified_F2", "AEO_Standard", "AEO_Eq7_AdaptiveLambda", "RandomSearch"]
    seeds = [42, 43, 44, 45, 46]
    rows, curves = [], {v: [] for v in variants}
    for v in variants:
        for seed in seeds:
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
            curves[v].append(h)
            xr, yr = SMOTENC(cat_idx, random_state=seed).fit_resample(X_tr, y_tr)
            c = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                              tree_method="exact", n_jobs=1, verbosity=0, random_state=seed, **bp)
            c.fit(xr, yr)
            pte = c.predict_proba(X_te)[:, 1]
            rows.append(dict(optimizer=v, seed=seed, best_cv=float(bcv),
                             test_auc=float(roc_auc_score(y_te, pte)),
                             test_auprc=float(average_precision_score(y_te, pte)),
                             time_sec=float(el), **bp))
        sub = [r for r in rows if r["optimizer"] == v]
        print(f"  [OPT] {v:24s} | CV={np.mean([r['best_cv'] for r in sub]):.3f}±{np.std([r['best_cv'] for r in sub]):.3f} "
              f"| AUC={np.mean([r['test_auc'] for r in sub]):.3f} | AUPRC={np.mean([r['test_auprc'] for r in sub]):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "optimizer_comparison.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for v in variants:
        mat = np.array(curves[v])
        m, s = mat.mean(0), mat.std(0)
        ax.plot(np.arange(len(m)), m, label=v, lw=2)
        ax.fill_between(np.arange(len(m)), m - s, m + s, alpha=0.15)
    ax.set_xlabel("Iteration (10 particles/iter; 130 total evaluations)")
    ax.set_ylabel("Best CV Objective (0.5×Recall + 0.5×F1, thr=0.50)")
    ax.set_title("Optimizer Convergence Comparison (XGBoost + SMOTENC, Widened Search Space)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_optimizer_convergence.png"), dpi=300); plt.close(fig)

def run_interp():
    df, _, y, feat_cols = load_data()
    for mode, cols in [("full_11feat", feat_cols),
                       ("no_V8_V9_9feat", [c for c in feat_cols if c not in ("V8", "V9")])]:
        X = df[cols].values.astype(np.float64)
        labels = [FEAT_LABELS.get(c, c) for c in cols]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        shap_abs, perms, all_sv, all_X = [], [], [], []
        for fidx, (tr, te) in enumerate(skf.split(X, y)):
            spw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
            clf = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                learning_rate=0.05, n_estimators=100, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0,
                                scale_pos_weight=spw, tree_method="exact", n_jobs=1, verbosity=0,
                                random_state=42 + fidx)
            clf.fit(X[tr], y[tr])
            sv = shap.TreeExplainer(clf).shap_values(X[te])
            if isinstance(sv, list): sv = sv[1]
            shap_abs.append(np.abs(sv).mean(axis=0))
            all_sv.append(sv); all_X.append(X[te])
            pi = permutation_importance(clf, X[te], y[te], scoring="average_precision",
                                        n_repeats=20, random_state=42 + fidx, n_jobs=1)
            perms.append(pi.importances_mean)
        df_imp = pd.DataFrame({
            "feature": cols, "label": labels,
            "mean_abs_shap": np.mean(shap_abs, 0), "sd_abs_shap": np.std(shap_abs, 0),
            "perm_auprc_mean": np.mean(perms, 0), "perm_auprc_sd": np.std(perms, 0),
        }).sort_values("mean_abs_shap", ascending=False)
        df_imp.to_csv(os.path.join(RES_DIR, f"interpretability_{mode}.csv"), index=False)
        print(f"  [INTERP {mode}]", flush=True)
        print(df_imp.head(6).to_string(index=False), flush=True)
        plt.figure(figsize=(7, 4.6))
        shap.summary_plot(np.vstack(all_sv), np.vstack(all_X), feature_names=labels, show=False)
        plt.title(f"SHAP Summary — Unresampled Class-Weighted XGBoost ({mode})", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"fig_shap_summary_{mode}.png"), dpi=300, bbox_inches="tight"); plt.close()
        dp = df_imp.sort_values("perm_auprc_mean", ascending=True)
        fig, ax = plt.subplots(figsize=(7, 4.3))
        ax.barh(dp["label"], dp["perm_auprc_mean"], xerr=dp["perm_auprc_sd"], color="#2b6cb0", alpha=0.85, capsize=3)
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel("Permutation Importance (Δ AUPRC, unresampled held-out folds)")
        ax.set_title(f"Permutation Importance — Unresampled XGBoost ({mode})")
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, f"fig_perm_importance_{mode}.png"), dpi=300); plt.close(fig)

def run_post():
    df, X, y, feat_cols = load_data()
    cat_idx = [feat_cols.index("V8"), feat_cols.index("V9")]

    # Calibration & DCA
    cal_rows, cal_curves = [], {}
    for strat in ["None", "ClassWeight", "SMOTENC", "SMOTE-Tomek"]:
        for method in ["uncalibrated", "sigmoid", "isotonic"]:
            ay, ap = [], []
            for rep in range(5):
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep)
                for fidx, (tr, te) in enumerate(skf.split(X, y)):
                    spw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
                    base = build_pipe("XGBoost", strat, cat_idx, spw, 42 + rep + fidx)
                    if method == "uncalibrated":
                        base.fit(X[tr], y[tr]); pb = base.predict_proba(X[te])[:, 1]
                    else:
                        cal = CalibratedClassifierCV(base, method=method, cv=3)
                        cal.fit(X[tr], y[tr]); pb = cal.predict_proba(X[te])[:, 1]
                    ay.append(y[te]); ap.append(pb)
            yp, pp = np.concatenate(ay), np.concatenate(ap)
            cal_rows.append(dict(model="XGBoost", strategy=strat, calibration=method,
                                 brier=float(brier_score_loss(yp, pp)),
                                 roc_auc=float(roc_auc_score(yp, pp)),
                                 auprc=float(average_precision_score(yp, pp))))
            cal_curves[f"{strat}_{method}"] = (yp, pp)
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(os.path.join(RES_DIR, "calibration_summary.csv"), index=False)
    print("\n[CAL]\n" + df_cal.to_string(index=False), flush=True)

    # DCA helper
    def nb(yt, p, pts):
        n, prev = len(yt), yt.mean()
        nm, na = [], []
        for pt in pts:
            pr = (p >= pt).astype(int)
            tp = ((pr == 1) & (yt == 1)).sum(); fp = ((pr == 1) & (yt == 0)).sum()
            w = pt / (1.0 - pt)
            nm.append(tp / n - fp / n * w); na.append(prev - (1 - prev) * w)
        return np.array(nm), np.array(na)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for k, lbl in [("None_uncalibrated", "XGB+Raw"),
                   ("ClassWeight_uncalibrated", "XGB+CW (Raw)"),
                   ("ClassWeight_sigmoid", "XGB+CW (Platt)"),
                   ("SMOTENC_uncalibrated", "XGB+SMOTENC (Raw)"),
                   ("SMOTENC_sigmoid", "XGB+SMOTENC (Platt)"),
                   ("SMOTE-Tomek_uncalibrated", "XGB+SMOTE-Tomek (Raw)")]:
        yp, pp = cal_curves[k]
        fp_, mp_ = calibration_curve(yp, pp, n_bins=8, strategy="quantile")
        axes[0].plot(mp_, fp_, marker="o", ms=3.5, lw=1.5, label=f"{lbl} (Brier={brier_score_loss(yp,pp):.3f})")
    axes[0].set_xlabel("Mean Predicted Probability"); axes[0].set_ylabel("Observed LBW Fraction")
    axes[0].set_title("Calibration Curves (Repeated 5×5 CV)"); axes[0].legend(fontsize=7)

    pts = np.linspace(0.01, 0.45, 90)
    _, nb_all = nb(cal_curves["None_uncalibrated"][0], cal_curves["None_uncalibrated"][0], pts)
    axes[1].plot(pts, nb_all, "k--", lw=1.2, label="Treat All")
    axes[1].axhline(0, color="gray", ls=":", lw=1, label="Treat None")
    for k, lbl in [("None_uncalibrated", "XGB+Raw"),
                   ("ClassWeight_sigmoid", "XGB+CW (Platt)"),
                   ("SMOTENC_sigmoid", "XGB+SMOTENC (Platt)"),
                   ("SMOTE-Tomek_uncalibrated", "XGB+SMOTE-Tomek (Raw)")]:
        yp, pp = cal_curves[k]
        m, _ = nb(yp, pp, pts)
        axes[1].plot(pts, m, lw=1.7, label=lbl)
    sp_path = os.path.join(POOLED_DIR, "full_11feat__SVM__SMOTE-Tomek.npz")
    if os.path.exists(sp_path):
        d = np.load(sp_path)
        ms, _ = nb(d["y"], d["proba"], pts)
        axes[1].plot(pts, ms, lw=1.3, ls="-.", label="SVM+SMOTE-Tomek")
    axes[1].set_ylim(-0.02, 0.055)
    axes[1].set_xlabel("Threshold Probability"); axes[1].set_ylabel("Net Benefit")
    axes[1].set_title("Decision Curve Analysis (DCA)"); axes[1].legend(fontsize=7.2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_calibration_and_dca.png"), dpi=300); plt.close(fig)

    # Threshold tradeoff table per 1,000
    thr_rows = []
    for k in ["XGBoost__None", "XGBoost__ClassWeight", "XGBoost__SMOTENC", "XGBoost__SMOTE-Tomek", "SVM__SMOTE-Tomek"]:
        p = os.path.join(POOLED_DIR, f"full_11feat__{k}.npz")
        if not os.path.exists(p): continue
        d = np.load(p); yp, pp = d["y"], d["proba"]; n = len(yp)
        for thr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
            pr = (pp >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(yp, pr, labels=[0, 1]).ravel()
            rec = tp / (tp + fn); prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            spec = tn / (tn + fp)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            thr_rows.append(dict(model_strategy=k, threshold=thr, recall=rec, specificity=spec,
                                 precision=prec, f1=f1, tp_1k=1000*tp/n, fn_1k=1000*fn/n, fp_1k=1000*fp/n))
    pd.DataFrame(thr_rows).to_csv(os.path.join(RES_DIR, "threshold_tradeoff_per_1k.csv"), index=False)

    # Statistical tests across repeats (ref = XGBoost__SMOTE-Tomek)
    def rb(diff):
        diff = diff[diff != 0]
        if len(diff) == 0: return 0.0
        rk = pd.Series(np.abs(diff)).rank().values
        return float((rk[diff > 0].sum() - rk[diff < 0].sum()) / rk.sum())
    ref_k = "XGBoost__SMOTE-Tomek"
    comps = ["SVM__SMOTE-Tomek", "XGBoost__ClassWeight", "XGBoost__SMOTENC", "XGBoost__None",
             "LogReg__ClassWeight", "RF__ClassWeight", "LightGBM__ClassWeight", "CatBoost__ClassWeight"]
    ref = np.load(os.path.join(POOLED_DIR, f"full_11feat__{ref_k}.npz"))
    rng = np.random.default_rng(42)
    srows = []
    for ck in comps:
        cp = os.path.join(POOLED_DIR, f"full_11feat__{ck}.npz")
        if not os.path.exists(cp): continue
        cd = np.load(cp)
        p_raws, tmp = [], []
        for mk, lbl in [("rep_rec", "Recall"), ("rep_f1", "F1"), ("rep_auc", "ROC-AUC"), ("rep_ap", "AUPRC")]:
            a, b = ref[mk], cd[mk]
            diff = a - b
            try: w, pr = wilcoxon(a, b, zero_method="wilcox")
            except Exception: w, pr = 0.0, 1.0
            bm = [diff[rng.integers(0, len(diff), size=len(diff))].mean() for _ in range(2000)]
            lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
            eq = (lo >= -0.05 and hi <= 0.05) if lbl == "Recall" else None
            p_raws.append(pr)
            tmp.append(dict(ref=ref_k, comp=ck, metric=lbl, ref_mean=float(a.mean()), ref_sd=float(a.std()),
                            comp_mean=float(b.mean()), comp_sd=float(b.std()), diff_mean=float(diff.mean()),
                            diff_lo=lo, diff_hi=hi, W=float(w), p_raw=float(pr), rank_biserial_r=rb(diff),
                            eq_margin_005=eq))
        _, pa, _, _ = multipletests(p_raws, method="bonferroni")
        for r, p_ in zip(tmp, pa): r["p_bonf"] = float(p_); srows.append(r)
    pd.DataFrame(srows).to_csv(os.path.join(RES_DIR, "statistical_tests_revised.csv"), index=False)

    # ROC/PR & Ablation plots
    keys = [("XGBoost__None", "XGB+Raw"), ("XGBoost__ClassWeight", "XGB+CW"),
            ("XGBoost__SMOTENC", "XGB+SMOTENC"), ("XGBoost__SMOTE-Tomek", "XGB+SMOTE-Tomek"),
            ("LightGBM__ClassWeight", "LGBM+CW"), ("CatBoost__ClassWeight", "CatBoost+CW"),
            ("RF__ClassWeight", "RF+CW"), ("LogReg__ClassWeight", "LogReg+CW"),
            ("SVM__SMOTE-Tomek", "SVM+SMOTE-Tomek")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for k, lbl in keys:
        p = os.path.join(POOLED_DIR, f"full_11feat__{k}.npz")
        if not os.path.exists(p): continue
        d = np.load(p); yp, pp = d["y"], d["proba"]
        fpr, tpr, _ = roc_curve(yp, pp)
        axes[0].plot(fpr, tpr, lw=1.6, label=f"{lbl} ({roc_auc_score(yp,pp):.3f})")
        pc, rc, _ = precision_recall_curve(yp, pp)
        axes[1].plot(rc, pc, lw=1.6, label=f"{lbl} ({average_precision_score(yp,pp):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.9)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Pooled ROC Curves (Repeated 5×5 Stratified CV)"); axes[0].legend(fontsize=7, loc="lower right")
    axes[1].axhline(0.0539, color="k", ls="--", lw=0.9, label="Baseline (0.054)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Pooled Precision–Recall Curves (Repeated 5×5 CV)"); axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_roc_pr_benchmark.png"), dpi=300); plt.close(fig)

    df_full = pd.read_csv(os.path.join(RES_DIR, "bench_full_11feat.csv"))
    df_no89 = pd.read_csv(os.path.join(RES_DIR, "bench_ablation_no_V8_V9.csv"))
    ms = ["LogReg", "RF", "SVM", "XGBoost", "LightGBM", "CatBoost"]
    fv = [df_full.loc[(df_full.model == m) & (df_full.strategy == "ClassWeight"), "roc_auc"].values[0] for m in ms]
    nv = [df_no89.loc[(df_no89.model == m) & (df_no89.strategy == "ClassWeight"), "roc_auc"].values[0] for m in ms]
    x, w = np.arange(len(ms)), 0.36
    fig, ax = plt.subplots(figsize=(8, 4.4))
    b1 = ax.bar(x - w/2, fv, w, label="Full 11 features (incl. V8 & V9)", color="#2b6cb0")
    b2 = ax.bar(x + w/2, nv, w, label="Ablation: 9 obstetric features (excl. V8 & V9)", color="#dd6b20")
    ax.axhline(0.5, color="gray", ls="--", lw=0.9, label="Chance (0.50)")
    ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_ylim(0.3, 1.05)
    ax.set_ylabel("Pooled ROC-AUC (Repeated 5×5 Stratified CV)")
    ax.set_title("Ablation Analysis: Impact of Removing V8 (TT) and V9 (Iron Suppl.)")
    ax.legend(fontsize=8)
    for rect in list(b1) + list(b2):
        ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + 0.012,
                f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_ablation_v8_v9.png"), dpi=300); plt.close(fig)
    print("\n[POST] All plots & stats saved!", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bench":
        tag, model = sys.argv[2], sys.argv[3]
        strats = sys.argv[4].split(",")
        df, _, y, feat_cols = load_data()
        if tag == "ablation_no_V8_V9":
            cols = [c for c in feat_cols if c not in ("V8", "V9")]; cats = ()
        elif tag == "ablation_no_V8":
            cols = [c for c in feat_cols if c != "V8"]; cats = ("V9",)
        elif tag == "ablation_no_V9":
            cols = [c for c in feat_cols if c != "V9"]; cats = ("V8",)
        else:
            cols = feat_cols; cats = ("V8", "V9")
        X = df[cols].values.astype(np.float64)
        for s in strats:
            eval_combo(X, y, cols, model, s, tag=tag, n_splits=5, n_repeats=5, cat_names=cats)
    elif cmd == "opt":
        run_optimizer()
    elif cmd == "interp":
        run_interp()
    elif cmd == "post":
        run_post()
