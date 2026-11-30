"""Optional robustness checks for CRABLOX training.

Ported from the students' `newmethodology_november.ipynb` (ver3.1):
Y-scrambling, permutation test, bootstrap confidence intervals,
repeated scaffold-grouped evaluation, and a leak-free OOF F2 threshold.

All functions are pure scikit-learn/numpy and take already-cleaned
DataFrames/Series so they can be reused by the web training job.
"""
import os

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def _n_jobs() -> int:
    cores = max(1, os.cpu_count() or 1)
    try:
        jobs = int(os.environ.get("CRABLOX_TRAIN_JOBS", min(2, cores)))
    except ValueError:
        jobs = min(2, cores)
    return max(1, min(jobs, cores))


def _rf(params: dict, seed: int = 42) -> RandomForestClassifier:
    p = dict(params or {})
    p.setdefault("class_weight", "balanced")
    p.setdefault("n_estimators", 300)
    p["random_state"] = seed
    p["n_jobs"] = _n_jobs()
    return RandomForestClassifier(**p)


def _align(X_train, y_train, X_test, y_test):
    return (
        X_train.reset_index(drop=True),
        y_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def y_scrambling(X_train, y_train, X_test, y_test, base_params,
                 n: int = 20, seed: int = 42) -> dict:
    """Compare the real MCC with MCCs from models fit on shuffled labels."""
    X_train, y_train, X_test, y_test = _align(X_train, y_train, X_test, y_test)
    rng = np.random.RandomState(seed)

    real_clf = _rf(base_params, seed).fit(X_train, y_train)
    real_mcc = float(matthews_corrcoef(y_test, real_clf.predict(X_test)))

    scrambled = []
    for _ in range(max(0, int(n))):
        y_sh = y_train.sample(frac=1.0, random_state=int(rng.randint(0, 1_000_000)))
        clf = _rf(base_params, seed).fit(X_train, y_sh.reset_index(drop=True))
        scrambled.append(float(matthews_corrcoef(y_test, clf.predict(X_test))))

    return {
        "n": len(scrambled),
        "real_mcc": round(real_mcc, 4),
        "scrambled_mcc": [round(v, 4) for v in scrambled],
        "scrambled_max": round(max(scrambled), 4) if scrambled else None,
        "pass": bool(scrambled and real_mcc > max(scrambled)),
    }


def permutation_test(X_train, y_train, X_test, y_test, base_params,
                     n: int = 200, seed: int = 42) -> dict:
    """Exact empirical permutation p-value for the test-set MCC."""
    X_train, y_train, X_test, y_test = _align(X_train, y_train, X_test, y_test)
    rng = np.random.RandomState(seed + 1)

    real_clf = _rf(base_params, seed).fit(X_train, y_train)
    real_mcc = float(matthews_corrcoef(y_test, real_clf.predict(X_test)))

    perm = []
    for _ in range(max(0, int(n))):
        y_sh = y_train.sample(frac=1.0, random_state=int(rng.randint(0, 1_000_000)))
        clf = _rf(base_params, seed).fit(X_train, y_sh.reset_index(drop=True))
        perm.append(float(matthews_corrcoef(y_test, clf.predict(X_test))))

    n_ge = int(sum(v >= real_mcc for v in perm))
    return {
        "n": len(perm),
        "real_mcc": round(real_mcc, 4),
        "permuted_mcc": [round(v, 4) for v in perm],
        "permuted_mean": round(float(np.mean(perm)), 4) if perm else None,
        "permuted_max": round(float(np.max(perm)), 4) if perm else None,
        "p_value": round((1 + n_ge) / (len(perm) + 1), 4) if perm else None,
    }


def bootstrap_ci(y_true, proba, n: int = 500, seed: int = 42) -> dict:
    """Bootstrap 95% confidence intervals for headline test metrics."""
    y = np.asarray(y_true)
    p = np.asarray(proba, dtype=float)
    rng = np.random.RandomState(seed)
    vals = {k: [] for k in ("mcc", "precision", "recall", "f1", "roc_auc")}
    for _ in range(max(0, int(n))):
        idx = rng.randint(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        if np.unique(yb).size < 2:
            continue
        pred = (pb >= 0.5).astype(int)
        vals["mcc"].append(matthews_corrcoef(yb, pred))
        vals["precision"].append(precision_score(yb, pred, zero_division=0))
        vals["recall"].append(recall_score(yb, pred, zero_division=0))
        vals["f1"].append(f1_score(yb, pred, zero_division=0))
        vals["roc_auc"].append(roc_auc_score(yb, pb))
    out = {}
    for k, v in vals.items():
        if not v:
            continue
        out[k] = {
            "mean": round(float(np.mean(v)), 4),
            "ci_lower_95": round(float(np.percentile(v, 2.5)), 4),
            "ci_upper_95": round(float(np.percentile(v, 97.5)), 4),
        }
    return out


def repeated_grouped_evaluation(X, y, groups, base_params,
                                n: int = 20, seed: int = 42,
                                method: str = "isotonic") -> dict:
    """Activity-style robustness: mean ± sd over repeated scaffold-grouped splits."""
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    rows = []
    for rep in range(max(0, int(n))):
        split_seed = seed + rep
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed)
        tr, te = next(gss.split(X, y, groups=groups))
        if y.iloc[tr].nunique() < 2 or y.iloc[te].nunique() < 2:
            continue
        pos = int(y.iloc[tr].sum())
        neg = len(tr) - pos
        cv = max(2, min(5, pos, neg))
        clf = _rf(base_params, split_seed)
        cal = CalibratedClassifierCV(clf, method=method, cv=cv)
        cal.fit(X.iloc[tr], y.iloc[tr])
        proba = cal.predict_proba(X.iloc[te])[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "repeat": rep,
            "seed": split_seed,
            "n_test": int(len(te)),
            "mcc": float(matthews_corrcoef(y.iloc[te], pred)),
            "precision": float(precision_score(y.iloc[te], pred, zero_division=0)),
            "recall": float(recall_score(y.iloc[te], pred, zero_division=0)),
            "f1": float(f1_score(y.iloc[te], pred, zero_division=0)),
            "f2": float(fbeta_score(y.iloc[te], pred, beta=2, zero_division=0)),
            "accuracy": float(accuracy_score(y.iloc[te], pred)),
            "roc_auc": float(roc_auc_score(y.iloc[te], proba)) if y.iloc[te].nunique() > 1 else None,
        })
    summary = {}
    for key in ("mcc", "precision", "recall", "f1", "f2", "accuracy", "roc_auc"):
        v = [r[key] for r in rows if r.get(key) is not None]
        summary[key] = {
            "mean": round(float(np.mean(v)), 4) if v else None,
            "sd": round(float(np.std(v)), 4) if v else None,
        }
    return {"n_repeats": len(rows), "rows": rows, "summary": summary}


def leak_free_f2_threshold(X_train, y_train, groups, base_params,
                           method: str = "isotonic", seed: int = 42,
                           cv_folds: int = 5) -> dict:
    """Pick an F2 threshold from training out-of-fold predictions only."""
    X = X_train.reset_index(drop=True)
    y = y_train.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    folds = max(2, min(int(cv_folds), pos, neg))
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)

    oof = np.zeros(len(y))
    for tr, te in sgkf.split(X, y, groups=groups):
        p = int(y.iloc[tr].sum())
        n = len(tr) - p
        inner_cv = max(2, min(3, p, n))
        clf = _rf(base_params, seed)
        cal = CalibratedClassifierCV(clf, method=method, cv=inner_cv)
        cal.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = cal.predict_proba(X.iloc[te])[:, 1]

    thresholds = np.linspace(0.01, 0.99, 99)
    scores = np.array([
        fbeta_score(y, (oof >= t).astype(int), beta=2, zero_division=0)
        for t in thresholds
    ])
    best = int(np.argmax(scores))
    return {
        "threshold": round(float(thresholds[best]), 4),
        "oof_f2": round(float(scores[best]), 4),
    }
