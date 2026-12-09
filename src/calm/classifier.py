"""Leave-one-subject-out wrist-state classifier (spec section 7).

For test subject j at position i of the subject list, the three subjects at
positions i+1, i+2, i+3 (mod n) form the calibration set and the remaining
eleven subjects train the model. Every quantity the policies use for test
subject j (pi_t, calibration scores, tuning-subject probabilities) comes from
this single model, so no calibration or tuning subject is ever in its
training data.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

from calm.features import FEATURE_NAMES


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
        class_weight="balanced", random_state=0)


def expected_calibration_error(probs, y, n_bins=15):
    """ECE with equal-width confidence bins on the predicted (top) class."""
    probs = np.asarray(probs)
    y = np.asarray(y)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(probs, y):
    pred = np.asarray(probs).argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2])),
        "ece": expected_calibration_error(probs, y, n_bins=15),
    }


def split_positions(n_subjects, i, n_calib=3):
    """Calibration positions for test position i (fixed rotation)."""
    return [(i + k) % n_subjects for k in range(1, n_calib + 1)]


@dataclass
class LOSOFold:
    test: int
    calib: list
    train: list
    model: object
    probs: dict                 # subject -> (n_windows, 3) probabilities
    s_cal: np.ndarray           # sorted LAC scores on calibration windows
    metrics: dict = field(default_factory=dict)
    s_cal_cls: list = field(default_factory=list)  # sorted LAC scores per true state


def fit_loso(df, subjects=None, feature_cols=FEATURE_NAMES):
    """Fit one model per test subject and return a list of LOSOFold."""
    subjects = list(subjects) if subjects is not None else sorted(df["subject"].unique())
    n = len(subjects)
    folds = []
    for i, test in enumerate(subjects):
        calib = [subjects[p] for p in split_positions(n, i)]
        train = [s for s in subjects if s != test and s not in calib]
        tr = df[df["subject"].isin(train)]
        model = make_model().fit(tr[feature_cols].to_numpy(), tr["state"].to_numpy())

        probs = {}
        for s in [test] + calib:
            sub = df[df["subject"] == s]
            probs[s] = model.predict_proba(sub[feature_cols].to_numpy())

        cal = df[df["subject"].isin(calib)]
        p_cal = model.predict_proba(cal[feature_cols].to_numpy())
        y_cal = cal["state"].to_numpy()
        scores = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
        s_cal = np.sort(scores)
        s_cal_cls = [np.sort(scores[y_cal == k]) for k in range(p_cal.shape[1])]

        te = df[df["subject"] == test]
        metrics = classification_metrics(probs[test], te["state"].to_numpy())
        folds.append(LOSOFold(test=test, calib=calib, train=train, model=model,
                              probs=probs, s_cal=s_cal, metrics=metrics,
                              s_cal_cls=s_cal_cls))
    return folds


def loso_table(folds, df):
    """Per-test-subject classifier metrics (one row per fold)."""
    rows = []
    for f in folds:
        n = int((df["subject"] == f.test).sum())
        rows.append({"test_subject": f.test, "n_windows": n,
                     "calib_subjects": " ".join(str(c) for c in f.calib),
                     **f.metrics})
    return pd.DataFrame(rows)
