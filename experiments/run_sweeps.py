"""Experiments E2 (Pareto) and E3 (robustness): see spec sections 6 and E2/E3 of the task.

Writes results/pareto.csv, results/robustness_label_rate.csv,
results/robustness_alpha.csv and results/robustness_drift.csv.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time

import pandas as pd

from calm.classifier import fit_loso
from calm.runner import SWEEP_SEEDS, run_sweep_subject, sweep_subject_job

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CALM_V = [1, 2, 5, 10, 20, 50, 100]
EU_LAMBDA = [0.1, 0.2, 0.5, 1, 2, 5, 10]
BATCH_K = [20, 40, 60, 120, 240]
LABEL_RATES = [0.005, 0.01, 0.02, 0.05, 0.1]
ALPHAS = [0.05, 0.1, 0.2, 0.3]
DRIFT_DELTAS = [0.0, 0.25, 0.5]
DRIFT_POLICIES = ["CALM", "CALM-static", "DPP-plugin", "EU-lambda", "Gate"]


def pareto_tasks():
    t = []
    for v in CALM_V:
        t.append(dict(family="CALM", param="V", value=v, policy="CALM", cfg={"V": float(v)},
                      seeds=SWEEP_SEEDS))
    for lam in EU_LAMBDA:
        t.append(dict(family="EU-lambda", param="lambda", value=lam, policy="EU-lambda",
                      lam=float(lam), seeds=SWEEP_SEEDS))
    for k in BATCH_K:
        t.append(dict(family="Batch", param="K", value=k, policy="Batch-%d" % k, K=k,
                      seeds=SWEEP_SEEDS))
    for v in CALM_V:
        t.append(dict(family="DPP-plugin", param="V", value=v, policy="DPP-plugin",
                      cfg={"V": float(v)}, seeds=SWEEP_SEEDS))
    return t


def robustness_tasks(label=True, alpha=True, drift=True):
    label_t, alpha_t, drift_t = [], [], []
    if label:
        for r in LABEL_RATES:
            label_t.append(dict(family="label_rate", param="r", value=r, policy="CALM", r=r,
                                seeds=SWEEP_SEEDS))
    if alpha:
        for a in ALPHAS:
            alpha_t.append(dict(family="alpha", param="alpha", value=a, policy="CALM",
                                cfg={"alpha": a}, seeds=SWEEP_SEEDS))
    if drift:
        for d in DRIFT_DELTAS:
            for p in DRIFT_POLICIES:
                drift_t.append(dict(family="drift", param="delta", value=d, policy=p,
                                    delta=d, seeds=SWEEP_SEEDS))
    return label_t, alpha_t, drift_t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(ROOT, "data/processed/wesad_wrist_features.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()

    df = pd.read_csv(args.features)
    folds = fit_loso(df)
    folds_by_subject = {f.test: f for f in folds}
    tune = pd.read_csv(os.path.join(args.results, "eu_lambda_tuning.csv"))
    lam_map = tune.drop_duplicates("test_subject").set_index("test_subject")["lambda"].to_dict()

    # Pareto sweep (no drift).
    pareto = pareto_tasks()
    deltas = sorted(set(DRIFT_DELTAS))
    label_t, alpha_t, drift_t = robustness_tasks()

    jobs_pareto = []
    for s in folds_by_subject:
        job = sweep_subject_job(df, folds_by_subject, s, [0.0], SWEEP_SEEDS, lam_map)
        jobs_pareto.append((job, pareto + label_t + alpha_t))
    jobs_drift = []
    for s in folds_by_subject:
        job = sweep_subject_job(df, folds_by_subject, s, [d for d in deltas if d > 0], SWEEP_SEEDS, lam_map)
        job["inputs"].update({k: v for k, v in sweep_subject_job(
            df, folds_by_subject, s, [0.0], SWEEP_SEEDS, lam_map)["inputs"].items()})
        jobs_drift.append((job, drift_t))

    rows_all = {"pareto": [], "label": [], "alpha": [], "drift": []}
    with mp.Pool(args.procs) as pool:
        for out in pool.imap_unordered(run_sweep_subject, jobs_pareto):
            for r in out:
                if r["family"] == "label_rate":
                    rows_all["label"].append(r)
                elif r["family"] == "alpha":
                    rows_all["alpha"].append(r)
                else:
                    rows_all["pareto"].append(r)
        for out in pool.imap_unordered(run_sweep_subject, jobs_drift):
            rows_all["drift"].extend(out)

    def save(rows, name):
        pd.DataFrame(rows).to_csv(os.path.join(args.results, name), index=False, float_format="%.6g")
        print(f"wrote {name} ({len(rows)} rows)", flush=True)

    save(rows_all["pareto"], "pareto.csv")
    save(rows_all["label"], "robustness_label_rate.csv")
    save(rows_all["alpha"], "robustness_alpha.csv")
    save(rows_all["drift"], "robustness_drift.csv")
    print(f"sweeps done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
