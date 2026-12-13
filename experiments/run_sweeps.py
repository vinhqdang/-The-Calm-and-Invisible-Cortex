"""Experiment E2 (Pareto) and E3 (robustness) plus E4 (receptivity drift).

Writes results/pareto.csv, results/robustness_label_rate.csv,
results/robustness_alpha.csv, results/robustness_drift.csv and
results/robustness_receptivity.csv. Requires results/eu_lambda.csv from run_main.py
(EU-lambda and EU-adapt use its budget-tuned lambda, EU-net its net-tuned lambda).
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

CALM_V = [1, 2, 5, 10, 20, 50, 100, 200, 400]
EU_LAMBDA = [0.1, 0.2, 0.5, 1, 2, 5, 10]
BATCH_K = [20, 40, 60, 120, 240]
LABEL_RATES = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.1]
ALPHAS = [0.05, 0.1, 0.2, 0.3]
DRIFT_DELTAS = [0.0, 0.25, 0.5]
DRIFT_POLICIES = ["CALM", "CALM-nolearn", "CALM-marg", "CALM-static", "DPP-plugin", "EU-lambda",
                  "EU-net", "EU-adapt", "Gate"]
RECEPTIVITY_POLICIES = ["CALM", "CALM-nolearn", "CALM-priorattr", "CALM-marg", "EU-lambda",
                        "EU-net", "EU-adapt", "DPP-plugin"]
RECEPTIVITY = (0.1, -0.25)   # INT logit +0.1/day, AMB logit -0.25/day
RECEPTIVITY_DAYS = 10
FAMILIES = ("pareto", "label", "alpha", "drift", "receptivity")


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


def label_tasks():
    return [dict(family="label_rate", param="r", value=r, policy="CALM", r=r, seeds=SWEEP_SEEDS)
            for r in LABEL_RATES]


def alpha_tasks():
    return [dict(family="alpha", param="alpha", value=a, policy="CALM", cfg={"alpha": a},
                 seeds=SWEEP_SEEDS) for a in ALPHAS]


def drift_tasks():
    return [dict(family="drift", param="delta", value=d, policy=p, delta=d, seeds=SWEEP_SEEDS)
            for d in DRIFT_DELTAS for p in DRIFT_POLICIES]


def receptivity_tasks():
    return [dict(family="receptivity", param="d_int,d_amb", value=f"{RECEPTIVITY[0]},{RECEPTIVITY[1]}",
                 policy=p, n_days=RECEPTIVITY_DAYS, receptivity=RECEPTIVITY, seeds=SWEEP_SEEDS)
            for p in RECEPTIVITY_POLICIES]


def run_phase(pool, df, folds_by_subject, lam_map, delta_list, tasks):
    jobs = []
    for s in folds_by_subject:
        job = sweep_subject_job(df, folds_by_subject, s, delta_list, SWEEP_SEEDS, lam_map)
        jobs.append((job, tasks))
    out = []
    for rows in pool.imap_unordered(run_sweep_subject, jobs):
        out.extend(rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(ROOT, "data/processed/wesad_wrist_features.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help="comma-separated subset of: " + ",".join(FAMILIES)
                    + " (dataset 2 uses drift,receptivity)")
    args = ap.parse_args(argv)
    families = set(args.families.split(","))
    unknown = families - set(FAMILIES)
    if unknown:
        ap.error(f"unknown sweep families: {sorted(unknown)}")
    t0 = time.time()

    df = pd.read_csv(args.features)
    folds = fit_loso(df)
    folds_by_subject = {f.test: f for f in folds}
    lam_table = pd.read_csv(os.path.join(args.results, "eu_lambda.csv"))
    if "lambda_net" not in lam_table.columns:
        ap.error("eu_lambda.csv has no lambda_net column; re-run run_main.py first")
    lam_map = {s: {"budget": b, "net": n} for s, b, n in
               zip(lam_table["subject"], lam_table["lambda"], lam_table["lambda_net"])}

    def save(rows, name):
        pd.DataFrame(rows).to_csv(os.path.join(args.results, name), index=False, float_format="%.6g")
        print(f"wrote {name} ({len(rows)} rows) at {time.time() - t0:.0f}s", flush=True)

    # (family, deltas, tasks builder, output file); the order matches the WESAD run.
    plan = [
        ("pareto", [0.0], pareto_tasks, "pareto.csv"),
        ("label", [0.0], label_tasks, "robustness_label_rate.csv"),
        ("alpha", [0.0], alpha_tasks, "robustness_alpha.csv"),
        ("drift", DRIFT_DELTAS, drift_tasks, "robustness_drift.csv"),
        ("receptivity", [0.0], receptivity_tasks, "robustness_receptivity.csv"),
    ]
    with mp.Pool(args.procs) as pool:
        for fam, deltas, builder, name in plan:
            if fam in families:
                save(run_phase(pool, df, folds_by_subject, lam_map, deltas, builder()), name)
    print(f"sweeps done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
