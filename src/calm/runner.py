"""Shared job builders and per-subject workers for the experiment scripts."""

import numpy as np
import pandas as pd

from calm.policies import MAIN_POLICIES, PolicyConfig, make_policy
from calm.simulate import build_inputs, run_subject
from calm.tune import tune_eu_lambda

MAIN_SEEDS = (1, 2, 3, 4, 5)
SWEEP_SEEDS = (1, 2, 3)
N_DAYS = 5            # simulated days for the main and Pareto/robustness runs
MAX_DAYS = 10         # inputs are built for the longest run (E4 uses 10 days)
TRACE_SEED = 1


def _cfg(**overrides):
    return PolicyConfig(**overrides)


def main_job(df, fold, subject_index):
    """Inputs for the main experiment for the fold's test subject."""
    j = fold.test
    return {
        "subject": j,
        "subject_index": subject_index,
        "s_cal": fold.s_cal,
        "test_inputs": build_inputs(df, fold, j, n_days=MAX_DAYS),
        "calib_inputs": [build_inputs(df, fold, c, n_days=MAX_DAYS) for c in fold.calib],
    }


def run_main_subject(job):
    """Tune EU-lambda on calibration subjects, then run every main policy."""
    cfg = _cfg()
    lam, tune_table = tune_eu_lambda(job["calib_inputs"], cfg=cfg, budget=cfg.B)
    inp = job["test_inputs"]
    out_rows, trace = [], []
    for name in MAIN_POLICIES:
        for seed in MAIN_SEEDS:
            pol = make_policy(name, cfg, job["s_cal"], lam=lam)
            rows, _ = run_subject(pol, inp, seed, n_days=N_DAYS)
            for r in rows:
                out_rows.append({"policy": name, "subject": job["subject"],
                                 "seed": seed, "lambda": lam if name == "EU-lambda" else np.nan, **r})
    if job["subject_index"] == 0:
        pol = make_policy("CALM", cfg, job["s_cal"])
        _, tr = run_subject(pol, inp, TRACE_SEED, n_days=N_DAYS, trace=True)
        trace = [{"subject": job["subject"], "seed": TRACE_SEED, **t} for t in tr]
    tune_rows = [{"test_subject": job["subject"], "chosen_lambda": lam,
                  "grid_lambda": t["lambda"], "mean_cost_per_step": t["mean_cost_per_step"]}
                 for t in tune_table]
    return out_rows, trace, tune_rows, {"subject": job["subject"], "lambda": lam}


def sweep_subject_job(df, folds_by_subject, subject, delta_list, seeds, lam_map):
    """Build every input (per drift level and seed) needed by a sweep worker."""
    fold = folds_by_subject[subject]
    inputs = {}
    for delta in delta_list:
        for seed in seeds:
            inputs[(delta, seed)] = build_inputs(df, fold, subject, n_days=MAX_DAYS,
                                                 delta=delta, drift_seed=seed)
    return {"subject": subject, "s_cal": fold.s_cal, "inputs": inputs,
            "lam": lam_map.get(subject, 1.0)}


def run_sweep_subject(args):
    """Run a list of task specs for one subject.

    Each task: dict(family, param, value, policy, cfg (overrides), K, lam, r,
    delta, seeds). Returns metric rows tagged with the task parameters.
    """
    job, tasks = args
    out = []
    for t in tasks:
        cfg = _cfg(**t.get("cfg", {}))
        for seed in t["seeds"]:
            inp = job["inputs"][(t.get("delta", 0.0), seed)]
            lam = t.get("lam", job["lam"])
            pol = make_policy(t["policy"], cfg, job["s_cal"], lam=lam, K=t.get("K"))
            rows, _ = run_subject(pol, inp, seed, n_days=t.get("n_days", N_DAYS),
                                  r=t.get("r", 0.02), receptivity=t.get("receptivity", (0.0, 0.0)))
            cfg_used = cfg
            for r in rows:
                out.append({
                    "family": t["family"], "param": t["param"],
                    "param_value": t["value"],
                    "policy": t["policy"], "subject": job["subject"], "seed": seed,
                    "r": t.get("r", 0.02), "alpha": cfg_used.alpha, "V": cfg_used.V,
                    "K": t.get("K", np.nan), "delta": t.get("delta", 0.0),
                    "lambda_used": lam if t["policy"] == "EU-lambda" else np.nan,
                    **r})
    return out
