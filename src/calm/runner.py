"""Shared job builders and per-subject workers for the experiment scripts."""

import numpy as np
import pandas as pd

from calm.policies import MAIN_POLICIES, PolicyConfig, make_policy
from calm.env import DEFAULT_R
from calm.simulate import build_inputs, run_subject
from calm.tune import tune_eu_lambda, tune_eu_lambda_net

EU_POLICIES = ("EU-lambda", "EU-net", "EU-adapt")
MAIN_SEEDS = (1, 2, 3, 4, 5)
SWEEP_SEEDS = (1, 2, 3)
N_DAYS = 5            # simulated days for the main and Pareto/robustness runs
MAX_DAYS = 10         # inputs are built for the longest run (E4 uses 10 days)
TRACE_SEED = 1


def _cfg(**overrides):
    return PolicyConfig(**overrides)


def subject_seed_keys(subjects):
    """Integer SeedSequence key for every subject id.

    Numeric ids (WESAD subject numbers) are their own key, so WESAD seeds are
    unchanged. String ids (dataset 2) use their index in the sorted subject list.
    """
    subjects = list(subjects)
    if all(isinstance(s, (int, np.integer)) for s in subjects):
        return {s: int(s) for s in subjects}
    return {s: i for i, s in enumerate(sorted(subjects))}


def main_job(df, fold, subject_index):
    """Inputs for the main experiment for the fold's test subject."""
    j = fold.test
    keys = subject_seed_keys(df["subject"].unique())
    return {
        "subject": j,
        "subject_index": subject_index,
        "s_cal": fold.s_cal,
        "s_cal_cls": fold.s_cal_cls,
        "test_inputs": build_inputs(df, fold, j, n_days=MAX_DAYS, seed_id=keys[j]),
        "calib_inputs": [build_inputs(df, fold, c, n_days=MAX_DAYS, seed_id=keys[c])
                         for c in fold.calib],
    }


def eu_lambda_for(name, lam_budget, lam_net):
    """The lambda an EU-type policy uses: net-tuned for EU-net, budget-tuned otherwise."""
    if name == "EU-net":
        return lam_net
    if name in ("EU-lambda", "EU-adapt"):
        return lam_budget
    return None


def run_main_subject(job):
    """Tune EU-lambda (budget) and EU-net (net utility) on calibration subjects, then run
    every main policy."""
    cfg = _cfg()
    lam, tune_table = tune_eu_lambda(job["calib_inputs"], cfg=cfg, budget=cfg.B)
    lam_net = tune_eu_lambda_net(job["calib_inputs"], cfg=cfg)
    inp = job["test_inputs"]
    out_rows, trace = [], []
    for name in MAIN_POLICIES:
        lam_used = eu_lambda_for(name, lam, lam_net)
        for seed in MAIN_SEEDS:
            pol = make_policy(name, cfg, job["s_cal"], lam=lam_used, s_cal_cls=job["s_cal_cls"])
            rows, _ = run_subject(pol, inp, seed, n_days=N_DAYS)
            for r in rows:
                out_rows.append({"policy": name, "subject": job["subject"],
                                 "seed": seed, "lambda": np.nan if lam_used is None else lam_used,
                                 **r})
    if job["subject_index"] == 0:
        pol = make_policy("CALM", cfg, job["s_cal"], s_cal_cls=job["s_cal_cls"])
        _, tr = run_subject(pol, inp, TRACE_SEED, n_days=N_DAYS, trace=True)
        trace = [{"subject": job["subject"], "seed": TRACE_SEED, **t} for t in tr]
    tune_rows = [{"test_subject": job["subject"], "chosen_lambda": lam,
                  "grid_lambda": t["lambda"], "mean_cost_per_step": t["mean_cost_per_step"]}
                 for t in tune_table]
    return out_rows, trace, tune_rows, {"subject": job["subject"], "lambda": lam,
                                        "lambda_net": lam_net}


def sweep_subject_job(df, folds_by_subject, subject, delta_list, seeds, lam_map):
    """Build every input (per drift level and seed) needed by a sweep worker."""
    fold = folds_by_subject[subject]
    keys = subject_seed_keys(folds_by_subject.keys())
    inputs = {}
    for delta in delta_list:
        for seed in seeds:
            inputs[(delta, seed)] = build_inputs(df, fold, subject, n_days=MAX_DAYS,
                                                 delta=delta, drift_seed=seed,
                                                 seed_id=keys[subject])
    return {"subject": subject, "s_cal": fold.s_cal, "s_cal_cls": fold.s_cal_cls,
            "inputs": inputs,
            "lam": lam_map.get(subject, {"budget": 1.0, "net": 1.0})}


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
            lam = t.get("lam")
            if lam is None:
                lam = job["lam"]["net" if t["policy"] == "EU-net" else "budget"]
            pol = make_policy(t["policy"], cfg, job["s_cal"], lam=lam, K=t.get("K"),
                              s_cal_cls=job["s_cal_cls"])
            rows, _ = run_subject(pol, inp, seed, n_days=t.get("n_days", N_DAYS),
                                  r=t.get("r", DEFAULT_R), receptivity=t.get("receptivity", (0.0, 0.0)))
            cfg_used = cfg
            for r in rows:
                out.append({
                    "family": t["family"], "param": t["param"],
                    "param_value": t["value"],
                    "policy": t["policy"], "subject": job["subject"], "seed": seed,
                    "r": t.get("r", DEFAULT_R), "alpha": cfg_used.alpha, "V": cfg_used.V,
                    "K": t.get("K", np.nan), "delta": t.get("delta", 0.0),
                    "lambda_used": lam if t["policy"] in EU_POLICIES else np.nan,
                    **r})
    return out
