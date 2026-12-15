"""Non-stationary scenarios: each policy run for ND days under drifting receptivity
(INT/AMB uptake logit shifts) and strain-propensity schedules.

Writes DIR/nonstationary.csv (one row per policy, scenario, participant, seed and
day) and DIR/nonstationary_summary.csv (means over participants per scenario and
policy). EU-lambda (and EU-adapt, as its warm start) is tuned for the budget and EU-net
for net utility on each participant's calibration subjects, once per participant.
WD-minimax is tuned for the budget (its lambda is printed as "lambda_wd") and Quota
uses the net-tuned lambda of EU-net.

Scenarios S0-S4 change the user (receptivity and strain propensity). S5 is sensor drift:
the classifier's inputs are shifted day by day (build_inputs with delta=DRIFT_DELTA over
the full run), while the user is stationary. Its probabilities are built for every day
of the run, so the drift keeps growing for the whole run.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time

import pandas as pd

from calm.classifier import fit_loso
from calm.policies import PolicyConfig, make_policy
from calm.runner import main_job, subject_seed_keys
from calm.simulate import build_inputs, run_subject
from calm.tune import tune_eu_lambda, tune_eu_lambda_net

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCENARIOS = ["S0", "S1", "S2", "S3", "S4", "S5"]
POLICIES = ["EU-lambda", "EU-net", "EU-adapt", "CALM-nolearn", "CALM", "WD-minimax", "Quota",
            "CALM-nofloor", "CALM-noesc", "CALM-expcost", "CALM-static", "CALM-nocost"]
DRIFT_DELTA = 0.5      # S5: per-day sensor shift (see build_inputs)
SEEDS = (1, 2, 3)
STEP_DAY = 10          # day index at which the step scenarios switch on
LATE_DAYS = 5          # the last LATE_DAYS days form the late window
OVER_BUDGET = 1.1      # late budget-ratio threshold for the share summary


def build_scenarios(nd):
    """Scenario schedules over ``nd`` days: callables int(day), amb(day), kappa(day)."""
    def lin(a):
        return lambda d: a * d / (nd - 1)

    def step(a, d0=STEP_DAY):
        return lambda d: a if d >= d0 else 0.0

    zero = lambda d: 0.0
    one = lambda d: 1.0
    return {
        "S0": dict(int=zero, amb=zero, kappa=one),
        "S1": dict(int=lin(1.0), amb=lin(-2.5), kappa=one),
        "S2": dict(int=step(1.0), amb=step(-2.0), kappa=one),
        "S3": dict(int=zero, amb=zero, kappa=lambda d: 2.5 if d >= STEP_DAY else 1.0),
        "S4": dict(int=lin(-1.0), amb=lin(1.5), kappa=one),
        # S5 is sensor drift: the user is unchanged, only the classifier inputs drift.
        "S5": dict(int=zero, amb=zero, kappa=one),
    }


def _policy(name, cfg, job, lam_eu, lam_net, lam_wd):
    """Fresh policy object for one run (EU-net and Quota use the net-tuned lambda)."""
    if name in ("EU-net", "Quota"):
        return make_policy(name, cfg, job["s_cal"], lam=lam_net)
    if name in ("EU-lambda", "EU-adapt"):
        return make_policy(name, cfg, job["s_cal"], lam=lam_eu)
    if name == "WD-minimax":
        return make_policy(name, cfg, job["s_cal"], lam=lam_wd)
    return make_policy(name, cfg, job["s_cal"], s_cal_cls=job["s_cal_cls"])


def run_participant(args):
    """Tune on the calibration subjects, then run every (policy, scenario, seed)."""
    job, policies, scenarios, seeds, nd = args
    cfg = PolicyConfig()
    lam_eu = lam_net = lam_wd = None
    if any(p in ("EU-lambda", "EU-adapt") for p in policies):
        lam_eu = tune_eu_lambda(job["calib_inputs"], cfg=cfg, budget=cfg.B)[0]
    if "WD-minimax" in policies:
        lam_wd = tune_eu_lambda(job["calib_inputs"], cfg=cfg, budget=cfg.B,
                                policy="WD-minimax")[0]
    if "EU-net" in policies or "Quota" in policies:
        lam_net = tune_eu_lambda_net(job["calib_inputs"], cfg=cfg)
    scen_defs = build_scenarios(nd)
    rows = []
    for pol in policies:
        for sc in scenarios:
            inputs = job["drift_inputs"] if sc == "S5" else job["test_inputs"]
            for sd in seeds:
                policy = _policy(pol, cfg, job, lam_eu, lam_net, lam_wd)
                out, _ = run_subject(policy, inputs, sd, n_days=nd, scen=scen_defs[sc])
                rows += [{"policy": pol, "scen": sc, "subject": job["subject"],
                          "seed": sd, **r} for r in out]
    return rows, {"subject": job["subject"], "lambda_eu": lam_eu, "lambda_net": lam_net,
                  "lambda_wd": lam_wd}


def summarize(df, nd):
    """Per scenario and policy: means over participants of the per-participant averages."""
    keys = ["scen", "policy", "subject"]
    ps = df.groupby(keys).agg(value=("value", "mean"), net=("net", "mean"),
                              budget_ratio=("budget_ratio", "mean"),
                              strained_int=("strained_int", "mean"),
                              n_query=("n_query", "mean"))
    late = df[df["day"] >= nd - LATE_DAYS].groupby(keys).budget_ratio.mean()
    ps["late_budget_ratio"] = late
    out = ps.groupby(["scen", "policy"]).agg(
        value=("value", "mean"), net=("net", "mean"),
        budget_ratio=("budget_ratio", "mean"),
        late_budget_ratio=("late_budget_ratio", "mean"),
        strained_int=("strained_int", "mean"), n_query=("n_query", "mean"),
        share_late_over_1_1=("late_budget_ratio", lambda x: float((x > OVER_BUDGET).mean())))
    return out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(ROOT, "data/processed/office_wrist_features.csv"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge", action="store_true",
                    help="merge into the existing nonstationary.csv: rows of the (policy, "
                         "scenario, seed) combinations run here are replaced, all other "
                         "rows are kept as they are")
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(args.results, exist_ok=True)

    df = pd.read_csv(args.features)
    folds = fit_loso(df)
    jobs = [main_job(df, f, i) for i, f in enumerate(folds)]
    if "S5" in args.scenarios:
        keys = subject_seed_keys(df["subject"].unique())
        for job, f in zip(jobs, folds):
            job["drift_inputs"] = build_inputs(df, f, f.test, n_days=args.days,
                                               delta=DRIFT_DELTA, seed_id=keys[f.test])
    work = [(j, args.policies, args.scenarios, tuple(args.seeds), args.days) for j in jobs]

    rows, lams = [], []
    with mp.Pool(args.workers) as pool:
        for r, lam in pool.imap_unordered(run_participant, work):
            rows.extend(r)
            lams.append(lam)
            print(f"  subject {lam['subject']} done (lambda_eu={lam['lambda_eu']}, "
                  f"lambda_net={lam['lambda_net']}, lambda_wd={lam['lambda_wd']})", flush=True)

    keys = ["policy", "scen", "subject", "seed", "day"]
    daily = pd.DataFrame(rows)
    path = os.path.join(args.results, "nonstationary.csv")
    if args.merge:
        daily["subject"] = daily["subject"].astype(str)
        # round_trip parsing keeps every existing float bit-exact on rewrite.
        if not os.path.isfile(path):
            raise SystemExit(f"--merge: {path} does not exist; run without --merge first")
        old = pd.read_csv(path, dtype={"subject": str}, float_precision="round_trip")
        # Replace only the (policy, scenario, seed) combinations that were just run.
        rerun = (old["policy"].isin(args.policies) & old["scen"].isin(args.scenarios)
                 & old["seed"].isin(args.seeds))
        old = old[~rerun]
        daily = pd.concat([old, daily], ignore_index=True)
        # Same order as a fresh run: numeric subject ids sort as numbers (2 < 10).
        subj = pd.to_numeric(daily["subject"], errors="coerce")
        if subj.notna().all():
            daily = daily.assign(_subj=subj)
        else:
            daily = daily.assign(_subj=daily["subject"])
        daily = daily.sort_values(["policy", "scen", "_subj", "seed", "day"]).drop(columns="_subj")
    else:
        daily = daily.sort_values(keys)
    daily.to_csv(path, index=False)
    summary = summarize(daily, args.days)
    summary.to_csv(os.path.join(args.results, "nonstationary_summary.csv"), index=False)
    print(f"wrote nonstationary.csv ({len(daily)} rows) and nonstationary_summary.csv "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
