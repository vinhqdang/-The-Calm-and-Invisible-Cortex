"""EU-lambda tuning on calibration subjects (spec section 6)."""

import numpy as np

from calm.policies import PolicyConfig, make_policy
from calm.simulate import run_subject

LAM_GRID = np.geomspace(0.05, 20, 25)
TUNE_SEEDS = (1000, 1001)


def tune_eu_lambda(calib_inputs, cfg=None, budget=0.06, n_days=5, seeds=TUNE_SEEDS,
                   grid=LAM_GRID, policy="EU-lambda"):
    """Pick the smallest lambda whose mean true cost per step is <= budget.

    ``calib_inputs`` are the SubjectInputs of the three calibration subjects
    of the test subject (their probabilities come from the test subject's
    fold model, so the tuning set never overlaps the model's training data).
    ``policy`` names the lambda-indexed rule to tune (default "EU-lambda").
    If no grid point meets the budget the largest lambda is returned.
    Returns (lambda, table) where table lists mean cost per step per lambda.
    """
    cfg = cfg or PolicyConfig(B=budget)
    T = 960
    means = []
    for lam in grid:
        costs = []
        for inp in calib_inputs:
            for seed in seeds:
                pol = make_policy(policy, cfg, inp.s_cal, lam=float(lam))
                rows, _ = run_subject(pol, inp, seed, n_days=n_days)
                costs.extend(r["cost"] / T for r in rows)
        means.append(float(np.mean(costs)))
    means = np.asarray(means)
    ok = np.flatnonzero(means <= budget)
    idx = int(ok[0]) if len(ok) else len(grid) - 1
    table = [{"lambda": float(l), "mean_cost_per_step": m} for l, m in zip(grid, means)]
    return float(grid[idx]), table


def tune_eu_lambda_net(calib_inputs, cfg=None, n_days=5, seeds=TUNE_SEEDS, grid=LAM_GRID,
                       policy="EU-lambda"):
    """Pick the lambda that maximises the mean net utility (value - cost) on the
    calibration subjects, over the same grid and seeds as ``tune_eu_lambda``.

    Ties go to the first (smallest) grid point. Returns the chosen lambda.
    """
    cfg = cfg or PolicyConfig()
    best, best_lam = -1e9, None
    for lam in grid:
        nets = []
        for inp in calib_inputs:
            for seed in seeds:
                pol = make_policy(policy, cfg, inp.s_cal, lam=float(lam))
                rows, _ = run_subject(pol, inp, seed, n_days=n_days)
                nets.extend(r["net"] for r in rows)
        if np.mean(nets) > best:
            best, best_lam = np.mean(nets), float(lam)
    return best_lam
