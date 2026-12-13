"""Per-step compute cost of CALM: time spent in act() and update() over full simulated days.

    python experiments/profile_step.py --features data/processed/wesad_wrist_features.csv
"""

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd

from calm.classifier import fit_loso
from calm.policies import PolicyConfig, make_policy
from calm.runner import main_job
from calm.simulate import run_subject

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(ROOT, "data/processed/wesad_wrist_features.csv"))
    ap.add_argument("--subjects", type=int, default=3)
    ap.add_argument("--days", type=int, default=5)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.features)
    folds = fit_loso(df)
    act_t, upd_t, steps, sizes = [], [], 0, []
    for i, f in enumerate(folds[: args.subjects]):
        job = main_job(df, f, i)
        pol = make_policy("CALM", PolicyConfig(), job["s_cal"], s_cal_cls=job["s_cal_cls"])
        a0, u0 = pol.act, pol.update

        def act(obs, a0=a0):
            t = time.perf_counter(); r = a0(obs); act_t.append(time.perf_counter() - t); return r

        def update(fb, u0=u0):
            t = time.perf_counter(); u0(fb); upd_t.append(time.perf_counter() - t)

        pol.act, pol.update = act, update
        run_subject(pol, job["test_inputs"], 1, n_days=args.days)
        state = {k: v for k, v in vars(pol).items() if k not in ("act", "update")}
        sizes.append(len(pickle.dumps(state)))
    a, u = np.array(act_t) * 1e6, np.array(upd_t) * 1e6
    print(f"steps {len(a)}  act mean {a.mean():.1f} us p99 {np.percentile(a, 99):.1f} us  "
          f"update mean {u.mean():.1f} us p99 {np.percentile(u, 99):.1f} us  "
          f"state {np.mean(sizes) / 1024:.1f} KiB (incl. calibration scores)")


if __name__ == "__main__":
    main()
