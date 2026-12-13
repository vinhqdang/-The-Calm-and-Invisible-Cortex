"""Selection check for CALM's self-report rate (development datasets only).

Runs CALM with the base self-report rate set to 0.01 times 1, 1/2, 1/4 and 1/10 (policies
CALM-r0.01, CALM-r0.005, CALM-r0.0025, CALM-r0.001) together with Quota, EU-net and
CALM-static, for seed 1 in scenarios S0, S1 and S5, and writes nonstationary.csv and
nonstationary_summary.csv to --results. Usage:

    python experiments/select_report_rate.py --features data/processed/spd_wrist_features.csv \
        --results results/rate_selection/spd
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_nonstationary as R  # noqa: E402
from calm.policies import CALMPolicy  # noqa: E402

RATES = {"CALM-r0.01": 0.01, "CALM-r0.005": 0.005, "CALM-r0.0025": 0.0025, "CALM-r0.001": 0.001}
_orig = R._policy


def _policy(name, cfg, job, lam_eu, lam_net, lam_wd):
    if name in RATES:
        return CALMPolicy(cfg, name, job["s_cal"], s_cal_cls=job["s_cal_cls"], learn=True,
                          price_floor=True, escalation=True, report_rate=RATES[name])
    return _orig(name, cfg, job, lam_eu, lam_net, lam_wd)


R._policy = _policy
R.POLICIES = R.POLICIES + list(RATES)

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--policies" not in argv:
        argv += ["--policies", "Quota", "EU-net", "CALM-static", *RATES]
    if "--seeds" not in argv:
        argv += ["--seeds", "1"]
    if "--scenarios" not in argv:
        argv += ["--scenarios", "S0", "S1", "S5"]
    R.main(argv)
