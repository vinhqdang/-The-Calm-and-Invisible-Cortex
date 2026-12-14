"""Simulator sensitivity analysis for CALM and the baselines (development datasets only).

Runs run_nonstationary.main once under one perturbation, selected with --condition:

  base         no change
  drift0.5     S1 uptake logit shifts (INT and AMB) scaled by 0.5
  drift1.5     S1 uptake logit shifts scaled by 1.5
  drift2.0     S1 uptake logit shifts scaled by 2.0
  cost-flat    true interruption costs C0[INT] = [1.0, 1.5, 3.0] (policies see the same)
  cost-steep   true interruption costs C0[INT] = [1.0, 3.0, 12.0] (policies see the same)
  mis-cost     policies believe C0[INT] = [1.0, 1.5, 3.0]; the true costs are unchanged
  mis-uptake   policies believe uptake logits shifted by +1.0; the true P0 is unchanged
  mis-strained policies believe C0[INT] = [1.0, 2.0, 3.0]; the true costs are unchanged
  mis-over     policies believe C0[INT] = [2.0, 4.0, 12.0]; the true costs are unchanged
  mis-scale    policies believe the whole C0 table multiplied by 0.5; the true costs are unchanged

Drift conditions run S1 by default; all others run S0 and S1. Other arguments are passed to
run_nonstationary.main (--features, --results, --days, --seeds, --policies, ...). Usage:

    python experiments/sensitivity.py --condition drift2.0 \
        --features data/processed/wesad_wrist_features.csv \
        --results results/sensitivity/wesad/drift2.0
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import calm.env as E  # noqa: E402
import calm.policies as P  # noqa: E402
import calm.simulate as S  # noqa: E402
import run_nonstationary as R  # noqa: E402

if "CALM-costlearn" not in R.POLICIES:
    R.POLICIES = R.POLICIES + ["CALM-costlearn"]

CONDITIONS = ("base", "drift0.5", "drift1.5", "drift2.0", "cost-flat", "cost-steep",
              "mis-cost", "mis-uptake", "mis-strained", "mis-over", "mis-scale")
DRIFT = {"drift0.5": 0.5, "drift1.5": 1.5, "drift2.0": 2.0}
TRUE_COSTS = {"cost-flat": [1.0, 1.5, 3.0], "cost-steep": [1.0, 3.0, 12.0]}
BELIEVED_COST = [1.0, 1.5, 3.0]
UPTAKE_BELIEF_SHIFT = 1.0
POLICIES = ["CALM", "EU-lambda", "EU-net", "EU-adapt", "WD-minimax", "Quota"]


def _scale_s1(f):
    """Wrap R.build_scenarios so that S1's INT and AMB uptake shifts are multiplied by f."""
    orig = R.build_scenarios

    def build(nd):
        sc = orig(nd)
        s1 = sc["S1"]
        sc["S1"] = dict(int=lambda d, g=s1["int"]: f * g(d),
                        amb=lambda d, g=s1["amb"]: f * g(d),
                        kappa=s1["kappa"])
        return sc

    return build


def apply(condition):
    """Patch the simulator or the policies' beliefs for one condition. Returns nothing."""
    if condition == "base":
        return
    if condition in DRIFT:
        R.build_scenarios = _scale_s1(DRIFT[condition])
    elif condition in TRUE_COSTS:
        # In place: calm.simulate and calm.policies hold the same array object.
        E.C0[0, :] = TRUE_COSTS[condition]
    elif condition == "mis-cost":
        Cb = E.C0.copy()
        Cb[0, :] = BELIEVED_COST
        P.C0 = Cb
    elif condition == "mis-uptake":
        P.P0 = E.sigmoid(E.logit(E.P0) + UPTAKE_BELIEF_SHIFT)
    elif condition == "mis-strained":
        Cb = E.C0.copy()
        Cb[0, :] = [1.0, 2.0, 3.0]
        P.C0 = Cb
    elif condition == "mis-over":
        Cb = E.C0.copy()
        Cb[0, :] = [2.0, 4.0, 12.0]
        P.C0 = Cb
    elif condition == "mis-scale":
        P.C0 = E.C0.copy() * 0.5
    else:
        raise ValueError(f"unknown condition {condition}")


def parse(argv):
    """Split --condition from the arguments passed through to run_nonstationary.main."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    args, rest = ap.parse_known_args(argv)
    rest = list(rest)
    if "--policies" not in rest:
        rest += ["--policies", *POLICIES]
    if "--scenarios" not in rest:
        rest += ["--scenarios", *(["S1"] if args.condition in DRIFT else ["S0", "S1"])]
    return args.condition, rest


if __name__ == "__main__":
    condition, rest = parse(sys.argv[1:])
    apply(condition)
    print(f"condition={condition} true_C0={S.C0.tolist()} believed_C0={P.C0.tolist()} "
          f"true_P0={S.P0.tolist()} believed_P0={P.P0.tolist()}", flush=True)
    R.main(rest)
