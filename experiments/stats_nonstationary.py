"""Paired tests of CALM against the baselines in a non-stationary run.

Usage::

    python experiments/stats_nonstationary.py --results DIR

Reads DIR/nonstationary.csv (written by run_nonstationary.py) and writes
DIR/nonstationary_stats.csv. For every scenario and every baseline in EU-lambda,
EU-net, EU-adapt, WD-minimax, Quota, CALM-nolearn, CALM-nofloor, CALM-noesc and CALM-nocost,
it compares CALM with the baseline over the participants on two outcomes: the net utility per day over the whole run, and the
budget ratio (spend / B) over the last 5 days. Each participant enters with the mean over
seeds and days. The two-sided Wilcoxon signed-rank p-value is raw; the Holm correction
runs over all (scenario x baseline x outcome) tests in the file. ``n_favour_calm`` counts
participants where CALM has higher net, or lower late spend.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import holm, wilcoxon_p  # noqa: E402

BASELINES = ["EU-lambda", "EU-net", "EU-adapt", "WD-minimax", "Quota", "CALM-nolearn",
             "CALM-nofloor", "CALM-noesc", "CALM-nocost"]
LATE_DAYS = 5


def compare(df):
    nd = int(df["day"].max()) + 1
    keys = ["scen", "policy", "subject"]
    per = df.groupby(keys).agg(net=("net", "mean"))
    per["late_budget_ratio"] = df[df["day"] >= nd - LATE_DAYS].groupby(keys).budget_ratio.mean()
    rows = []
    for sc in sorted(per.index.get_level_values("scen").unique()):
        for base in BASELINES:
            if base not in set(per.index.get_level_values("policy")):
                continue
            for outcome, col, favour in [("net", "net", "gt"), ("late_budget_ratio", "late_budget_ratio", "lt")]:
                c = per.loc[(sc, "CALM")][col]
                b = per.loc[(sc, base)][col]
                common = c.index.intersection(b.index)
                x, y = c.loc[common], b.loc[common]
                wins = int((x > y).sum()) if favour == "gt" else int((x < y).sum())
                rows.append({"scenario": sc, "baseline": base, "outcome": outcome,
                             "n_participants": len(common), "calm_mean": x.mean(),
                             "baseline_mean": y.mean(), "diff_calm_minus_baseline": (x - y).mean(),
                             "p_raw": wilcoxon_p(x, y), "n_favour_calm": wins})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_raw"].to_numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="directory with nonstationary.csv")
    args = ap.parse_args(argv)
    df = pd.read_csv(os.path.join(args.results, "nonstationary.csv"), dtype={"subject": str})
    out = compare(df)
    path = os.path.join(args.results, "nonstationary_stats.csv")
    out.to_csv(path, index=False, float_format="%.4g")
    print(out.round(3).to_string(index=False))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
