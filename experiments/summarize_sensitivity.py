"""Summarise the simulator sensitivity runs written by sensitivity.py.

For every dataset, condition and scenario it reports CALM's and each baseline's last-five-day
spend (relative to the budget) and CALM's net utility minus each baseline's (mean over
participants of per-participant means, with the two-sided Wilcoxon signed-rank p-value).
Writes results/sensitivity/summary.csv and prints a compact table. Usage:

    python experiments/summarize_sensitivity.py
"""

import os

import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(ROOT, "results", "sensitivity")
DATASETS = ["wesad", "wdd", "spd", "universe"]
CONDITIONS = ["base", "drift0.5", "drift1.5", "drift2.0", "cost-flat", "cost-steep",
              "mis-cost", "mis-uptake"]
BASELINES = ["EU-lambda", "EU-net", "EU-adapt", "WD-minimax", "Quota"]
LATE_DAYS = 5


def per_participant(df):
    nd = df["day"].max() + 1
    g = df.groupby(["scen", "policy", "subject"])
    ps = g.agg(net=("net", "mean"))
    ps["late"] = df[df["day"] >= nd - LATE_DAYS].groupby(["scen", "policy", "subject"]).budget_ratio.mean()
    return ps.reset_index()


def main():
    rows = []
    for ds in DATASETS:
        for cond in CONDITIONS:
            path = os.path.join(BASE, ds, cond, "nonstationary.csv")
            if not os.path.isfile(path):
                continue
            ps = per_participant(pd.read_csv(path))
            for sc, d in ps.groupby("scen"):
                w = d.pivot(index="subject", columns="policy")
                row = dict(dataset=ds, condition=cond, scen=sc,
                           calm_late=w["late"]["CALM"].mean(), calm_net=w["net"]["CALM"].mean())
                for b in BASELINES:
                    diff = w["net"]["CALM"] - w["net"][b]
                    row[f"late_{b}"] = w["late"][b].mean()
                    row[f"dnet_{b}"] = diff.mean()
                    row[f"p_{b}"] = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "summary.csv"), index=False)
    cols = ["dataset", "condition", "scen", "calm_late", "late_EU-lambda", "late_Quota"] + \
        [f"dnet_{b}" for b in BASELINES]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
