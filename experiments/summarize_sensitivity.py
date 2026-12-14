"""Summarise the simulator sensitivity runs written by sensitivity.py.

For every dataset, condition and scenario it reports CALM's and each baseline's last-five-day
spend (relative to the budget) and CALM's net utility minus each baseline's (mean over
participants of per-participant means, with the two-sided Wilcoxon signed-rank p-value).
Holm's correction is applied within each dataset over all comparisons of CALM with a
baseline. Writes results/sensitivity/summary.csv and manuscript/tables/sensitivity.tex and
prints a compact table. Usage:

    python experiments/summarize_sensitivity.py
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(ROOT, "results", "sensitivity")
DATASETS = ["wesad", "wdd", "spd", "universe"]
CONDITIONS = ["base", "drift0.5", "drift1.5", "drift2.0", "cost-flat", "cost-steep",
              "mis-cost", "mis-uptake", "mis-strained", "mis-over", "mis-scale"]
BASELINES = ["EU-lambda", "EU-net", "EU-adapt", "WD-minimax", "Quota"]
LATE_DAYS = 5


def per_participant(df):
    nd = df["day"].max() + 1
    g = df.groupby(["scen", "policy", "subject"])
    ps = g.agg(net=("net", "mean"))
    ps["late"] = df[df["day"] >= nd - LATE_DAYS].groupby(["scen", "policy", "subject"]).budget_ratio.mean()
    return ps.reset_index()


def holm(p):
    """Holm-adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


NAMES = {"wesad": "WESAD", "wdd": "WDD", "spd": "Stress-Predict", "universe": "UNIVERSE"}
COND = {"base": "base", "drift0.5": "drift $\\times0.5$", "drift1.5": "drift $\\times1.5$",
        "drift2.0": "drift $\\times2$", "cost-flat": "flat costs", "cost-steep": "steep costs",
        "mis-cost": "misspec.\\ costs", "mis-uptake": "misspec.\\ uptake",
        "mis-strained": "misspec.\\ strained", "mis-over": "overest.\\ costs",
        "mis-scale": "misspec.\\ scale"}


def write_latex(out):
    """Appendix table: late spend and CALM-minus-baseline net utility per condition."""
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Sensitivity to the simulator (20-day runs, seeds 1--3). Spend is the "
             r"last-five-day spend relative to the budget; $\Delta$ is CALM's net utility per day minus "
             r"the baseline's, mean over participants. Values marked $^{\circ}$ are not significant "
             r"(Holm-corrected Wilcoxon $p\ge0.05$ within the dataset). Drift scales the S1 shifts; flat "
             r"and steep costs set the true and believed interruption costs to $(1,1.5,3)$ and "
             r"$(1,3,12)$; misspecified costs make every policy believe $(1,1.5,3)$ while the truth "
             r"stays $(1,2,6)$; misspecified uptake shifts the believed uptake logits by $+1$.}",
             r"\label{tab:sensitivity}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lllrrrrrrr}", r"\toprule",
             r"Data & Condition & Sc. & \multicolumn{2}{c}{Spend$/B$} & "
             r"\multicolumn{5}{c}{$\Delta$Net, CALM minus} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-10}",
             r" & & & CALM & EU-$\lambda$ & EU-$\lambda$ & EU-net & EU-adapt & WD-minimax & Quota \\",
             r"\midrule"]
    for k, ds in enumerate(DATASETS):
        d = out[out.dataset == ds]
        if d.empty:
            continue
        if k and lines[-1] != r"\midrule":
            lines.append(r"\midrule")
        first = True
        for cond in CONDITIONS:
            for _, r in d[d.condition == cond].sort_values("scen").iterrows():
                cells = []
                for b in BASELINES:
                    v = f"{r[f'dnet_{b}']:+.1f}".replace("-", "$-$")
                    if r[f"holm_{b}"] >= 0.05:
                        v += "$^{\\circ}$"
                    cells.append(v)
                lines.append(" & ".join([NAMES[ds] if first else "", COND[cond], r.scen,
                                         f"{r.calm_late:.2f}", f"{r['late_EU-lambda']:.2f}", *cells])
                             + r" \\")
                first = False
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    path = os.path.join(ROOT, "manuscript", "tables", "sensitivity.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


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
    for ds, idx in out.groupby("dataset").groups.items():
        pc = [f"p_{b}" for b in BASELINES]
        flat = out.loc[idx, pc].to_numpy().ravel()
        out.loc[idx, [f"holm_{b}" for b in BASELINES]] = holm(flat).reshape(len(idx), -1)
    out.to_csv(os.path.join(BASE, "summary.csv"), index=False)
    write_latex(out)
    cols = ["dataset", "condition", "scen", "calm_late", "late_EU-lambda", "late_Quota"] + \
        [f"dnet_{b}" for b in BASELINES]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
