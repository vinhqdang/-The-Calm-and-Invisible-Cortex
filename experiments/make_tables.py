"""LaTeX tables (manuscript/tables/) and summary CSVs (results/)."""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript", "tables")

MAIN_ORDER = ["Push", "Batch-60", "Gate", "EU-lambda", "DPP-plugin", "CALM-static", "CALM",
              "CALM-noH", "CALM-noAMB", "CALM-nolearn", "CALM-oracle"]
CALM_FAMILY = {"CALM", "CALM-static", "CALM-noH", "CALM-noAMB", "CALM-nolearn", "CALM-expcost", "CALM-oracle"}
ABLATION = ["CALM", "CALM-expcost", "CALM-noH", "CALM-noAMB", "CALM-nolearn", "CALM-static", "CALM-oracle", "DPP-plugin"]


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        out[idx] = min(running, 1.0)
    return out


def wilcoxon_p(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.allclose(d, 0):
        return np.nan
    try:
        return float(stats.wilcoxon(x, y).pvalue)
    except ValueError:
        return np.nan


def per_subject(df, metrics):
    """Mean over seeds and days for every (policy, subject)."""
    return df.groupby(["policy", "subject"])[metrics].mean().reset_index()


def fmt(m, s, digits=2):
    if np.isnan(m):
        return "--"
    return f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tex_escape(s):
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def write(name, text):
    if name in ("main_results.tex", "ablation.tex"):
        # Wide tables: full text width, scaled to fit.
        text = text.replace("\\begin{table}[t]", "\\begin{table*}[t]").replace("\\end{table}", "\\end{table*}")
        text = text.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)
    print("wrote", os.path.join("manuscript/tables", name))


def summary_main(main):
    cols = ["value", "cost", "cost_per_hour", "net", "budget_ok", "budget_ratio", "strained_int",
            "help_ratio", "coverage", "mean_gamma", "n_int", "n_amb", "n_query"]
    s = main.groupby("policy")[cols].mean().reindex(MAIN_ORDER)
    s.to_csv(os.path.join(RES, "summary_main.csv"), float_format="%.4f")
    return s


def main_table(main):
    metrics = ["value", "cost_per_hour", "net", "strained_int", "budget_ok", "budget_ratio", "coverage", "cost"]
    ps = per_subject(main, metrics)
    calm_ps = ps[ps.policy == "CALM"].set_index("subject")
    rows, stat_rows = [], []
    pvals_net, pvals_cost = [], []
    others = [p for p in MAIN_ORDER if p != "CALM"]
    for p in others:
        q = ps[ps.policy == p].set_index("subject")
        common = calm_ps.index.intersection(q.index)
        pvals_net.append(wilcoxon_p(calm_ps.loc[common, "net"], q.loc[common, "net"]))
        pvals_cost.append(wilcoxon_p(calm_ps.loc[common, "cost"], q.loc[common, "cost"]))
    adj_net = holm(pvals_net)
    adj_cost = holm(pvals_cost)
    padj = {p: (adj_net[i], adj_cost[i], pvals_net[i], pvals_cost[i]) for i, p in enumerate(others)}
    for p in MAIN_ORDER:
        q = ps[ps.policy == p]
        cov = q["coverage"] if p in CALM_FAMILY or p == "DPP-plugin" else None
        cov_txt = "--"
        if p in CALM_FAMILY:
            cov_txt = fmt(q["coverage"].mean(), q["coverage"].std(ddof=1), 3)
        pn, pc = ("--", "--")
        if p != "CALM":
            pn, pc = fmt_p(padj[p][0]), fmt_p(padj[p][1])
        stat_rows.append({"policy": p, "p_net_holm": padj.get(p, (np.nan,))[0] if p != "CALM" else np.nan,
                          "p_cost_holm": padj.get(p, (np.nan, np.nan))[1] if p != "CALM" else np.nan,
                          "p_net_raw": padj.get(p, (np.nan,) * 4)[2] if p != "CALM" else np.nan,
                          "p_cost_raw": padj.get(p, (np.nan,) * 4)[3] if p != "CALM" else np.nan})
        rows.append(
            f"{tex_escape(p)} & {fmt(q['value'].mean(), q['value'].std(ddof=1))} & "
            f"{fmt(q['cost_per_hour'].mean(), q['cost_per_hour'].std(ddof=1))} & "
            f"{fmt(q['net'].mean(), q['net'].std(ddof=1))} & "
            f"{fmt(q['strained_int'].mean(), q['strained_int'].std(ddof=1))} & "
            f"{fmt(100 * q['budget_ok'].mean(), 100 * q['budget_ok'].std(ddof=1), 0)} & "
            f"{fmt(q['budget_ratio'].mean(), q['budget_ratio'].std(ddof=1), 2)} & {cov_txt} & "
            f"{pn} & {pc} \\\\")
    pd.DataFrame(stat_rows).to_csv(os.path.join(RES, "stats_main.csv"), index=False, float_format="%.4g")
    body = "\n".join(rows)
    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Main results: 15 subjects $\\times$ 5 seeds $\\times$ 5 days. Entries are mean $\\pm$ sd across subjects of per-subject means. Value and net are per 8-hour day; cost per hour is the true attention cost (incl.\\ self-report cost). Days in budget = share of days with cost $\\le B T$; Spend$/B$ = attention spend relative to the budget, averaged within participant. Coverage is the empirical rate of $s_t\\in\\Gamma_t$ (conformal policies only). $p$: two-sided Wilcoxon signed-rank test of CALM against each policy over the 15 subjects, Holm-corrected over the 10 comparisons.}}
\\label{{tab:main}}
\\small
\\begin{{tabular}}{{lrrrrrrrrr}}
\\toprule
Policy & Value/day & Cost/h & Net/day & Strained INT/day & Days in budget (\\%) & Spend$/B$ & Coverage & $p_{{\\mathrm{{net}}}}$ & $p_{{\\mathrm{{cost}}}}$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("main_results.tex", tex)


def classifier_table():
    t = pd.read_csv(os.path.join(RES, "classifier_loso.csv"))
    rows = []
    for _, r in t.iterrows():
        rows.append(f"{int(r.test_subject)} & {int(r.n_windows)} & {r.accuracy:.3f} & {r.macro_f1:.3f} & {r.ece:.3f} \\\\")
    rows.append("\\midrule")
    rows.append(f"Mean $\\pm$ sd & & {fmt(t.accuracy.mean(), t.accuracy.std(ddof=1), 3)} & "
                f"{fmt(t.macro_f1.mean(), t.macro_f1.std(ddof=1), 3)} & "
                f"{fmt(t.ece.mean(), t.ece.std(ddof=1), 3)} \\\\")
    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Leave-one-subject-out wrist-state classifier (test subject's windows; three calibration subjects and eleven training subjects per fold). ECE uses 15 equal-width bins.}}
\\label{{tab:classifier}}
\\begin{{tabular}}{{rrrrr}}
\\toprule
Test subject & Windows & Accuracy & Macro-F1 & ECE \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("classifier_loso.tex", tex)


def ablation_table(main):
    metrics = ["value", "cost_per_hour", "net", "strained_int", "budget_ratio", "coverage"]
    ps = per_subject(main[main.policy.isin(ABLATION)], metrics)
    calm = ps[ps.policy == "CALM"].set_index("subject")
    others = [p for p in ABLATION if p != "CALM"]
    raw = []
    for p in others:
        q = ps[ps.policy == p].set_index("subject")
        c = calm.index.intersection(q.index)
        raw.append(wilcoxon_p(calm.loc[c, "net"], q.loc[c, "net"]))
    adj = holm(raw)
    rows = []
    for p in ABLATION:
        q = ps[ps.policy == p]
        if p == "CALM":
            dnet, pa = "--", "--"
        else:
            i = others.index(p)
            c = calm.index.intersection(q.set_index("subject").index)
            dnet = fmt(float((calm.loc[c, "net"] - q.set_index("subject").loc[c, "net"]).mean()),
                       float((calm.loc[c, "net"] - q.set_index("subject").loc[c, "net"]).std(ddof=1)))
            pa = fmt_p(adj[i])
        cov = fmt(q["coverage"].mean(), q["coverage"].std(ddof=1), 3) if p in CALM_FAMILY else "--"
        rows.append(f"{tex_escape(p)} & {fmt(q['value'].mean(), q['value'].std(ddof=1))} & "
                    f"{fmt(q['cost_per_hour'].mean(), q['cost_per_hour'].std(ddof=1))} & "
                    f"{fmt(q['net'].mean(), q['net'].std(ddof=1))} & {dnet} & {pa} & "
                    f"{fmt(q['strained_int'].mean(), q['strained_int'].std(ddof=1))} & "
                    f"{fmt(q['budget_ratio'].mean(), q['budget_ratio'].std(ddof=1), 2)} & {cov} \\\\")
    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Ablations of CALM and the DPP-plugin baseline (same simulations as Table~\\ref{{tab:main}}). $\\Delta$Net is CALM minus the variant, mean $\\pm$ sd across subjects; $p$ is the Holm-corrected Wilcoxon p-value over the seven comparisons with CALM. Spend$/B$ is the 5-day attention spend relative to the budget, averaged within participant.}}
\\label{{tab:ablation}}
\\small
\\begin{{tabular}}{{lrrrrrrrr}}
\\toprule
Variant & Value/day & Cost/h & Net/day & $\\Delta$Net & $p$ & Strained INT/day & Spend$/B$ & Coverage \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("ablation.tex", tex)


def main():
    os.makedirs(OUT, exist_ok=True)
    main_df = pd.read_csv(os.path.join(RES, "main_daily.csv"))
    summary = summary_main(main_df)
    main_table(main_df)
    classifier_table()
    ablation_table(main_df)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
