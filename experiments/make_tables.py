"""LaTeX tables (manuscript/tables/) and summary CSVs (results/).

Usage::

    python experiments/make_tables.py                 # dataset 1 (WESAD), results/
    python experiments/make_tables.py --dataset wdd   # dataset 2 (WDD), results/wdd/
    python experiments/make_tables.py --dataset spd   # dataset 3 (Stress-Predict), results/spd/
    python experiments/make_tables.py --dataset universe
    python experiments/make_tables.py --dataset office   # dataset 5 (office workload), results/office/
    python experiments/make_tables.py --nonstationary    # manuscript/tables/nonstationary.tex

The WDD run writes ``wdd_main_results.tex``, ``wdd_ablation.tex`` and
``wdd_classifier_loso.tex`` (labels tab:wdd_main, tab:wdd_ablation,
tab:wdd_classifier), ``results/wdd/summary_main.csv``, ``results/wdd/stats_main.csv``,
``results/wdd/summary_budget_ratio.csv`` and ``results/wdd/summary_robustness.csv``.
The other datasets write the same files with their own prefix and results directory.
``--nonstationary`` reads ``nonstationary_summary.csv`` from the results directory of
each dataset that has one (missing datasets are skipped).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript", "tables")

# Main tables: the baselines (EU-net and EU-adapt included), CALM and its no-learning
# version, and the oracle. CALM is the reference of every test.
MAIN_ORDER = ["Push", "Batch-60", "Gate", "EU-lambda", "EU-net", "EU-adapt", "DPP-plugin",
              "CALM-static", "CALM-marg", "CALM-nolearn", "CALM", "CALM-oracle"]
CALM_FAMILY = {"CALM", "CALM-noesc", "CALM-nofloor", "CALM-nolearn", "CALM-priorattr", "CALM-static", "CALM-marg", "CALM-uniformSR",
               "CALM-coldstart", "CALM-noH", "CALM-noAMB", "CALM-expcost", "CALM-maxcharge",
               "CALM-norecal", "CALM-oracle"}
ABLATION = ["CALM", "CALM-noesc", "CALM-nofloor", "CALM-nolearn", "CALM-priorattr", "CALM-maxcharge", "CALM-expcost", "CALM-norecal",
            "CALM-marg", "CALM-uniformSR", "CALM-coldstart", "CALM-noH", "CALM-noAMB", "CALM-static",
            "CALM-oracle", "DPP-plugin"]
NS_POLICIES = ["EU-lambda", "EU-net", "EU-adapt", "WD-minimax", "Quota", "CALM-nolearn",
               "CALM-nofloor", "CALM-noesc", "CALM"]
NS_SCENARIOS = ["S0", "S1", "S2", "S3", "S4", "S5"]
NS_SHARE_BUDGET = 1.05   # late-spend limit for the bold rule of the non-stationary table
MAIN_ORDER_WDD = MAIN_ORDER

DATASETS = {
    "wesad": dict(res=RES, prefix="", head="", main_order=MAIN_ORDER, compact_classifier=False,
                  labels=dict(main="tab:main", ablation="tab:ablation", classifier="tab:classifier")),
    "wdd": dict(res=os.path.join(RES, "wdd"), prefix="wdd_", head="Dataset 2 (WDD, {n} participants). ",
                main_order=MAIN_ORDER_WDD, compact_classifier=True,
                labels=dict(main="tab:wdd_main", ablation="tab:wdd_ablation", classifier="tab:wdd_classifier")),
    "spd": dict(res=os.path.join(RES, "spd"), prefix="spd_",
                head="Dataset 3 (Stress-Predict, {n} participants). ",
                main_order=MAIN_ORDER, compact_classifier=True,
                labels=dict(main="tab:spd_main", ablation="tab:spd_ablation", classifier="tab:spd_classifier")),
    "universe": dict(res=os.path.join(RES, "universe"), prefix="universe_",
                     head="Dataset 4 (UNIVERSE, {n} participants). ",
                     main_order=MAIN_ORDER, compact_classifier=True,
                     labels=dict(main="tab:uni_main", ablation="tab:uni_ablation",
                                 classifier="tab:uni_classifier")),
    "office": dict(res=os.path.join(RES, "office"), prefix="office_",
                   head="Dataset 5 (office workload, held out, {n} participants). ",
                   main_order=MAIN_ORDER, compact_classifier=True,
                   labels=dict(main="tab:of_main", ablation="tab:of_ablation",
                               classifier="tab:of_classifier")),
}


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


def write(path, name, text):
    if name.endswith(("main_results.tex", "ablation.tex")):
        # Wide tables: full text width, scaled to fit.
        text = text.replace("\\begin{table}[t]", "\\begin{table*}[t]").replace("\\end{table}", "\\end{table*}")
        text = text.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    with open(os.path.join(path, name), "w") as fh:
        fh.write(text)
    print("wrote", os.path.join("manuscript/tables", name))


def counts(main):
    return dict(n=main["subject"].nunique(), seeds=main["seed"].nunique(), days=main["day"].nunique())


def head(ds, c):
    return ds["head"].format(n=c["n"])


def summary_main(main, ds):
    cols = ["value", "cost", "cost_per_hour", "net", "budget_ok", "budget_ratio", "strained_int",
            "help_ratio", "coverage", "mean_gamma", "n_int", "n_amb", "n_query"]
    s = main.groupby("policy")[cols].mean().reindex(ds["main_order"])
    s.to_csv(os.path.join(ds["res"], "summary_main.csv"), float_format="%.4f")
    return s


def main_table(main, ds):
    c = counts(main)
    order = ds["main_order"]
    metrics = ["value", "cost_per_hour", "net", "strained_int", "budget_ok", "budget_ratio", "coverage", "cost"]
    ps = per_subject(main, metrics)
    calm_ps = ps[ps.policy == "CALM"].set_index("subject")
    rows, stat_rows = [], []
    pvals_net, pvals_cost = [], []
    others = [p for p in order if p != "CALM"]
    for p in others:
        q = ps[ps.policy == p].set_index("subject")
        common = calm_ps.index.intersection(q.index)
        pvals_net.append(wilcoxon_p(calm_ps.loc[common, "net"], q.loc[common, "net"]))
        pvals_cost.append(wilcoxon_p(calm_ps.loc[common, "cost"], q.loc[common, "cost"]))
    adj_net = holm(pvals_net)
    adj_cost = holm(pvals_cost)
    padj = {p: (adj_net[i], adj_cost[i], pvals_net[i], pvals_cost[i]) for i, p in enumerate(others)}
    for p in order:
        q = ps[ps.policy == p]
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
    pd.DataFrame(stat_rows).to_csv(os.path.join(ds["res"], "stats_main.csv"), index=False, float_format="%.4g")
    body = "\n".join(rows)
    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{{head(ds, c)}Main results: {c['n']} subjects $\\times$ {c['seeds']} seeds $\\times$ {c['days']} days. Entries are mean $\\pm$ sd across subjects of per-subject means. Value and net are per 8-hour day; cost per hour is the true attention cost (incl.\\ self-report cost). Days in budget = share of days with cost $\\le B T$; Spend$/B$ = attention spend relative to the budget, averaged within participant. Coverage is the empirical rate of $s_t\\in\\Gamma_t$ (conformal policies only). $p$: two-sided Wilcoxon signed-rank test of CALM against each policy over the {c['n']} subjects, Holm-corrected over the {len(others)} comparisons.}}
\\label{{{ds['labels']['main']}}}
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
    write(ds["res_tex"], ds["prefix"] + "main_results.tex", tex)


def classifier_table(ds):
    t = pd.read_csv(os.path.join(ds["res"], "classifier_loso.csv"), dtype={"test_subject": str})
    if ds["compact_classifier"]:
        # Compact one-row summary: mean +- sd over subjects.
        n = len(t)
        tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{{head(ds, {'n': n})}Leave-one-subject-out wrist-state classifier, summarised over {n} test subjects (mean $\\pm$ sd across subjects; three calibration and {n - 4} training subjects per fold). ECE uses 15 equal-width bins.}}
\\label{{{ds['labels']['classifier']}}}
\\begin{{tabular}}{{rrrr}}
\\toprule
Accuracy & Macro-F1 & ECE & Subjects \\\\
\\midrule
{fmt(t.accuracy.mean(), t.accuracy.std(ddof=1), 3)} & {fmt(t.macro_f1.mean(), t.macro_f1.std(ddof=1), 3)} & {fmt(t.ece.mean(), t.ece.std(ddof=1), 3)} & {n} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
        write(ds["res_tex"], ds["prefix"] + "classifier_loso.tex", tex)
        return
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
\\label{{{ds['labels']['classifier']}}}
\\begin{{tabular}}{{rrrrr}}
\\toprule
Test subject & Windows & Accuracy & Macro-F1 & ECE \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write(ds["res_tex"], ds["prefix"] + "classifier_loso.tex", tex)


def ablation_table(main, ds):
    c = counts(main)
    metrics = ["value", "cost_per_hour", "net", "strained_int", "budget_ratio", "coverage"]
    ps = per_subject(main[main.policy.isin(ABLATION)], metrics)
    calm = ps[ps.policy == "CALM"].set_index("subject")
    others = [p for p in ABLATION if p != "CALM"]
    raw = []
    for p in others:
        q = ps[ps.policy == p].set_index("subject")
        cidx = calm.index.intersection(q.index)
        raw.append(wilcoxon_p(calm.loc[cidx, "net"], q.loc[cidx, "net"]))
    adj = holm(raw)
    rows = []
    for p in ABLATION:
        q = ps[ps.policy == p]
        if p == "CALM":
            dnet, pa = "--", "--"
        else:
            i = others.index(p)
            cidx = calm.index.intersection(q.set_index("subject").index)
            dnet = fmt(float((calm.loc[cidx, "net"] - q.set_index("subject").loc[cidx, "net"]).mean()),
                       float((calm.loc[cidx, "net"] - q.set_index("subject").loc[cidx, "net"]).std(ddof=1)))
            pa = fmt_p(adj[i])
        cov = fmt(q["coverage"].mean(), q["coverage"].std(ddof=1), 3) if p in CALM_FAMILY else "--"
        rows.append(f"{tex_escape(p)} & {fmt(q['value'].mean(), q['value'].std(ddof=1))} & "
                    f"{fmt(q['cost_per_hour'].mean(), q['cost_per_hour'].std(ddof=1))} & "
                    f"{fmt(q['net'].mean(), q['net'].std(ddof=1))} & {dnet} & {pa} & "
                    f"{fmt(q['strained_int'].mean(), q['strained_int'].std(ddof=1))} & "
                    f"{fmt(q['budget_ratio'].mean(), q['budget_ratio'].std(ddof=1), 2)} & {cov} \\\\")
    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{{head(ds, c)}Ablations of CALM and the DPP-plugin baseline (same simulations as Table~\\ref{{{ds['labels']['main']}}}). $\\Delta$Net is CALM minus the variant, mean $\\pm$ sd across subjects; $p$ is the Holm-corrected Wilcoxon p-value over the {len(others)} comparisons with CALM. Spend$/B$ is the 5-day attention spend relative to the budget, averaged within participant.}}
\\label{{{ds['labels']['ablation']}}}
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
    write(ds["res_tex"], ds["prefix"] + "ablation.tex", tex)


def budget_ratio_sd(main, ds):
    """Per-subject sd of budget_ratio (sd across subjects of per-subject means)."""
    ps = per_subject(main, ["budget_ratio"])
    rows = []
    for p in ["CALM", "CALM-marg", "EU-lambda", "DPP-plugin", "CALM-expcost"]:
        q = ps[ps.policy == p]["budget_ratio"]
        if len(q) == 0:
            continue
        rows.append({"policy": p, "n_subjects": len(q), "budget_ratio_mean": q.mean(),
                     "budget_ratio_sd_across_subjects": q.std(ddof=1)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ds["res"], "summary_budget_ratio.csv"), index=False, float_format="%.4f")
    return out


def robustness_summary(ds):
    """Drift and receptivity: per-subject means, then mean/sd across subjects, plus Wilcoxon vs CALM."""
    rows = []
    specs = [("drift", "robustness_drift.csv", "delta"),
             ("receptivity", "robustness_receptivity.csv", None)]
    for exp, fname, key in specs:
        path = os.path.join(ds["res"], fname)
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path, dtype={"subject": str})
        settings = [(f"delta={d:g}", df[df[key] == d]) for d in sorted(df[key].unique())] if key \
            else [("d_int=0.1,d_amb=-0.25", df)]
        for setting, sub in settings:
            last_day = sub["day"].max()
            pols = list(dict.fromkeys(sub["policy"]))
            per = {}
            for pol in pols:
                q = sub[sub.policy == pol]
                ps_all = q.groupby("subject")[["budget_ratio", "value", "coverage", "net"]].mean()
                ps_last = q[q.day == last_day].groupby("subject")[["budget_ratio", "value", "coverage", "net"]].mean()
                per[pol] = (ps_all, ps_last)
            calm_all = per["CALM"][0] if "CALM" in per else None
            pvals = []
            comp = [p for p in pols if p != "CALM"]
            for p in comp:
                if calm_all is None:
                    pvals.append(np.nan)
                    continue
                cidx = calm_all.index.intersection(per[p][0].index)
                pvals.append(wilcoxon_p(calm_all.loc[cidx, "net"], per[p][0].loc[cidx, "net"]))
            adj = holm(pvals)
            padj = dict(zip(comp, adj))
            for pol in pols:
                ps_all, ps_last = per[pol]
                row = {"experiment": exp, "setting": setting, "policy": pol,
                       "n_subjects": len(ps_all), "n_days": int(sub["day"].nunique())}
                for m in ["budget_ratio", "value", "coverage", "net"]:
                    row[f"{m}_mean"] = ps_all[m].mean()
                    row[f"{m}_sd"] = ps_all[m].std(ddof=1)
                    row[f"{m}_lastday_mean"] = ps_last[m].mean()
                row["p_net_vs_CALM_holm"] = padj.get(pol, np.nan)
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ds["res"], "summary_robustness.csv"), index=False, float_format="%.4f")
    return out


STATE_COV_POLICIES = ["CALM-static", "CALM-marg", "CALM"]


def coverage_by_state_table(out_dir):
    """Per-state coverage, spend and strained interruptions on both datasets."""
    blocks = []
    for key, label in [("wesad", "WESAD"), ("wdd", "Dataset 2 (WDD)"),
                       ("spd", "Dataset 3 (S-P)"), ("universe", "Dataset 4 (UNIVERSE)"),
                       ("office", "Dataset 5 (office)")]:
        path = os.path.join(DATASETS[key]["res"], "main_daily.csv")
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path, dtype={"subject": str})
        if "coverage_strained" not in df.columns:
            continue
        df = df[df.policy.isin(STATE_COV_POLICIES)]
        m = ["coverage_calm", "coverage_engaged", "coverage_strained", "budget_ratio", "strained_int", "value"]
        ps = per_subject(df, m)
        rows = []
        for p in STATE_COV_POLICIES:
            q = ps[ps.policy == p]
            rows.append(f"& {tex_escape(p)} & " + " & ".join(
                fmt(q[c].mean(), q[c].std(ddof=1), 3 if c.startswith("coverage") else 2) for c in m) + " \\\\")
        n = df["subject"].nunique()
        blocks.append(f"\\multirow{{{len(rows)}}}{{*}}{{\\shortstack[l]{{{label}\\\\($n={n}$)}}}}\n" + "\n".join(rows))
    tex = f"""\\begin{{table*}}[t]
\\centering
\\caption{{Coverage of the prediction sets by true state, with the resulting spend and strained interruptions. CALM and CALM-static use class-conditional sets, which target $1-\\alpha=0.9$ within each state (CALM-static without recalibration); CALM-marg uses marginal sets, which target it over all steps. Mean $\\pm$ sd across participants of per-participant means over 5 seeds $\\times$ 5 days.}}
\\label{{tab:statecov}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{llrrrrrr}}
\\toprule
Data & Policy & Cov.\\ calm & Cov.\\ engaged & Cov.\\ strained & Spend$/B$ & Strained INT/day & Value/day \\\\
\\midrule
{(chr(10) + "\\midrule" + chr(10)).join(blocks)}
\\bottomrule
\\end{{tabular}}}}
\\end{{table*}}
"""
    write(out_dir, "state_coverage.tex", tex)


def nonstationary_table(out_dir):
    """Net per day / last-5-day spend (in units of B) for every scenario and dataset."""
    rows = []
    for key, label in [("wesad", "WESAD"), ("wdd", "Dataset 2 (WDD)"), ("spd", "Dataset 3 (S-P)"),
                       ("universe", "Dataset 4 (UNIVERSE)"), ("office", "Dataset 5 (office)")]:
        path = os.path.join(DATASETS[key]["res"], "nonstationary_summary.csv")
        if not os.path.isfile(path):
            continue
        s = pd.read_csv(path)
        scen_rows = []
        for sc in NS_SCENARIOS:
            sub = s[(s.scen == sc) & s.policy.isin(NS_POLICIES)]
            if sub.empty:
                continue
            ok = sub[sub.late_budget_ratio <= NS_SHARE_BUDGET]
            best = ok.loc[ok.net.idxmax(), "policy"] if len(ok) else None
            cells = []
            for p in NS_POLICIES:
                r = sub[sub.policy == p]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                txt = f"{r.net:.1f} / {r.late_budget_ratio:.2f}"
                cells.append(f"\\textbf{{{txt}}}" if p == best else txt)
            scen_rows.append((sc, cells))
        if not scen_rows:
            continue
        for i, (sc, cells) in enumerate(scen_rows):
            lead = (f"\\multirow{{{len(scen_rows)}}}{{*}}{{{label}}}" if i == 0 else "")
            rows.append(f"{lead} & {sc} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()
    if not rows:
        print("no nonstationary_summary.csv found; nothing written")
        return
    body = "\n".join(rows)
    tex = f"""\\begin{{table*}}[t]
\\centering
\\caption{{Non-stationary scenarios (20 days, mean over participants and seeds). Each cell is net utility per day / spend in the last 5 days relative to the budget ($B$). S0 is stationary; S1 gradual receptivity drift; S2 abrupt receptivity change at day 11; S3 workload shift (strain propensity $\\times 2.5$) at day 11; S4 reverse receptivity drift; S5 sensor drift (the classifier inputs drift each day, the user is unchanged). WD-minimax is the prediction-set minimax rule of \\cite{{wang2026}} and Quota the hard-budget rule of \\cite{{zhang2026ask}}, both adapted to this task. Bold marks the highest net utility among the policies whose last-5-day spend is at most {NS_SHARE_BUDGET:g}$B$; no cell is bold when no policy meets this limit.}}
\\label{{tab:nonstationary}}
\\small
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{llrrrrrrrrr}}
\\toprule
Data & Scenario & EU-lambda & EU-net & EU-adapt & WD-minimax & Quota & CALM-nolearn & CALM-nofloor & CALM-noesc & CALM \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}}}
\\end{{table*}}
"""
    write(out_dir, "nonstationary.tex", tex)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="wesad")
    ap.add_argument("--res", default=None, help="results directory (default: per dataset)")
    ap.add_argument("--out", default=OUT, help="LaTeX table directory")
    ap.add_argument("--nonstationary", action="store_true",
                    help="write nonstationary.tex from every dataset's nonstationary_summary.csv")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.nonstationary:
        nonstationary_table(args.out)
        return 0
    ds = dict(DATASETS[args.dataset])
    ds["res"] = args.res or ds["res"]
    ds["res_tex"] = args.out
    main_df = pd.read_csv(os.path.join(ds["res"], "main_daily.csv"), dtype={"subject": str}
                          if args.dataset != "wesad" else None)
    summary = summary_main(main_df, ds)
    main_table(main_df, ds)
    classifier_table(ds)
    ablation_table(main_df, ds)
    print(summary.round(3).to_string())
    coverage_by_state_table(args.out)
    if args.dataset != "wesad":
        print("\nPer-subject sd of budget_ratio:")
        print(budget_ratio_sd(main_df, ds).round(3).to_string(index=False))
        print("\nRobustness summary (wrote summary_robustness.csv):")
        print(robustness_summary(ds).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
