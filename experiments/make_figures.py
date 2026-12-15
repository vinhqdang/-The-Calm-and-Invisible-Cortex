"""Figures (PDF) for the manuscript, written to manuscript/figures/.

Usage::

    python experiments/make_figures.py                 # dataset 1 (WESAD)
    python experiments/make_figures.py --dataset wdd   # dataset 2: wdd_drift_robustness.pdf,
                                                       #            wdd_receptivity_drift.pdf
    python experiments/make_figures.py --dataset spd   # dataset 3: spd_drift_robustness.pdf,
    python experiments/make_figures.py --dataset universe   # dataset 4: universe_*.pdf
    python experiments/make_figures.py --dataset office     # dataset 5: office_*.pdf

The default run also writes the Pareto and rate figures with dataset 5 as a fifth panel
when results/office exists, and manuscript/figures/nonstationary_spend.pdf and
nonstationary_value.pdf (scenario S1) from every results directory that has
nonstationary.csv.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript", "figures")

# Okabe-Ito colour-blind-safe palette.
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000",
      "grey": "#7F7F7F"}
PAL = [OI["blue"], OI["orange"], OI["green"], OI["red"], OI["purple"], OI["sky"]]
YMAX_DRIFT = 16
BUDGET_PER_HOUR = 0.06 * 960 / 8.0   # B * T per 8-hour day = 7.2 cost units per hour

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
    "savefig.bbox": "tight",
})


def mean_se(df, group, col):
    """Mean and 95% half-width across subjects of per-subject means."""
    per_subj = df.groupby(group + ["subject"])[col].mean().reset_index()
    g = per_subj.groupby(group)[col]
    m = g.mean()
    hw = 1.96 * g.std(ddof=1) / np.sqrt(g.count())
    return m, hw.fillna(0.0)


def _pareto_panel(ax, pareto, main, title):
    styles = {"CALM": (OI["blue"], "o", "CALM (V)"), "DPP-plugin": (OI["orange"], "s", "DPP-plugin (V)"),
              "EU-lambda": (OI["green"], "^", "EU-lambda ($\\lambda$)"), "Batch": (OI["purple"], "D", "Batch-K (K)")}
    for fam, (c, mk, lab) in styles.items():
        d = pareto[pareto["family"] == fam]
        g = d.groupby("param_value").agg(cost=("cost_per_hour", "mean"), value=("value_per_hour", "mean"))
        g = g.sort_values("cost")
        ax.plot(g["cost"], g["value"], marker=mk, color=c, lw=1.2, ms=4, label=lab)
        for v, row in g.iterrows():
            ax.annotate(f"{v:g}", (row["cost"], row["value"]), textcoords="offset points",
                        xytext=(3, 3), fontsize=6, color=c)
    for name, mk in [("CALM", "*"), ("EU-lambda", "*"), ("Gate", "P"), ("Push", "X")]:
        r = main[main["policy"] == name]
        if len(r):
            ax.scatter(r["cost_per_hour"].mean(), r["value_per_hour"].mean(), marker=mk, s=40,
                       color="black", zorder=5)
            ax.annotate(name, (r["cost_per_hour"].mean(), r["value_per_hour"].mean()),
                        textcoords="offset points", xytext=(4, -8), fontsize=7)
    ax.axvline(BUDGET_PER_HOUR, ls="--", color=OI["grey"], lw=1)
    ax.set_xlim(0, 22)
    ax.set_ylim(10, 19.5)
    ax.set_title(title)
    ax.set_xlabel("attention cost per hour (budget 7.2)")


def fig_pareto(panels):
    # 1 to 3 panels in one row, 4 in 2x2, 5 or 6 in 2x3 (unused axes are hidden).
    ncol = {4: 2}.get(len(panels), min(len(panels), 3))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 3.0 * nrow), sharey=True)
    flat = np.atleast_1d(axes).ravel()
    for ax, (pareto, main, title) in zip(flat, panels):
        _pareto_panel(ax, pareto, main, title)
    for ax in np.atleast_2d(axes)[:, 0]:
        ax.set_ylabel("delivered value per hour")
    # The legend goes in the first free axis (or the last panel if the grid is full).
    if len(panels) < flat.size:
        legend_ax = flat[len(panels)]
        for ax in flat[len(panels):]:
            ax.axis("off")
        handles, labels = flat[0].get_legend_handles_labels()
        legend_ax.legend(handles, labels, frameon=False, loc="center", fontsize=7)
    else:
        flat[-1].legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pareto.pdf"))
    plt.close(fig)


def fig_rate(panels):
    fig, axes = plt.subplots(len(panels), 2, figsize=(7.2, 2.6 * len(panels)), squeeze=False)
    for row, (lbl, alp, title) in enumerate(panels):
        for col, d in enumerate([lbl, alp]):
            ax = axes[row, col]
            m, hw = mean_se(d, ["param_value"], "coverage")
            ax.errorbar(m.index, m.values, yerr=hw.values, marker="o", color=OI["blue"], capsize=2,
                        label="coverage")
            ms_, hs_ = mean_se(d, ["param_value"], "coverage_strained")
            ax.errorbar(ms_.index, ms_.values, yerr=hs_.values, marker="v", color=OI["sky"], capsize=2,
                        label="coverage (strained)")
            if col == 1:
                ax.plot(m.index, 1 - m.index, ls="--", color=OI["grey"], label="$1-\\alpha$")
                ax.set_xlabel("target miscoverage $\\alpha$")
            else:
                ax.axhline(0.9, ls="--", color=OI["grey"], label="$1-\\alpha = 0.9$")
                ax.set_xlabel("self-report rate $r$ (per step)")
                ax.set_xscale("log")
                ax.set_xticks([0.0025, 0.005, 0.01, 0.02, 0.05, 0.1])
                ax.set_xticklabels(["0.0025", "0.005", "0.01", "0.02", "0.05", "0.1"])
            ax.set_ylabel("coverage of $\\Gamma_t$")
            ax.set_ylim(0.5, 1.02)
            ax.set_title(title, fontsize=8)
            ax2 = ax.twinx()
            mb, hb = mean_se(d, ["param_value"], "budget_ratio")
            ax2.errorbar(mb.index, mb.values, yerr=hb.values, marker="s", color=OI["red"], capsize=2,
                         ls=":", label="cost / budget")
            ax2.axhline(1.0, color=OI["red"], lw=0.6, alpha=0.5)
            ax2.set_ylim(0.6, 1.9)
            ax2.set_ylabel("cost / budget ($B T$)")
            ax2.spines["top"].set_visible(False)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            if row == 0 and col == 0:
                ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "coverage_budget_label_rate.pdf"))
    plt.close(fig)


def fig_drift(drift, name="drift_robustness.pdf"):
    deltas = sorted(drift["delta"].unique())
    # Gate (~37/h) is off-scale and is left out.
    pols = ["CALM", "CALM-nolearn", "CALM-marg", "CALM-static", "DPP-plugin", "EU-lambda"]
    fig, axes = plt.subplots(2, len(deltas), figsize=(7.2, 4.4), sharex=True, sharey="row")
    for j, dl in enumerate(deltas):
        sub = drift[drift["delta"] == dl]
        for i, p in enumerate(pols):
            d = sub[sub["policy"] == p]
            if d.empty:
                continue
            m, hw = mean_se(d, ["day"], "cost_per_hour")
            axes[0, j].errorbar(m.index, m.values, yerr=hw.values, color=PAL[i], marker="o", ms=3,
                                lw=1, capsize=1.5, label=p)
            if d["coverage"].notna().any():
                mc, hc = mean_se(d, ["day"], "coverage")
                axes[1, j].errorbar(mc.index, mc.values, yerr=hc.values, color=PAL[i], marker="o",
                                    ms=3, lw=1, capsize=1.5, label=p)
        axes[0, j].axhline(BUDGET_PER_HOUR, ls="--", color=OI["grey"], lw=0.8)
        axes[0, j].set_title(f"drift $\\delta = {dl:g}$")
        axes[0, j].set_ylim(0, YMAX_DRIFT)
        axes[1, j].set_ylim(0.5, 1.0)
        axes[1, j].set_xlabel("day")
    axes[0, 0].set_ylabel("cost per hour")
    axes[1, 0].set_ylabel("coverage of $\\Gamma_t$")
    axes[0, -1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def fig_receptivity(rec, name="receptivity_drift.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    pols = ["CALM", "CALM-nolearn", "CALM-marg", "EU-lambda", "EU-adapt", "DPP-plugin"]
    for i, p in enumerate(pols):
        d = rec[rec["policy"] == p]
        if d.empty:
            continue
        m, hw = mean_se(d, ["day"], "value")
        axes[0].errorbar(m.index, m.values, yerr=hw.values, marker="o", ms=3, color=PAL[i], lw=1,
                         capsize=1.5, label=p)
        m, hw = mean_se(d, ["day"], "budget_ratio")
        axes[1].errorbar(m.index, m.values, yerr=hw.values, marker="o", ms=3, color=PAL[i], lw=1,
                         capsize=1.5, label=p)
    axes[0].set_ylabel("delivered value per day")
    axes[1].axhline(1.0, ls="--", color=OI["grey"], lw=1)
    axes[1].set_ylabel("daily cost / budget $BT$")
    for ax in axes:
        ax.set_xlabel("day")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def fig_timeline(tr):
    d = tr[tr["day"] == 0].sort_values("t")
    t_h = d["t"].to_numpy() * 30 / 3600.0
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.2, 1.2, 1.3]})
    axes[0].step(t_h, d["state"], where="post", color=OI["black"], lw=1)
    axes[0].set_yticks([0, 1, 2])
    axes[0].set_yticklabels(["calm", "engaged", "strained"])
    axes[0].set_ylabel("true state")
    axes[1].step(t_h, d["gamma_size"], where="post", color=OI["blue"], lw=1, label="$|\\Gamma_t|$")
    axes[1].set_ylabel("$|\\Gamma_t|$")
    axes[1].set_yticks([1, 2, 3])
    miss = d[d["covered"] == 0]
    axes[1].scatter(miss["t"] * 30 / 3600.0, miss["gamma_size"], marker="x", color=OI["red"], s=12,
                    label="$s_t\\notin\\Gamma_t$")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    axes[2].plot(t_h, d["Q"], color=OI["orange"], lw=1, label="$Q_t$")
    axes[2].plot(t_h, d["H"], color=OI["green"], lw=1, label="$H_t$")
    axes[2].set_ylabel("ledger")
    axes[2].legend(frameon=False, fontsize=7, loc="upper right")
    cmap = {"NONE": (OI["grey"], 0), "AMB": (OI["sky"], 1), "INT": (OI["red"], 2)}
    for name, (c, y) in cmap.items():
        m = d["action"] == name
        axes[3].scatter(t_h[m], np.full(m.sum(), y), s=6, color=c, label=name, marker="|")
    axes[3].set_yticks([0, 1, 2])
    axes[3].set_yticklabels(["NONE", "AMB", "INT"])
    axes[3].set_ylabel("action")
    axes[3].set_xlabel("time within day (h)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "example_timeline.pdf"))
    plt.close(fig)


NS_STYLE = {"EU-lambda": (OI["green"], "^"), "EU-net": (OI["orange"], "v"),
            "EU-adapt": (OI["sky"], "D"), "WD-minimax": (OI["purple"], "P"),
            "Quota": (OI["red"], "X"), "CALM-nolearn": (OI["grey"], "s"),
            "CALM-nofloor": (OI["grey"], "x"), "CALM-noesc": (OI["black"], "d"),
            "CALM-nocost": (OI["grey"], "v"),
            "CALM": (OI["blue"], "o")}
NS_DATASETS = [("WESAD", ""), ("Dataset 2 (WDD)", "wdd"), ("Dataset 3 (Stress-Predict)", "spd"),
               ("Dataset 4 (UNIVERSE)", "universe"), ("Dataset 5 (office)", "office")]


def fig_nonstationary(scen, metric, ylabel, name):
    """Daily metric under one non-stationary scenario, one panel per dataset with results."""
    panels = []
    for label, sub in NS_DATASETS:
        path = os.path.join(RES, sub, "nonstationary.csv")
        if os.path.isfile(path):
            df = pd.read_csv(path, dtype={"subject": str})
            panels.append((label, df[df["scen"] == scen]))
    if not panels:
        print("no nonstationary.csv found; skipped", name)
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) + 0.6, 2.8), squeeze=False)
    for ax, (label, d) in zip(axes[0], panels):
        for pol, (c, mk) in NS_STYLE.items():
            dp = d[d["policy"] == pol]
            if dp.empty:
                continue
            m, hw = mean_se(dp, ["day"], metric)
            ax.errorbar(m.index, m.values, yerr=hw.values, color=c, marker=mk, ms=3, lw=1,
                        capsize=1.5, label=pol)
        if metric == "budget_ratio":
            ax.axhline(1.0, ls="--", color=OI["grey"], lw=1)
        ax.set_title(label, fontsize=8)
        ax.set_xlabel("day")
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def main_other(key, ymax):
    global YMAX_DRIFT
    YMAX_DRIFT = ymax
    res = os.path.join(RES, key)
    drift = pd.read_csv(os.path.join(res, "robustness_drift.csv"))
    rec = pd.read_csv(os.path.join(res, "robustness_receptivity.csv"))
    fig_drift(drift, name=f"{key}_drift_robustness.pdf")
    fig_receptivity(rec, name=f"{key}_receptivity_drift.pdf")
    print("figures written to", OUT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=["wesad", "wdd", "spd", "universe", "office"], default="wesad")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if args.dataset != "wesad":
        return main_other(args.dataset, 19)
    main_df = pd.read_csv(os.path.join(RES, "main_daily.csv"))
    w = os.path.join(RES, "wdd")
    main_w = pd.read_csv(os.path.join(w, "main_daily.csv"))
    rd = lambda base, f: pd.read_csv(os.path.join(base, f))
    sp = os.path.join(RES, "spd")
    main_s = pd.read_csv(os.path.join(sp, "main_daily.csv"), dtype={"subject": str})
    un = os.path.join(RES, "universe")
    main_u = pd.read_csv(os.path.join(un, "main_daily.csv"), dtype={"subject": str})
    pareto_panels = [(rd(RES, "pareto.csv"), main_df, "WESAD"), (rd(w, "pareto.csv"), main_w, "Dataset 2 (WDD)"),
                     (rd(sp, "pareto.csv"), main_s, "Dataset 3 (Stress-Predict)"),
                     (rd(un, "pareto.csv"), main_u, "Dataset 4 (UNIVERSE)")]
    rate_panels = [(rd(RES, "robustness_label_rate.csv"), rd(RES, "robustness_alpha.csv"), "WESAD"),
                   (rd(w, "robustness_label_rate.csv"), rd(w, "robustness_alpha.csv"), "Dataset 2 (WDD)"),
                   (rd(sp, "robustness_label_rate.csv"), rd(sp, "robustness_alpha.csv"),
                    "Dataset 3 (Stress-Predict)"),
                   (rd(un, "robustness_label_rate.csv"), rd(un, "robustness_alpha.csv"),
                    "Dataset 4 (UNIVERSE)")]
    of = os.path.join(RES, "office")
    if all(os.path.isfile(os.path.join(of, f)) for f in ("pareto.csv", "main_daily.csv")):
        pareto_panels.append((rd(of, "pareto.csv"), pd.read_csv(os.path.join(of, "main_daily.csv"),
                                                                dtype={"subject": str}),
                              "Dataset 5 (office)"))
    if all(os.path.isfile(os.path.join(of, f)) for f in ("robustness_label_rate.csv", "robustness_alpha.csv")):
        rate_panels.append((rd(of, "robustness_label_rate.csv"), rd(of, "robustness_alpha.csv"),
                            "Dataset 5 (office)"))
    fig_pareto(pareto_panels)
    fig_rate(rate_panels)
    fig_drift(rd(RES, "robustness_drift.csv"))
    fig_receptivity(rd(RES, "robustness_receptivity.csv"))
    fig_timeline(rd(RES, "example_trace.csv"))
    fig_nonstationary("S1", "budget_ratio", "daily spend / $B$", "nonstationary_spend.pdf")
    fig_nonstationary("S1", "value", "delivered value per day", "nonstationary_value.pdf")
    print("figures written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
