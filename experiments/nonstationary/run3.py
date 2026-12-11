import pickle, sys, multiprocessing as mp, numpy as np, pandas as pd
sys.path.insert(0, "/tmp/claude-0/s/578454368964/scratchpad/proto2")
import sim2
from newpol import CALMF, CALMIso
from calm.policies import PolicyConfig, make_policy, CALMPolicy
from calm.tune import tune_eu_lambda, LAM_GRID, TUNE_SEEDS
from calm.simulate import run_subject
from run2 import tune_net
P = "/tmp/claude-0/s/578454368964/scratchpad/proto/"; OUT = "/tmp/claude-0/s/578454368964/scratchpad/proto2/"
ND = 20
def lin(a): return lambda d: a * d / (ND - 1)
def step(a, d0=10): return lambda d: a if d >= d0 else 0.0
Z = lambda d: 0.0; ONE = lambda d: 1.0
SCEN = {
 "S0": dict(int=Z, amb=Z, kappa=ONE),
 "S1": dict(int=lin(1.0), amb=lin(-2.5), kappa=ONE),
 "S2": dict(int=step(1.0), amb=step(-2.0), kappa=ONE),
 "S3": dict(int=Z, amb=Z, kappa=lambda d: 2.5 if d >= 10 else 1.0),
 "S4": dict(int=lin(-1.0), amb=lin(1.5), kappa=ONE),
}
def parse(spec):
    kw = {}
    for part in spec.split("+")[1:]:
        k, v = part.split("=")
        try: kw[k] = float(v) if "." in v else int(v)
        except ValueError: kw[k] = v
    return kw
def mk(spec, cfg, job, lc):
    base = spec.split("+")[0]; kw = parse(spec)
    ck = {k: kw.pop(k) for k in list(kw) if k in PolicyConfig().__dict__}
    c2 = PolicyConfig(**{**cfg.__dict__, **ck})
    if base in ("EU", "EUadapt"):
        if "EU" not in lc: lc["EU"] = tune_eu_lambda(job["calib_inputs"], cfg=cfg, budget=cfg.B)[0]
    if base == "EU":
        return lambda: make_policy("EU-lambda", cfg, job["s_cal"], lam=lc["EU"])
    if base == "EUN":
        if "EUN" not in lc: lc["EUN"] = tune_net(job["calib_inputs"], cfg)
        return lambda: make_policy("EU-lambda", cfg, job["s_cal"], lam=lc["EUN"])
    if base == "EUadapt":
        # EU with online dual price (ledger on its expected cost, warm-started at the tuned lambda)
        # and the same online-EM uptake learner as CALM-adapt.
        c3 = PolicyConfig(**{**c2.__dict__, "q0": lc["EU"]})
        return lambda: CALMPolicy(c3, spec, job["s_cal"], conformal=False, cost_mode="expected",
                                  use_H=False, learn=bool(kw.get("learn", 1)), uses_labels=False)
    if base == "CALM":
        return lambda: CALMPolicy(c2, spec, job["s_cal"], s_cal_cls=job["s_cal_cls"], **kw)
    if base == "ISO":
        return lambda: CALMIso(c2, spec, job["s_cal"], s_cal_cls=job["s_cal_cls"], **kw)
    if base == "CF":
        return lambda: CALMF(c2, spec, job["s_cal"], s_cal_cls=job["s_cal_cls"], **kw)
    raise ValueError(spec)
def work(args):
    job, specs, scens, seeds = args
    cfg = PolicyConfig(); rows = []; lc = {}
    for spec in specs:
        f = mk(spec, cfg, job, lc)
        for sc in scens:
            for sd in seeds:
                out, _ = sim2.run_subject(f(), job["test_inputs"], sd, n_days=ND, scen=SCEN[sc])
                rows += [{"policy": spec, "scen": sc, "subject": job["subject"], "seed": sd, **r} for r in out]
    return rows
def summarize(df):
    from scipy.stats import wilcoxon
    df = df.copy(); df["late"] = df.day >= ND - 5
    out = []
    for (sc, pol), g in df.groupby(["scen", "policy"]):
        ps = g.groupby("subject").agg(value=("value", "mean"), net=("net", "mean"), spend=("budget_ratio", "mean"),
                                      sINT=("strained_int", "mean"), nq=("n_query", "mean"))
        late = g[g.late].groupby("subject").budget_ratio.mean()
        out.append(dict(scen=sc, policy=pol, value=ps.value.mean(), net=ps.net.mean(), spend=ps.spend.mean(),
                        late_spend=late.mean(), over=(ps.spend > 1.05).mean(), late_over=(late > 1.1).mean(),
                        sINT=ps.sINT.mean(), nq=ps.nq.mean()))
    return pd.DataFrame(out)
if __name__ == "__main__":
    ds, specs, scens = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
    tag = sys.argv[4]; seeds = (1, 2, 3)
    jobs = pickle.load(open(P + f"jobs_{ds}.pkl", "rb"))
    with mp.Pool(4) as p:
        rows = sum(p.map(work, [(j, specs, scens, seeds) for j in jobs]), [])
    df = pd.DataFrame(rows); df.to_csv(OUT + f"s_{ds}_{tag}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(ds); print(summarize(df).round(3).to_string(index=False))
