import pickle, sys, multiprocessing as mp, numpy as np, pandas as pd
sys.path.insert(0, "/tmp/claude-0/s/578454368964/scratchpad/proto2")
from newpol import CALMF, EUFilt
from calm.policies import PolicyConfig, make_policy
from calm.simulate import run_subject
from calm.tune import tune_eu_lambda, LAM_GRID, TUNE_SEEDS
P = "/tmp/claude-0/s/578454368964/scratchpad/proto/"
OUT = "/tmp/claude-0/s/578454368964/scratchpad/proto2/"
def parse(spec):
    kw = {}
    for part in spec.split("+")[1:]:
        k, v = part.split("=")
        try: kw[k] = float(v) if "." in v else int(v)
        except ValueError: kw[k] = v
    return kw
def tune_filt(calib, cfg, h, beta):
    means = []
    for lam in LAM_GRID:
        c = []
        for inp in calib:
            for sd in TUNE_SEEDS:
                p = EUFilt(PolicyConfig(**{**cfg.__dict__, "lam": float(lam)}), h, beta)
                rows, _ = run_subject(p, inp, sd, n_days=5)
                c += [r["cost"] / 960 for r in rows]
        means.append(np.mean(c))
        if means[-1] <= cfg.B: return float(lam)
    return float(LAM_GRID[-1])
def tune_net(calib, cfg):
    best, bl = -1e9, None
    for lam in LAM_GRID:
        n = []
        for inp in calib:
            for sd in TUNE_SEEDS:
                p = make_policy("EU-lambda", cfg, inp.s_cal, lam=float(lam))
                rows, _ = run_subject(p, inp, sd, n_days=5)
                n += [r["net"] for r in rows]
        if np.mean(n) > best: best, bl = np.mean(n), float(lam)
    return bl
def mk(spec, cfg, job, lam_cache):
    base = spec.split("+")[0]; kw = parse(spec)
    if base == "EU":
        if "EU" not in lam_cache: lam_cache["EU"] = tune_eu_lambda(job["calib_inputs"], cfg=cfg, budget=cfg.B)[0]
        return lambda: make_policy("EU-lambda", cfg, job["s_cal"], lam=lam_cache["EU"])
    if base == "EUN":
        if "EUN" not in lam_cache:
            from calm.tune import tune_eu_lambda as T
            _, tab = T(job["calib_inputs"], cfg=cfg, budget=cfg.B)
            lam_cache["EUN"] = tune_net(job["calib_inputs"], cfg)
        return lambda: make_policy("EU-lambda", cfg, job["s_cal"], lam=lam_cache["EUN"])
    if base == "EUF":
        h, beta = kw.get("h", 0.04), kw.get("beta", 0.5)
        key = ("EUF", h, beta)
        if key not in lam_cache: lam_cache[key] = tune_filt(job["calib_inputs"], cfg, h, beta)
        return lambda: EUFilt(PolicyConfig(**{**cfg.__dict__, "lam": lam_cache[key]}), h, beta)
    if base == "CALM":
        return lambda: make_policy("CALM", cfg, job["s_cal"], s_cal_cls=job["s_cal_cls"])
    if base == "CF":
        ck = {k: kw.pop(k) for k in list(kw) if k in PolicyConfig().__dict__}
        c2 = PolicyConfig(**{**cfg.__dict__, **ck})
        return lambda: CALMF(c2, spec, job["s_cal"], s_cal_cls=job["s_cal_cls"], **kw)
def work(args):
    job, specs, scen = args
    cfg = PolicyConfig(); rows = []; lc = {}
    seeds, nd, rec = ((1, 2, 3, 4, 5), 5, (0.0, 0.0)) if scen == "main" else ((1, 2, 3), 10, (0.1, -0.25))
    for spec in specs:
        f = mk(spec, cfg, job, lc)
        for sd in seeds:
            out, _ = run_subject(f(), job["test_inputs"], sd, n_days=nd, receptivity=rec)
            rows += [{"policy": spec, "subject": job["subject"], "seed": sd, **r} for r in out]
    return rows
if __name__ == "__main__":
    ds, scen, specs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    jobs = pickle.load(open(P + f"jobs_{ds}.pkl", "rb"))
    with mp.Pool(4) as p:
        rows = sum(p.map(work, [(j, specs, scen) for j in jobs]), [])
    df = pd.DataFrame(rows); df.to_csv(OUT + f"out_{ds}_{scen}_{sys.argv[4] if len(sys.argv)>4 else 'x'}.csv", index=False)
    ps = df.groupby(["policy", "subject"]).mean(numeric_only=True); g = ps.groupby("policy")
    res = g[["value", "net", "budget_ratio", "strained_int", "n_query", "coverage", "coverage_strained", "mean_gamma"]].mean()
    res["sd"] = g["budget_ratio"].std()
    from scipy.stats import wilcoxon
    pv = {}
    for pol in res.index:
        if pol.startswith("EU"): continue
        for ref in [r for r in res.index if r.startswith("EU")]:
            a = ps.loc[pol].net; b = ps.loc[ref].net
            pv[(pol, ref)] = wilcoxon(a, b).pvalue
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(ds, scen); print(res.round(3)); print({f"{k[0]} vs {k[1]}": round(v, 4) for k, v in pv.items()})
