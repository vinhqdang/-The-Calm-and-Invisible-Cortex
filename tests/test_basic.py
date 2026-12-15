"""Basic correctness tests on synthetic data (no WESAD files needed)."""

import math

import numpy as np
import pandas as pd
import pytest

from calm.conformal import ACI, conformal_quantile, conformal_set
from calm.env import ITEM_DEADLINE, make_day_stream, make_pools
from calm.policies import COOLDOWN, MAIN_POLICIES, CALMPolicy, PolicyConfig, make_policy
from calm.simulate import SubjectInputs, run_subject


def synthetic_subject(seed=0, n=400, n_days=3, subject=99):
    rng = np.random.default_rng(seed)
    states = rng.choice(3, size=n, p=[0.6, 0.25, 0.15])
    states[:3] = [0, 1, 2]

    def probs(states_):
        logits = rng.normal(0, 1, size=(len(states_), 3))
        logits[np.arange(len(states_)), states_] += 2.0
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    pi = probs(states)
    s_cal_states = rng.choice(3, size=600)
    p_cal = probs(s_cal_states)
    scores = 1.0 - p_cal[np.arange(600), s_cal_states]
    s_cal = np.sort(scores)
    pi_by_day = np.broadcast_to(pi, (n_days, n, 3)).copy()
    inp = SubjectInputs(subject=subject, states=states, pi_by_day=pi_by_day, s_cal=s_cal)
    inp.s_cal_cls = [np.sort(scores[s_cal_states == k]) for k in range(3)]
    return inp


def test_conformal_coverage_iid():
    """Split conformal sets built from exchangeable data cover ~ 1 - alpha."""
    rng = np.random.default_rng(123)
    alpha = 0.1

    def draw(m):
        pi = rng.dirichlet([1.0, 1.0, 1.0], size=m)
        y = np.array([rng.choice(3, p=p) for p in pi])
        return pi, y

    pi_c, y_c = draw(2000)
    scores = np.sort(1.0 - pi_c[np.arange(2000), y_c])
    q = conformal_quantile(scores, alpha)
    pi_t, y_t = draw(5000)
    cov = np.mean([conformal_set(p, q)[yy] for p, yy in zip(pi_t, y_t)])
    assert abs(cov - (1 - alpha)) < 0.02, cov


def test_conformal_edges_and_argmax_always_included():
    scores = np.linspace(0, 1, 100)
    assert conformal_quantile(scores, 0.0) == np.inf
    assert conformal_quantile(scores, 1.5) == -np.inf
    mask = conformal_set(np.array([0.2, 0.5, 0.3]), -np.inf)
    assert mask.tolist() == [False, True, False]


def test_aci_static_does_not_move_and_adaptive_reacts():
    static = ACI(0.1, 0.05, static=True)
    static.update(1)
    assert static.alpha == pytest.approx(0.1)
    adaptive = ACI(0.1, 0.05)
    adaptive.update(1)      # miss: alpha should decrease (wider sets)
    assert adaptive.alpha < 0.1
    adaptive.update(0)
    # 0.1 + 0.05*(0.1 - 1) = 0.055 after the miss, then + 0.05*0.1 = 0.06 after a cover.
    assert adaptive.alpha == pytest.approx(0.06)


def test_ledgers_nonnegative_and_capped():
    inp = synthetic_subject()
    cfg = PolicyConfig()
    pol = make_policy("CALM", cfg, inp.s_cal, s_cal_cls=inp.s_cal_cls)
    _, trace = run_subject(pol, inp, seed=3, n_days=3, trace=True)
    Q = np.array([t["Q"] for t in trace])
    H = np.array([t["H"] for t in trace])
    assert (Q >= 0).all()
    assert (H >= 0).all() and (H <= cfg.Hmax + 1e-12).all()


def test_learned_cost_table_is_clipped_and_gate_matches():
    import math
    from calm.env import C0
    from calm.policies import COST_CLIP
    inp = synthetic_subject()
    cfg = PolicyConfig()
    pol = make_policy("CALM", cfg, inp.s_cal, s_cal_cls=inp.s_cal_cls)
    nocost = make_policy("CALM-nocost", cfg, inp.s_cal, s_cal_cls=inp.s_cal_cls)
    assert nocost.query_gate == pytest.approx(cfg.query_gate)
    assert pol.query_gate == pytest.approx(cfg.query_gate * math.exp(COST_CLIP))
    pol._cl_mean = np.array([10.0, -40.0])
    C = pol._cost_table()
    assert (C >= C0 * math.exp(-COST_CLIP) - 1e-12).all()
    assert (C <= C0 * math.exp(COST_CLIP) + 1e-12).all()


def test_crn_arrivals_and_states_identical_across_policies():
    inp = synthetic_subject()
    _, tr_a = run_subject(make_policy("CALM", PolicyConfig(), inp.s_cal, s_cal_cls=inp.s_cal_cls), inp, seed=7,
                          n_days=2, trace=True)
    _, tr_b = run_subject(make_policy("Push", PolicyConfig(), inp.s_cal), inp, seed=7,
                          n_days=2, trace=True)
    a_arr = [t["arrived"] for t in tr_a]
    b_arr = [t["arrived"] for t in tr_b]
    assert a_arr == b_arr
    assert [t["state"] for t in tr_a] == [t["state"] for t in tr_b]
    # Same draws directly from the generator, independent of any policy.
    pools = make_pools(inp.states)
    d1 = make_day_stream(7, inp.subject, 0, pools)
    d2 = make_day_stream(7, inp.subject, 0, pools)
    assert np.array_equal(d1.arrive, d2.arrive)
    assert np.array_equal(d1.u_uptake, d2.u_uptake)
    assert 0.02 <= d1.lam_day <= 0.10 and 0.5 <= d1.kappa_day <= 1.5


def test_oracle_with_huge_budget_interrupts_whenever_items_pending():
    # Without the price floor the ledger Q stays at 0 under a huge budget; the floored
    # CALM-oracle prices attention at V instead, so this check uses the unfloored variant.
    inp = synthetic_subject(seed=5)
    cfg = PolicyConfig(B=1e9)
    pol = CALMPolicy(cfg, "CALM-oracle", inp.s_cal, oracle=True, learn=True)
    _, trace = run_subject(pol, inp, seed=11, n_days=2, trace=True)
    pending = [t for t in trace if t["n_pending"] > 0]
    assert pending, "expected pending items in the simulation"
    assert all(t["action"] != "NONE" for t in pending)


def test_push_respects_item_cooldown():
    inp = synthetic_subject(seed=2)
    pol = make_policy("Push", PolicyConfig(), inp.s_cal)
    _, trace = run_subject(pol, inp, seed=4, n_days=2, trace=True)
    last = {}
    offers = 0
    for t in trace:
        if t["action"] != "NONE":
            offers += 1
            key = (t["day"], t["item"])
            assert t["t"] - last.get(key, -10**9) >= COOLDOWN
            last[key] = t["t"]
    assert offers > 0


def test_class_conditional_sets_cover_each_state():
    """CALM (class-conditional) keeps long-run coverage for every state, even one the classifier
    systematically under-scores (where a marginal set misses it far more often)."""
    rng = np.random.default_rng(3)

    def stream(m, hard_shift):
        y = rng.choice(3, size=m, p=[0.5, 0.4, 0.1])
        logits = rng.normal(0, 1, size=(m, 3))
        boost = np.where(y == 2, 2.0 - hard_shift, 2.0)
        logits[np.arange(m), y] += boost
        e = np.exp(logits)
        return y, e / e.sum(axis=1, keepdims=True)

    yc, pc = stream(3000, 0.0)
    scores = 1.0 - pc[np.arange(len(yc)), yc]
    s_cal = np.sort(scores)
    s_cls = [np.sort(scores[yc == k]) for k in range(3)]
    y, p = stream(6000, 1.5)          # test stream: state 2 harder than at calibration
    cfg = PolicyConfig()
    out = {}
    for name in ("CALM-marg", "CALM"):
        pol = make_policy(name, cfg, s_cal, s_cal_cls=s_cls)
        hit = np.zeros(len(y), dtype=bool)
        for t in range(len(y)):
            pol.act({"pi": p[t], "items": [], "true_state": int(y[t])})
            hit[t] = pol.last_gamma[y[t]]
            if pol.mondrian:
                pol.aci_cls[y[t]].update(0 if hit[t] else 1)
            else:
                pol.aci.update(0 if hit[t] else 1)
        out[name] = [hit[y == k].mean() for k in range(3)]
    assert min(out["CALM"]) >= 1 - cfg.alpha - 0.03
    assert out["CALM-marg"][2] < out["CALM"][2]


def test_spd_task_boundaries_from_labels():
    import pandas as pd
    from calm.features_spd import label_boundaries, session_segments, task_marks

    t = np.arange(100.0, 3100.0)
    lab = np.zeros_like(t, dtype=int)
    for a, b in [(600, 900), (1300, 1600), (2000, 2300)]:
        lab[(t - 100 >= a) & (t - 100 < b)] = 1
    processed = pd.DataFrame({"Participant": 7, "Time(sec)": t, "Label": lab})
    bounds = label_boundaries(processed, 7, t_start=100.0)
    assert np.allclose(bounds, [600, 900, 1300, 1600, 2000, 2300])
    # a corrupted tag file falls back to t6 + 300 s for the end of the last rest
    assert task_marks(bounds, [-700.0, 650.0])[-1] == 2600.0
    assert task_marks(bounds, [2500.0])[-1] == 2500.0
    segs = session_segments("S07", task_marks(bounds, []))
    assert [(s["state"], s["start_s"]) for s in segs[:2]] == [(0, 0.0), (1, 600.0)]


def test_personal_recalibration_moves_towards_labels():
    cfg = PolicyConfig()
    s_cal = np.linspace(0.0, 1.0, 50)
    pol = make_policy("CALM", cfg, s_cal, s_cal_cls=[s_cal, s_cal, s_cal])
    pi = np.array([0.6, 0.3, 0.1])
    for _ in range(30):
        pol.act({"t": 0, "pi": pi, "items": []})
        pol.query_rate(0.01)
        pol._on_feedback({"action": "NONE", "y": False, "queried": True, "arrived": 0,
                          "delivered": 0, "label": 2})
    assert pol.b[2] > 0 and abs(pol.b.sum()) < 1e-9
    assert pol._pi_used[2] > 0.1
    off = make_policy("CALM-norecal", cfg, s_cal, s_cal_cls=[s_cal, s_cal, s_cal])
    off.act({"t": 0, "pi": pi, "items": []})
    assert np.allclose(off._pi_used, pi) and np.all(off.b == 0)


def test_posterior_attribution_separates_states():
    """With pt = (0.5, 0, 0.5) and outcomes from states with uptake 0.9 and 0.1,
    posterior attribution recovers a larger contrast than prior attribution."""
    rng = np.random.default_rng(0)
    cfg = PolicyConfig(delta=1.0)
    s_cal = np.linspace(0.0, 1.0, 50)
    est = {}
    for attrib, name in [("posterior", "CALM"), ("prior", "CALM-priorattr")]:
        pol = make_policy(name, cfg, s_cal, s_cal_cls=[s_cal, s_cal, s_cal])
        pol._pt = np.array([0.5, 0.0, 0.5])
        for _ in range(2000):
            s = rng.integers(0, 2) * 2
            y = rng.random() < (0.9 if s == 0 else 0.1)
            pol.F = 0.0
            pol._chat_chosen = 0.0
            pol._on_feedback({"action": "AMB", "y": y, "queried": False, "arrived": 0,
                              "delivered": 0, "label": None})
        est[attrib] = pol.A[1] / pol.N[1]
    gap = lambda e: e[0] - e[2]
    assert gap(est["posterior"]) > gap(est["prior"]) + 0.1


def test_calm_learns_and_only_nolearn_does_not():
    """CALM uptake-learns; CALM-nolearn is the only CALM variant without learning, so each
    ablation differs from CALM in exactly one component."""
    cfg = PolicyConfig()
    s_cal = np.linspace(0.0, 1.0, 50)
    s_cls = [s_cal, s_cal, s_cal]
    assert make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls).learn is True
    assert make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls).attrib == "posterior"
    assert make_policy("CALM-nolearn", cfg, s_cal, s_cal_cls=s_cls).learn is False
    assert make_policy("CALM-priorattr", cfg, s_cal, s_cal_cls=s_cls).attrib == "prior"
    assert make_policy("DPP-plugin", cfg, s_cal).learn is False
    assert make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls).wants_burden is True
    assert make_policy("CALM-nocost", cfg, s_cal, s_cal_cls=s_cls).wants_burden is False
    assert make_policy("CALM-nofloor", cfg, s_cal, s_cal_cls=s_cls).wants_burden is False
    calm_variants = [n for n in MAIN_POLICIES if n.startswith("CALM") and n != "CALM-nolearn"]
    assert "CALM" in calm_variants and len(calm_variants) >= 10
    for name in calm_variants:
        pol = make_policy(name, cfg, s_cal, lam=1.0, s_cal_cls=s_cls)
        assert pol.learn is True, name
    for old in ("CALM-adapt", "CALM-adapt-prior"):
        with pytest.raises(ValueError):
            make_policy(old, cfg, s_cal, s_cal_cls=s_cls)


def test_series_loader_refuses_foreign_globals(tmp_path):
    import pickle
    from calm.safe_pickle import load_series

    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))

    p = tmp_path / "evil.pickle"
    p.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        load_series(str(p))


def test_scen_with_zero_shifts_and_unit_kappa_equals_no_scen():
    """A scenario of zero shifts and kappa 1 reproduces the default run exactly."""
    inp = synthetic_subject(seed=3, n=300, n_days=2)
    zero = lambda d: 0.0
    one = lambda d: 1.0
    cfg = PolicyConfig()
    runs = []
    for scen in (None, dict(int=zero, amb=zero, kappa=one)):
        pol = make_policy("CALM", cfg, inp.s_cal, s_cal_cls=inp.s_cal_cls)
        rows, _ = run_subject(pol, inp, 1, n_days=2, scen=scen)
        runs.append(pd.DataFrame(rows))
    assert runs[0].equals(runs[1])
