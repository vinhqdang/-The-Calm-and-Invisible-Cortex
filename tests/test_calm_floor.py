"""Tests of the attention price floor (price max(Q_t, V)) in the CALM family.

CALM and its ablations floor the attention price at the unit exchange rate; CALM-nofloor
is CALM without the floor (the version pre-registered for the held-out dataset).
"""

import numpy as np

from calm.policies import CALMPolicy, PolicyConfig, make_policy

CALM_FAMILY_FLOORED = [
    "CALM", "CALM-nolearn", "CALM-priorattr", "CALM-static", "CALM-noH", "CALM-noAMB",
    "CALM-maxcharge", "CALM-expcost", "CALM-uniformSR", "CALM-coldstart", "CALM-norecal",
    "CALM-oracle", "CALM-marg",
]


def _s_cal_inputs():
    s_cal = np.linspace(0.0, 1.0, 50)
    return s_cal, [s_cal, s_cal, s_cal]


def test_make_policy_flags():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    calm = make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls)
    assert isinstance(calm, CALMPolicy)
    assert calm.price_floor is True
    assert calm.learn is True
    nofloor = make_policy("CALM-nofloor", cfg, s_cal, s_cal_cls=s_cls)
    assert isinstance(nofloor, CALMPolicy)
    assert nofloor.price_floor is False
    assert nofloor.learn is True


def test_baselines_are_not_floored():
    cfg = PolicyConfig()
    s_cal, _ = _s_cal_inputs()
    eu = make_policy("EU-adapt", cfg, s_cal, lam=1.0)
    dpp = make_policy("DPP-plugin", cfg, s_cal)
    assert eu.price_floor is False
    assert dpp.price_floor is False


def test_every_calm_family_policy_is_floored():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    for name in CALM_FAMILY_FLOORED:
        pol = make_policy(name, cfg, s_cal, s_cal_cls=s_cls)
        assert pol.price_floor is True, name


def test_floor_silent_where_calm_acts_when_q_below_v():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pi = np.array([0.6, 0.3, 0.1])
    # Small value: with Q = 0, CALM-nofloor prices attention at 0 and acts on any positive
    # value, while CALM prices it at V = 200, so every action has J < 0
    # (value * uptake <= 0.01 < 0.1 <= the charge).
    obs = {"t": 0, "pi": pi, "items": [{"id": 3, "value": 0.01, "age": 0, "arr": 0, "dl": 40}]}

    nofloor = make_policy("CALM-nofloor", cfg, s_cal, s_cal_cls=s_cls)
    nofloor.Q = 0.0
    action, item_id = nofloor.act(obs)
    assert action != "NONE" and item_id == 3
    assert nofloor.last["J"] > 0

    calm = make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls)
    calm.Q = 0.0
    assert calm.act(obs) == ("NONE", None)


def test_identical_actions_when_q_at_or_above_v():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pi = np.array([0.6, 0.3, 0.1])
    items = [{"id": k, "value": v, "age": 0, "arr": 0, "dl": 40}
             for k, v in enumerate([0.5, 3.0, 12.0, 40.0])]
    obs = {"t": 0, "pi": pi, "items": items}
    for q in (cfg.V, 2.0 * cfg.V):
        # CALM-noesc: the floor alone, so the comparison isolates the price floor.
        calm = make_policy("CALM-noesc", cfg, s_cal, s_cal_cls=s_cls)
        nofloor = make_policy("CALM-nofloor", cfg, s_cal, s_cal_cls=s_cls)
        calm.Q = nofloor.Q = float(q)
        assert calm.act(obs) == nofloor.act(obs), q
        assert np.isclose(calm.last["J"], nofloor.last["J"]), q
