"""Tests of the CALM-floor variant (attention price floored at the unit exchange rate)."""

import numpy as np

from calm.policies import CALMPolicy, PolicyConfig, make_policy


def _s_cal_inputs():
    s_cal = np.linspace(0.0, 1.0, 50)
    return s_cal, [s_cal, s_cal, s_cal]


def test_make_policy_flags():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    floor = make_policy("CALM-floor", cfg, s_cal, s_cal_cls=s_cls)
    assert isinstance(floor, CALMPolicy)
    assert floor.price_floor is True
    assert floor.learn is True
    plain = make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls)
    assert plain.price_floor is False


def test_floor_silent_where_calm_acts_when_q_below_v():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pi = np.array([0.6, 0.3, 0.1])
    # Small value: with Q = 0, plain CALM prices attention at 0 and acts on any positive
    # value, while CALM-floor prices it at V = 200, so every action has J < 0
    # (value * uptake <= 0.01 < 0.1 <= the charge).
    obs = {"t": 0, "pi": pi, "items": [{"id": 3, "value": 0.01, "age": 0, "arr": 0}]}

    calm = make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls)
    calm.Q = 0.0
    action, item_id = calm.act(obs)
    assert action != "NONE" and item_id == 3
    assert calm.last["J"] > 0

    floor = make_policy("CALM-floor", cfg, s_cal, s_cal_cls=s_cls)
    floor.Q = 0.0
    assert floor.act(obs) == ("NONE", None)


def test_identical_actions_when_q_at_or_above_v():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pi = np.array([0.6, 0.3, 0.1])
    items = [{"id": k, "value": v, "age": 0, "arr": 0}
             for k, v in enumerate([0.5, 3.0, 12.0, 40.0])]
    obs = {"t": 0, "pi": pi, "items": items}
    for q in (cfg.V, 2.0 * cfg.V):
        calm = make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls)
        floor = make_policy("CALM-floor", cfg, s_cal, s_cal_cls=s_cls)
        calm.Q = floor.Q = float(q)
        assert calm.act(obs) == floor.act(obs), q
        assert np.isclose(calm.last["J"], floor.last["J"]), q
