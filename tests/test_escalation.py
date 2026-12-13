"""Tests of escalation (the INT column of J credits only the value the ambient path would
not deliver before the deadline) in the CALM family."""

import math

import numpy as np
import pytest

from calm.env import HAB_UPTAKE
from calm.policies import MAIN_POLICIES, CALMPolicy, PolicyConfig, make_policy


def _s_cal_inputs():
    s_cal = np.linspace(0.0, 1.0, 50)
    return s_cal, [s_cal, s_cal, s_cal]


def _policy(cfg, s_cal, s_cls, *, escalation, p_int=0.9, p_amb=0.5, **kw):
    pol = CALMPolicy(cfg, "test", s_cal, learn=True, price_floor=True, escalation=escalation,
                     s_cal_cls=s_cls, **kw)
    # Fix the uptake ratio estimates (phat = A / N) so that they are known in the tests.
    pol.A = np.array([p_int * 5.0, p_amb * 5.0])
    pol.N = np.array([5.0, 5.0])
    return pol


def _reference_J(pol, items, uh, chat, price, H_eff):
    """Spec formula for the INT column, evaluated per item in plain Python floats."""
    cfg = pol.cfg
    W = cfg.V + H_eff
    kappa = price / W
    p = uh[1]
    rho = 1.0 - p
    J = np.zeros((len(items), 2))
    for i, it in enumerate(items):
        v, a, dl = it["value"], it["age"], it["dl"]
        K = max(int(dl - a), 1)
        d = math.exp(-1.0 / dl)
        g = rho * d
        sv = (1.0 - g ** K) / (1.0 - g) if g < 1 else K
        sc = (1.0 - rho ** K) / (1.0 - rho) if rho < 1 else K
        C = max(v * p * sv - kappa * chat[1] * sc, 0.0)
        J[i, 0] = W * uh[0] * max(v - C, 0.0) - price * chat[0]
        J[i, 1] = (W * v * uh[1] - price * chat[1])
    return J


def test_escalation_off_matches_hand_computed_j():
    """With escalation=False, J = (V + H) v uh - price chat for both actions."""
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pol = _policy(cfg, s_cal, s_cls, escalation=False)
    pi = np.array([0.9, 0.05, 0.05])
    items = [{"id": 7, "value": 50.0, "age": 0, "arr": 0, "dl": 120}]
    action, item_id = pol.act({"t": 0, "pi": pi, "items": items})
    assert (action, item_id) == ("INT", 7)

    # Hand computation from the quantities act() uses: the belief set pt, the uptake
    # estimates phat = A / N and the habituation factor.
    pt = pol._pt
    h_int = math.exp(-HAB_UPTAKE * pol.F)
    phat = np.clip(pol.A / pol.N, 0.01, 0.99)
    uh = np.array([(pt * phat[0]).sum() * h_int, (pt * phat[1]).sum()])
    chat = np.array([pol.last["chat_int"], pol.last["chat_amb"]])
    price = max(pol.Q, cfg.V)
    H_eff = pol.last["H"]
    expected_int = (cfg.V + H_eff) * 50.0 * uh[0] - price * chat[0]
    expected_amb = (cfg.V + H_eff) * 50.0 * uh[1] - price * chat[1]
    assert pol.last["J"] == pytest.approx(expected_int)
    assert expected_int > expected_amb


def test_escalation_lowers_int_score_and_flips_choice():
    """A long-deadline item with high ambient uptake: escalation discounts the interruption
    by the value the ambient cue would deliver before the deadline, so the policy moves from
    INT (without escalation) to AMB."""
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pi = np.array([0.9, 0.05, 0.05])
    obs = {"t": 0, "pi": pi, "items": [{"id": 1, "value": 50.0, "age": 0, "arr": 0, "dl": 120}]}

    plain = _policy(cfg, s_cal, s_cls, escalation=False)
    assert plain.act(obs) == ("INT", 1)
    plain_J = plain.last["J"]

    esc = _policy(cfg, s_cal, s_cls, escalation=True)
    action, item_id = esc.act(obs)
    assert (action, item_id) == ("AMB", 1)
    # The interruption column is lower under escalation (the AMB column is unchanged).
    pt = esc._pt
    h_int = math.exp(-HAB_UPTAKE * esc.F)
    phat = np.clip(esc.A / esc.N, 0.01, 0.99)
    uh = np.array([(pt * phat[0]).sum() * h_int, (pt * phat[1]).sum()])
    chat = np.array([esc.last["chat_int"], esc.last["chat_amb"]])
    J_ref = _reference_J(esc, obs["items"], uh, chat, max(esc.Q, cfg.V), esc.last["H"])
    assert J_ref[0, 0] < plain_J
    assert esc.last["J"] == pytest.approx(J_ref[0, 1])


def test_escalated_int_column_matches_reference_formula():
    """Vectorised INT column equals the per-item spec formula, including past-deadline items
    (K clamped to 1) and items with mid-life ages."""
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pol = _policy(cfg, s_cal, s_cls, escalation=True, p_int=0.6, p_amb=0.8)
    pi = np.array([0.7, 0.2, 0.1])
    items = [
        {"id": 0, "value": 30.0, "age": 0, "arr": 0, "dl": 120},
        {"id": 1, "value": 12.0, "age": 35, "arr": 0, "dl": 40},
        {"id": 2, "value": 4.0, "age": 130, "arr": 0, "dl": 120},   # past deadline
        {"id": 3, "value": 60.0, "age": 19, "arr": 0, "dl": 20},
    ]
    pol.act({"t": 0, "pi": pi, "items": items})     # sets pt, chat, H for this state
    pt = pol._pt
    h_int = math.exp(-HAB_UPTAKE * pol.F)
    phat = np.clip(pol.A / pol.N, 0.01, 0.99)
    uh = np.array([(pt * phat[0]).sum() * h_int, (pt * phat[1]).sum()])
    chat = np.array([pol.last["chat_int"], pol.last["chat_amb"]])
    price = max(pol.Q, cfg.V)
    J_ref = _reference_J(pol, items, uh, chat, price, pol.last["H"])
    col = pol._escalated_int(items, uh, chat, price, pol.last["H"])
    assert np.allclose(col, J_ref[:, 0], rtol=0, atol=1e-9)


def test_escalation_without_ambient_path_has_no_effect():
    """With use_amb=False (n_act == 1) there is no ambient path, so escalation is inert."""
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    pi = np.array([0.9, 0.05, 0.05])
    obs = {"t": 0, "pi": pi, "items": [{"id": 1, "value": 50.0, "age": 0, "arr": 0, "dl": 120}]}
    a = _policy(cfg, s_cal, s_cls, escalation=False, use_amb=False)
    b = _policy(cfg, s_cal, s_cls, escalation=True, use_amb=False)
    assert a.act(obs) == b.act(obs)
    assert a.last["J"] == pytest.approx(b.last["J"])


def test_escalation_flag_and_factory():
    cfg = PolicyConfig()
    s_cal, s_cls = _s_cal_inputs()
    assert CALMPolicy(cfg, "x", s_cal, s_cal_cls=s_cls).escalation is False
    assert make_policy("CALM", cfg, s_cal, s_cal_cls=s_cls).escalation is True
    assert make_policy("CALM-noesc", cfg, s_cal, s_cal_cls=s_cls).escalation is False
    assert make_policy("CALM-nofloor", cfg, s_cal, s_cal_cls=s_cls).escalation is False
    assert make_policy("CALM-oracle", cfg, s_cal, s_cal_cls=s_cls).escalation is True
    assert make_policy("CALM-marg", cfg, s_cal, s_cal_cls=s_cls).escalation is True
    assert make_policy("EU-adapt", cfg, s_cal, lam=1.0).escalation is False
    assert make_policy("DPP-plugin", cfg, s_cal).escalation is False
    # CALM-noesc keeps the price floor; CALM-nofloor drops both.
    noesc = make_policy("CALM-noesc", cfg, s_cal, s_cal_cls=s_cls)
    assert noesc.price_floor is True and noesc.learn is True
    assert "CALM-noesc" in MAIN_POLICIES
