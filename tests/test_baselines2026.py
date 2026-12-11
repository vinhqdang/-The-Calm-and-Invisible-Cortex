"""Tests of the two 2026 baselines (WD-minimax, Quota) and the tuning signature."""

import inspect
import math

import numpy as np

from calm.env import C0, HAB_COST, HAB_UPTAKE, P0
from calm.policies import PolicyConfig, QuotaPolicy, WDPolicy, make_policy
from calm.tune import tune_eu_lambda, tune_eu_lambda_net


def _singleton_scores(n=100, score=0.2):
    # With n = 100 and alpha = 0.1 the threshold is 0.2, so a state enters the set when
    # 1 - pi(s) <= 0.2, i.e. only the state with pi = 0.9 does.
    return np.full(n, score)


def test_wd_minimax_matches_hand_computed_argmin():
    cfg = PolicyConfig(alpha=0.1, lam=1.0)
    pol = WDPolicy(cfg, _singleton_scores())
    pi = np.array([0.9, 0.05, 0.05])
    v = 3.0
    obs = {"t": 0, "pi": pi, "items": [{"id": 7, "value": v, "age": 0, "arr": 0}]}
    action, item_id = pol.act(obs)

    assert pol.last_gamma.tolist() == [True, False, False]
    # Hand computation with F = 0 (no habituation): C = {state 0}, alpha = 0.1.
    # INT: loss = [1*1 - 3*0.95, 2 - 3*0.85, 6 - 3*0.55] = [-1.85, -0.55, 4.35]
    #      L = -1.85 + 0.1 * (4.35 + 1.85) = -1.23
    # AMB: loss = [0.1 - 3*0.6, 0.2 - 3*0.35, 0.5 - 3*0.08] = [-1.79, -1.03, -0.19]
    #      L = -1.79 + 0.1 * (-0.19 + 1.79) = -1.63
    # AMB has the smaller L, and it is negative, so AMB is offered.
    L_int = -1.85 + 0.1 * (4.35 + 1.85)
    L_amb = -1.79 + 0.1 * (-0.19 + 1.79)
    assert math.isclose(L_int, -1.23) and math.isclose(L_amb, -1.63)
    assert (action, item_id) == ("AMB", 7)

    # Independent argmin over the two actions using the general formula.
    losses = {}
    for ai, name in enumerate(["INT", "AMB"]):
        loss = cfg.lam * C0[ai] * np.array([1.0, 1.0])[ai] - v * P0[ai]
        l_in = loss[pol.last_gamma].max()
        l_out = loss[~pol.last_gamma].max()
        losses[name] = l_in + cfg.alpha * max(l_out - l_in, 0.0)
    assert min(losses, key=losses.get) == "AMB"


def test_wd_minimax_silent_for_huge_lambda():
    cfg = PolicyConfig(alpha=0.1, lam=1000.0)
    pol = WDPolicy(cfg, _singleton_scores())
    obs = {"t": 0, "pi": np.array([0.9, 0.05, 0.05]),
           "items": [{"id": 0, "value": 3.0, "age": 0, "arr": 0}]}
    assert pol.act(obs) == ("NONE", None)
    assert pol.last_gamma is not None


def test_wd_minimax_no_items_still_sets_gamma():
    pol = WDPolicy(PolicyConfig(), _singleton_scores())
    assert pol.act({"t": 0, "pi": np.array([0.9, 0.05, 0.05]), "items": []}) == ("NONE", None)
    assert pol.last_gamma.tolist() == [True, False, False]


def test_quota_budget_blocks_within_day_and_resets():
    budget_B = 0.06
    cfg = PolicyConfig(B=budget_B)
    pol = make_policy("Quota", cfg, np.array([0.1, 0.5]), lam=1e-6)
    assert isinstance(pol, QuotaPolicy)
    quota = budget_B * 960
    pi = np.array([0.5, 0.25, 0.25])
    obs = {"t": 0, "pi": pi, "items": [{"id": 0, "value": 8.0, "age": 0, "arr": 0}]}

    actions = []
    for t in range(200):
        obs["t"] = t
        action, item_id = pol.act(obs)
        actions.append(action)
        pol.update({"t": t, "action": action, "item_id": item_id})
        assert pol.spent <= quota + 1e-9

    # Small lambda: the rule always wants to act until the quota is spent.
    assert actions[0] == "INT"
    assert actions[-1] == "NONE"
    n_acted = sum(a != "NONE" for a in actions)
    assert n_acted >= 1
    spent_end = pol.spent
    # Once blocked, the spend stays put and no further request is made today.
    obs["t"] = 300
    assert pol.act(obs) == ("NONE", None)
    assert pol.spent == spent_end

    pol.start_day()
    assert pol.spent == 0.0
    assert pol.act({"t": 0, "pi": pi, "items": obs["items"]})[0] == "INT"


def test_quota_charges_expected_cost_of_chosen_action():
    pol = QuotaPolicy(PolicyConfig(B=0.06, lam=1e-6))
    pi = np.array([0.5, 0.25, 0.25])
    obs = {"t": 0, "pi": pi, "items": [{"id": 0, "value": 8.0, "age": 0, "arr": 0}]}
    action, _ = pol.act(obs)
    assert action == "INT"
    expected = float(C0[0] @ pi)          # F = 0, so no habituation factor
    assert math.isclose(pol._pending_cost, expected)
    pol.update({"t": 0, "action": "NONE", "item_id": None})
    assert pol.spent == 0.0
    pol._pending_cost = 0.0
    pol.act(obs)
    pol.update({"t": 1, "action": action, "item_id": 0})
    assert math.isclose(pol.spent, expected)


def test_tune_default_policy_is_eu_lambda():
    for fn in (tune_eu_lambda, tune_eu_lambda_net):
        assert inspect.signature(fn).parameters["policy"].default == "EU-lambda"
