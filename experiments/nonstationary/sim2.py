"""Run one policy on one subject for D simulated days (spec section 8)."""

import math
from dataclasses import dataclass

import numpy as np

from calm.env import (C0, C_QUERY, DEFAULT_R, HAB_COST, HAB_DECAY, HAB_UPTAKE,
                      ITEM_DEADLINE, ITEM_VALUE, P0, STEP_S, T_STEPS, draw_user,
                      logit, make_day_stream, make_pools, sigmoid)
from calm.features import EDA_TEMP_FEATURES, FEATURE_NAMES

BUDGET = 0.06


@dataclass
class SubjectInputs:
    """Everything a policy may see about one subject (plus true states)."""
    subject: object           # subject id (int for WESAD, string for dataset 2)
    states: np.ndarray        # (n_windows,) true state per window
    pi_by_day: np.ndarray     # (D, n_windows, 3) classifier probabilities per day
    s_cal: np.ndarray         # LAC calibration scores (from calibration subjects)
    seed_id: object = None    # integer key for SeedSequence (None: int(subject))


def build_inputs(df, fold, subject, n_days=5, delta=0.0, drift_seed=0,
                 feature_cols=FEATURE_NAMES, seed_id=None):
    """Inputs for one subject using its fold's LOSO model.

    With ``delta > 0`` the drift experiment is applied: on day k the EDA/TEMP
    features are shifted by ``k * delta`` and every feature receives Gaussian
    noise with standard deviation ``delta``; probabilities are recomputed with
    the same fold model. ``seed_id`` is the integer used in every SeedSequence
    key (defaults to ``int(subject)``, which is the WESAD subject number).
    """
    key = int(subject) if seed_id is None else int(seed_id)
    sub = df[df["subject"] == subject]
    states = sub["state"].to_numpy(dtype=np.int64)
    X = sub[feature_cols].to_numpy(dtype=float)
    if delta == 0.0:
        pi = fold.probs[subject]
        pi_by_day = np.broadcast_to(pi, (n_days,) + pi.shape).copy()
    else:
        shift_cols = [feature_cols.index(f) for f in EDA_TEMP_FEATURES]
        pi_by_day = np.empty((n_days, X.shape[0], 3))
        for k in range(n_days):
            rng = np.random.default_rng(np.random.SeedSequence([int(drift_seed), key, k, 5]))
            Xk = X.copy()
            Xk[:, shift_cols] += k * delta
            Xk += rng.normal(0.0, delta, size=X.shape)
            pi_by_day[k] = fold.model.predict_proba(Xk)
    return SubjectInputs(subject=subject, states=states, pi_by_day=pi_by_day,
                         s_cal=fold.s_cal, seed_id=key)


def run_subject(policy, inputs, seed, n_days=5, r=DEFAULT_R, T=T_STEPS, trace=False,
                heterogeneity=True, receptivity=(0.0, 0.0), scen=None):
    """Simulate ``n_days`` days; returns (rows, trace_records).

    rows: one dict of metrics per day. The same policy object persists across
    days (ACI level, ledgers, Beta counts), while F is reset each day.

    ``receptivity = (d_int, d_amb)`` (default off) shifts the true uptake logit
    by ``d_int * day`` for INT and ``d_amb * day`` for AMB (co-adaptation, E4).
    """
    key = int(inputs.subject) if inputs.seed_id is None else int(inputs.seed_id)
    user = draw_user(seed, key)
    pools = make_pools(inputs.states)
    rows, trace_rec = [], []
    prev_clip = policy.clipped_total
    for day in range(n_days):
        km = scen['kappa'](day) if scen else 1.0
        ds = make_day_stream2(seed, key, day, pools, T, km)
        shift_int = scen['int'](day) if scen else 0.0
        shift_amb = scen['amb'](day) if scen else 0.0
        pi_day = inputs.pi_by_day[day % len(inputs.pi_by_day)]
        policy.start_day()
        F = 0.0
        queue = []
        next_id = 0
        acc = dict(value=0.0, cost_act=0.0, cost_q=0.0, strained=0, n_int=0, n_amb=0,
                   n_none=0, n_query=0, n_req=0, n_gate_block=0, n_arr=0, n_del=0,
                   n_exp=0, arrived=0.0, n_hi_arr=0, n_hi_del=0, lat_sum=0.0,
                   cov_sum=0.0, gam_sum=0.0, n_gam=0, max_Q=0.0,
                   cov_s=np.zeros(3), n_s=np.zeros(3))
        for t in range(T):
            if ds.arrive[t]:
                c = int(ds.item_cls[t])
                queue.append({"id": next_id, "arr": t, "cls": c,
                              "v": float(ITEM_VALUE[c]), "dl": int(ITEM_DEADLINE[c])})
                next_id += 1
                acc["n_arr"] += 1
                acc["arrived"] += float(ITEM_VALUE[c])
                acc["n_hi_arr"] += int(c == 2)
                A_t = float(ITEM_VALUE[c])
            else:
                A_t = 0.0

            s = int(ds.states[t])
            pi = pi_day[ds.win[t]]
            acc["max_Q"] = max(acc["max_Q"], policy.Q)
            obs = {"t": t, "pi": pi,
                   "items": [{"id": it["id"], "value": it["v"] * math.exp(-(t - it["arr"]) / it["dl"]),
                              "age": t - it["arr"], "arr": it["arr"]} for it in queue]}
            if policy.needs_oracle:
                obs["true_state"] = s
            action, item_id = policy.act(obs)

            cost_act = 0.0
            y = False
            R = 0.0
            chosen = None
            if action == "NONE":
                acc["n_none"] += 1
            else:
                idx = [k for k, it in enumerate(queue) if it["id"] == item_id]
                if not idx:
                    raise RuntimeError(f"policy chose unknown item {item_id}")
                chosen = idx[0]
                if action == "INT":
                    acc["n_int"] += 1
                    acc["strained"] += int(s == 2)
                    cost_act = user.m_c * C0[0, s] * (1.0 + HAB_COST * F)
                    p = sigmoid(logit(P0[0, s]) + user.z + shift_int) * math.exp(-HAB_UPTAKE * F)
                elif action == "AMB":
                    acc["n_amb"] += 1
                    cost_act = user.m_c * C0[1, s]
                    p = sigmoid(logit(P0[1, s]) + user.z + shift_amb)
                else:
                    raise RuntimeError(f"bad action {action}")
                y = bool(ds.u_uptake[t] < p)
                if y:
                    it = queue[chosen]
                    R = it["v"] * math.exp(-(t - it["arr"]) / it["dl"])
                    acc["n_del"] += 1
                    acc["n_hi_del"] += int(it["cls"] == 2)
                    acc["lat_sum"] += (t - it["arr"]) * STEP_S
                    del queue[chosen]
                    acc["value"] += R
            acc["cost_act"] += cost_act

            # Self-reports: only label-using policies, only below the query gate.
            requested = policy.uses_labels and ds.u_query[t] < policy.query_rate(r)
            queried = False
            if requested:
                acc["n_req"] += 1
                if policy.Q <= policy.query_gate:
                    queried = True
                    acc["n_query"] += 1
                else:
                    acc["n_gate_block"] += 1
            cost_q = C_QUERY if queried else 0.0
            acc["cost_q"] += cost_q

            gamma = policy.last_gamma if policy.has_gamma else None
            covered = bool(gamma[s]) if gamma is not None else None
            if gamma is not None:
                acc["cov_sum"] += float(covered)
                acc["gam_sum"] += float(gamma.sum())
                acc["n_gam"] += 1
                acc["cov_s"][s] += float(covered)
                acc["n_s"][s] += 1

            Q_before = policy.Q
            fb = {"t": t, "action": action, "item_id": item_id, "y": y,
                  "delivered": R, "arrived": A_t, "queried": queried,
                  "label": s if queried else None}
            policy.update(fb)

            if trace:
                trace_rec.append({
                    "day": day, "t": t, "state": s,
                    "pi0": pi[0], "pi1": pi[1], "pi2": pi[2],
                    "action": action, "item": (item_id if item_id is not None else -1),
                    "uptake": int(y), "delivered": R,
                    "arrived": A_t, "n_pending": len(obs["items"]),
                    "gamma_size": (int(gamma.sum()) if gamma is not None else np.nan),
                    "covered": (int(covered) if covered is not None else np.nan),
                    "Q": Q_before, "H": policy.H, "cost": cost_act + cost_q,
                    "queried": int(queried), "gate_blocked": int(requested and not queried),
                })

            # Expire items whose deadline has passed (lost).
            keep = []
            for it in queue:
                if t - it["arr"] >= it["dl"]:
                    acc["n_exp"] += 1
                else:
                    keep.append(it)
            queue = keep
            F = HAB_DECAY * F + (1.0 if action == "INT" else 0.0)

        # Items still pending at day end are lost.
        acc["n_exp"] += len(queue)
        cost = acc["cost_act"] + acc["cost_q"]
        cov = acc["cov_sum"] / acc["n_gam"] if acc["n_gam"] else np.nan
        mg = acc["gam_sum"] / acc["n_gam"] if acc["n_gam"] else np.nan
        clip_day = policy.clipped_total - prev_clip
        prev_clip = policy.clipped_total
        rows.append({
            "day": day,
            "lam_day": ds.lam_day,
            "kappa_day": ds.kappa_day,
            "value": acc["value"],
            "cost": cost,
            "cost_action": acc["cost_act"],
            "cost_query": acc["cost_q"],
            "net": acc["value"] - cost,
            "cost_per_hour": cost / (T * STEP_S / 3600.0),
            "value_per_hour": acc["value"] / (T * STEP_S / 3600.0),
            "strained_int": acc["strained"],
            "budget_ok": int(cost <= BUDGET * T),
            "budget_ratio": cost / (BUDGET * T),
            "help_ratio": acc["value"] / acc["arrived"] if acc["arrived"] > 0 else np.nan,
            "high_ontime": acc["n_hi_del"] / acc["n_hi_arr"] if acc["n_hi_arr"] > 0 else np.nan,
            "coverage": cov,
            "mean_gamma": mg,
            **{f"coverage_{nm}": (acc["cov_s"][k] / acc["n_s"][k] if acc["n_s"][k] else np.nan)
               for k, nm in enumerate(("calm", "engaged", "strained"))},
            "latency_s": acc["lat_sum"] / acc["n_del"] if acc["n_del"] else np.nan,
            "n_int": acc["n_int"], "n_amb": acc["n_amb"], "n_none": acc["n_none"],
            "n_query": acc["n_query"], "n_query_requested": acc["n_req"],
            "n_gate_blocked": acc["n_gate_block"], "gate_blocked": int(acc["n_gate_block"] > 0),
            "n_arrived": acc["n_arr"], "n_delivered": acc["n_del"], "n_expired": acc["n_exp"],
            "arrived_base": acc["arrived"],
            "max_Q": acc["max_Q"], "final_H": policy.H, "H_clipped": clip_day,
        })
    return rows, trace_rec

from calm.env import (day_transition_matrix, DWELL_RANGE, LAM_RANGE, KAPPA_RANGE,
                      WINDOWS_PER_STEP, ITEM_PROBS, DayStream)


def make_day_stream2(seed, subject, day, pools, T, kappa_mult=1.0):
    """As env.make_day_stream with heterogeneity, the strain propensity scaled by kappa_mult."""
    ss = np.random.SeedSequence([int(seed), int(subject), int(day), 1])
    c_chain, c_arr, c_up, c_q, c_hyp = (np.random.default_rng(c) for c in ss.spawn(5))
    lam_day = float(c_hyp.uniform(*LAM_RANGE))
    kappa_day = float(c_hyp.uniform(*KAPPA_RANGE)) * kappa_mult
    P = day_transition_matrix(kappa_day)
    states = np.empty(T, dtype=np.int64); win = np.empty(T, dtype=np.int64)
    s = 0; t = 0
    while t < T:
        dwell = int(c_chain.integers(DWELL_RANGE[0], DWELL_RANGE[1] + 1))
        L = min(dwell, T - t); pool = pools[s]
        off = int(c_chain.integers(len(pool))); k = np.arange(L)
        win[t:t + L] = pool[(off + WINDOWS_PER_STEP * k) % len(pool)]
        states[t:t + L] = s; t += L
        s = int(c_chain.choice(3, p=P[s]))
    arrive = c_arr.random(T) < lam_day
    item_cls = c_arr.choice(3, size=T, p=ITEM_PROBS)
    return DayStream(states, win, arrive, item_cls, c_up.random(T), c_q.random(T), lam_day, kappa_day)
