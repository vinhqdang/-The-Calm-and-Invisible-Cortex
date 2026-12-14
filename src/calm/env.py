"""Simulator environment: day generator, items, ground-truth user model (spec 2-4).

Everything random is drawn from ``numpy.random.Generator`` objects built from
``SeedSequence`` keys, so the same (seed, subject, day) always yields the same
arrival stream, state trajectory and uniform draws regardless of the policy.
"""

from dataclasses import dataclass

import numpy as np

T_STEPS = 960            # 8 h at 30 s per step
STEP_S = 30.0
DWELL_RANGE = (6, 40)    # Uniform{6..40} steps
P_TRANS = np.array([[0.0, 0.5, 0.5],
                    [0.6, 0.0, 0.4],
                    [0.7, 0.3, 0.0]])
WINDOWS_PER_STEP = 2     # 30 s step / 15 s window hop

LAM_ARRIVAL = 0.05
LAM_RANGE = (0.02, 0.10)      # day-level arrival rate ~ U(0.02, 0.10)
KAPPA_RANGE = (0.5, 1.5)      # day-level strain propensity ~ U(0.5, 1.5)
ITEM_PROBS = np.array([0.5, 0.35, 0.15])
ITEM_VALUE = np.array([1.0, 3.0, 8.0])
ITEM_DEADLINE = np.array([120, 40, 20])
V_MAX = 8.0

# Ground-truth user model (section 4); index 0 = INT, 1 = AMB; columns = state.
C0 = np.array([[1.0, 2.0, 6.0],
               [0.1, 0.2, 0.5]])
P0 = np.array([[0.95, 0.85, 0.55],
               [0.6, 0.35, 0.08]])
ACTION_INDEX = {"INT": 0, "AMB": 1}
HAB_DECAY = np.exp(-1.0 / 40.0)
HAB_UPTAKE = 0.15        # uptake factor exp(-0.15 F) for INT
HAB_COST = 0.1           # cost factor (1 + 0.1 F) for INT
C_QUERY = 0.3
BURDEN_SD = 0.3   # log-normal noise of burden ratings
DEFAULT_R = 0.0025


def logit(p):
    return np.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class UserDraw:
    m_c: float   # cost multiplier
    z: float     # uptake logit shift


def draw_user(seed, subject):
    """Per-subject, per-seed heterogeneity (constant across days)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(subject), 777]))
    m_c = float(rng.lognormal(0.0, 0.25))
    z = float(rng.normal(0.0, 0.5))
    return UserDraw(m_c=m_c, z=z)


@dataclass
class DayStream:
    states: np.ndarray      # (T,) true state per step
    win: np.ndarray         # (T,) index into the subject's window table
    arrive: np.ndarray      # (T,) bool, item arrival at step t
    item_cls: np.ndarray    # (T,) item class 0/1/2 (valid where arrive)
    u_uptake: np.ndarray    # (T,) uniform draws for uptake
    u_query: np.ndarray     # (T,) uniform draws for self-report requests
    lam_day: float          # arrival rate of this day
    kappa_day: float        # strain propensity of this day


def make_pools(window_states):
    """Window indices per state, in time order."""
    ws = np.asarray(window_states)
    pools = []
    for s in range(3):
        idx = np.flatnonzero(ws == s)
        if len(idx) == 0:
            raise ValueError(f"subject has no windows in state {s}")
        pools.append(idx)
    return pools


def day_transition_matrix(kappa):
    """Multiply the probabilities of entering state 2 by kappa and renormalise rows."""
    P = P_TRANS.copy()
    P[:, 2] *= kappa
    return P / P.sum(axis=1, keepdims=True)


def make_day_stream(seed, subject, day, pools, T=T_STEPS, heterogeneity=True, kappa_mult=1.0):
    """Semi-Markov replay of the subject's windows for one simulated day.

    With ``heterogeneity`` (default) each day draws an arrival rate
    ``lam_day ~ U(0.02, 0.10)`` and a strain propensity ``kappa_day ~ U(0.5, 1.5)``
    from their own stream; both depend only on (seed, subject, day), so they are
    identical across policies. ``kappa_mult`` scales the drawn propensity (used by
    the non-stationary scenarios; default 1 leaves it unchanged). Otherwise
    lam = 0.05 and kappa = 1.
    """
    ss = np.random.SeedSequence([int(seed), int(subject), int(day), 1])
    c_chain, c_arr, c_up, c_q, c_hyp = (np.random.default_rng(c) for c in ss.spawn(5))
    if heterogeneity:
        lam_day = float(c_hyp.uniform(*LAM_RANGE))
        kappa_day = float(c_hyp.uniform(*KAPPA_RANGE)) * kappa_mult
    else:
        lam_day, kappa_day = LAM_ARRIVAL, 1.0
    P = day_transition_matrix(kappa_day)

    states = np.empty(T, dtype=np.int64)
    win = np.empty(T, dtype=np.int64)
    s = 0
    t = 0
    while t < T:
        dwell = int(c_chain.integers(DWELL_RANGE[0], DWELL_RANGE[1] + 1))
        L = min(dwell, T - t)
        pool = pools[s]
        off = int(c_chain.integers(len(pool)))
        k = np.arange(L)
        win[t:t + L] = pool[(off + WINDOWS_PER_STEP * k) % len(pool)]
        states[t:t + L] = s
        t += L
        s = int(c_chain.choice(3, p=P[s]))

    arrive = c_arr.random(T) < lam_day
    item_cls = c_arr.choice(3, size=T, p=ITEM_PROBS)
    u_uptake = c_up.random(T)
    u_query = c_q.random(T)
    return DayStream(states, win, arrive, item_cls, u_uptake, u_query, lam_day, kappa_day)
