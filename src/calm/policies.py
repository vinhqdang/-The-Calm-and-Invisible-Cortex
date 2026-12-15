"""CALM and baselines/ablations (spec sections 5-6).

Common interface::

    policy.start_day()
    action, item_id = policy.act(obs)     # action in {"NONE", "INT", "AMB"}
    policy.update(feedback)

``obs`` keys: ``t``, ``pi`` (3,), ``items`` (list of dicts with ``id``,
``value`` (current value v*exp(-age/deadline)), ``age``, ``arr``), and
``true_state`` only for the oracle policy.

``feedback`` keys: ``t``, ``action``, ``item_id``, ``y`` (uptake bool),
``delivered`` (realised value), ``arrived`` (base value arriving at t),
``queried`` (bool), ``label`` (true state if queried else None).
"""

import math
from dataclasses import dataclass

import numpy as np

from calm.conformal import ACI, conformal_quantile, conformal_set
from calm.env import (BURDEN_SD, C0, C_QUERY, HAB_COST, HAB_DECAY, HAB_UPTAKE, P0, T_STEPS,
                      V_MAX)

C_MIN = 0.1                # minimum nominal cost (query gate)
COST_CLIP = 3.0            # learned log cost correction is clipped to [-COST_CLIP, COST_CLIP]
ACTIONS = ("INT", "AMB")
COOLDOWN = 20              # steps before a heuristic re-offers the same item


@dataclass
class PolicyConfig:
    B: float = 0.06
    rho: float = 0.5
    V: float = 200.0
    Hmax: float = 50.0
    alpha: float = 0.1
    gamma: float = 0.05
    delta: float = 0.998
    q0: float = 1.0           # initial attention ledger Q_1 = q0 * V (unit exchange rate)
    q_lo: float = 0.5         # self-report rate multiplier when Gamma_t is a singleton
    q_hi: float = 1.0         # self-report rate multiplier when |Gamma_t| > 1
    eta_b: float = 0.2        # step size of the personal recalibration offsets b
    lam: float = 1.0          # EU-lambda
    K: int = 60               # Batch-K

    @property
    def query_gate(self):
        """Self-reports are requested only while Q_t <= (V + H_max) * v_max / c_min."""
        return (self.V + self.Hmax) * V_MAX / C_MIN


def _best_item(items):
    return max(items, key=lambda it: it["value"])


class Policy:
    name = "base"
    uses_labels = False
    needs_oracle = False
    has_gamma = False
    wants_burden = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.query_gate = cfg.query_gate
        self.Q = 0.0
        self.H = 0.0
        self.F = 0.0
        self.clipped_total = 0.0
        self.last_gamma = None
        self.last_offer = {}

    def start_day(self):
        self.F = 0.0
        self.last_offer = {}

    def query_rate(self, r):
        """Probability of requesting a self-report this step (base rate r)."""
        self._qrate = r
        return r

    def _eligible(self, items, t):
        """Items not offered within the last COOLDOWN steps (heuristics only)."""
        return [it for it in items if t - self.last_offer.get(it["id"], -10**9) >= COOLDOWN]

    def act(self, obs):
        raise NotImplementedError

    def update(self, fb):
        self._on_feedback(fb)
        if fb["action"] != "NONE":
            self.last_offer[fb["item_id"]] = fb["t"]
        self.F = HAB_DECAY * self.F + (1.0 if fb["action"] == "INT" else 0.0)

    def _on_feedback(self, fb):
        pass


class PushPolicy(Policy):
    name = "Push"

    def act(self, obs):
        elig = self._eligible(obs["items"], obs["t"])
        if not elig:
            return "NONE", None
        oldest = min(elig, key=lambda it: it["arr"])
        return "INT", oldest["id"]


class BatchPolicy(Policy):
    name = "Batch-60"

    def __init__(self, cfg, K=None):
        super().__init__(cfg)
        self.K = int(K if K is not None else cfg.K)
        self.name = f"Batch-{self.K}"
        self.digest = False
        self.digest_set = set()

    def start_day(self):
        super().start_day()
        self.digest = False
        self.digest_set = set()

    def act(self, obs):
        t, items = obs["t"], obs["items"]
        if t % self.K == 0:
            # Digest start: every eligible pending item is to be offered once.
            self.digest = True
            self.digest_set = {it["id"] for it in self._eligible(items, t)}
        pending = {it["id"]: it for it in items}
        self.digest_set &= set(pending)
        if not self.digest_set:
            self.digest = False
            return "NONE", None
        cands = [pending[i] for i in self.digest_set]
        return "INT", max(cands, key=lambda it: it["value"])["id"]

    def _on_feedback(self, fb):
        if fb["action"] != "NONE":
            self.digest_set.discard(fb["item_id"])


class GatePolicy(Policy):
    name = "Gate"

    def act(self, obs):
        pi = obs["pi"]
        elig = self._eligible(obs["items"], obs["t"])
        if not elig:
            return "NONE", None
        c = int(np.argmax(pi))
        if c == 0 and pi[0] >= 0.5:
            return "INT", _best_item(elig)["id"]
        if c == 1:
            return "AMB", _best_item(elig)["id"]
        return "NONE", None


class EUPolicy(Policy):
    name = "EU-lambda"

    def act(self, obs):
        if not obs["items"]:
            return "NONE", None
        pi = obs["pi"]
        Ep0 = P0 @ pi                      # (2,) E_pi[p0(a,s)]
        Ec0 = C0 @ pi                      # (2,) E_pi[c0(a,s)]
        hab = np.array([1.0 + HAB_COST * self.F, 1.0])
        best, best_u, best_id = 0.0, 0.0, None
        for it in obs["items"]:
            for ai, a in enumerate(ACTIONS):
                u = Ep0[ai] * it["value"] - self.cfg.lam * Ec0[ai] * hab[ai]
                if u > best_u:
                    best_u, best_id, best = u, it["id"], a
        if best_id is None or best_u <= 0:
            return "NONE", None
        return best, best_id


class CALMPolicy(Policy):
    """CALM and its variants; flags select the ablation.

    conformal : Gamma_t from split/ACI conformal sets (else pt = pi, DPP-style)
    cost_mode : "maxexp" (max of the robust charge and E_pi[c0]), "max" (robust,
                max over Gamma) or "expected" (E_pi[c0])
    oracle    : Gamma = {s_t}, one-hot pt, no query cost
    s_cal_cls : per-state calibration scores; if given, sets are class-conditional
                (Mondrian): state s enters Gamma when 1 - pi(s) <= q_s, with one
                ACI level per state updated only on labels of that state; if None,
                sets are marginal (one ACI level), the CALM-marg ablation
    uniform_sr: self-reports at the base rate r on every step (else targeted:
                r * cfg.q_hi when |Gamma_t| > 1 and r * cfg.q_lo otherwise)
    cold_start: start with an empty attention ledger (else Q_1 = cfg.q0 * V)
    recal     : personal recalibration, pi'(s) ~ pi(s) exp(b_s), with per-state
                logit offsets b fitted to the self-report labels (else pi' = pi)
    learn     : online uptake learning (ratio estimator of the INT and AMB uptake
                probabilities); CALM and its ablations learn, CALM-nolearn does not
    attrib    : uptake learning attributes each outcome to the states by their
                posterior given the outcome, "posterior" (online EM, used by CALM), or in
                proportion to the state probabilities, "prior" (ratio estimator,
                CALM-priorattr)
    price_floor: charge attention at the price max(Q_t, V) instead of Q_t, i.e. never below
                the unit exchange rate of net utility (the CALM family; off for CALM-nofloor
                and the baselines)
    escalation: credit an interruption only with the value that the ambient path would not
                deliver before the item's deadline (the CALM family; off for CALM-noesc,
                CALM-nofloor and the baselines)
    """

    def __init__(self, cfg, name, s_cal, *, conformal=True, cost_mode="maxexp",
                 use_H=True, use_amb=True, learn=False, aci_static=False,
                 uses_labels=True, oracle=False, s_cal_cls=None, uniform_sr=False,
                 cold_start=False, recal=True, attrib="posterior", price_floor=False,
                 escalation=False, report_rate=None, cost_learn=False, burden_rate=0.5,
                 cost_prior_sd=(0.5, 0.5)):
        super().__init__(cfg)
        self.name = name
        self.price_floor = bool(price_floor)
        self.escalation = bool(escalation)
        # Burden reports (cost_learn): after an interruption the user rates its disruption,
        # and the cost table is corrected by a Gaussian posterior over (intercept, slope).
        self.cost_learn = bool(cost_learn)
        self.burden_rate = float(burden_rate)
        # Fixed base self-report rate; None uses the rate passed by the simulator.
        self.report_rate = None if report_rate is None else float(report_rate)
        self.s_cal = np.sort(np.asarray(s_cal, dtype=float))
        self.conformal = bool(conformal)
        self.cost_mode = cost_mode
        self.use_H = bool(use_H)
        self.use_amb = bool(use_amb)
        self.learn = bool(learn)
        self.uses_labels = bool(uses_labels) and not oracle
        self.wants_burden = self.cost_learn and self.uses_labels
        if self.wants_burden:
            # The learned table can be as low as exp(-COST_CLIP) times the nominal one, so the
            # gate Q* = (V + H_max) v_max / c_min uses that smaller minimum cost (Lemma 1).
            self.query_gate = cfg.query_gate * math.exp(COST_CLIP)
        self.needs_oracle = bool(oracle)
        self.oracle = bool(oracle)
        self.has_gamma = self.conformal
        self.aci = ACI(cfg.alpha, cfg.gamma, static=aci_static)
        self.mondrian = s_cal_cls is not None
        if self.mondrian:
            self.s_cal_cls = [np.sort(np.asarray(c, dtype=float)) for c in s_cal_cls]
            self.aci_cls = [ACI(cfg.alpha, cfg.gamma, static=aci_static)
                            for _ in self.s_cal_cls]
        # Uptake ratio estimator: discounted successes A and habituation-weighted
        # exposures N (prior: 5 pseudo-exposures at nominal uptake p0).
        self.A = 5.0 * P0.copy()
        self.N = 5.0 * np.ones_like(P0)
        # Uncertainty-targeted self-reports: rate q_lo*r when Gamma_t is a singleton,
        # q_hi*r otherwise; ACI steps are inverse-propensity weighted by r / r_t.
        self.q_lo, self.q_hi = (1.0, 1.0) if uniform_sr else (float(cfg.q_lo), float(cfg.q_hi))
        # Warm start: initial ledger at the unit exchange rate (Q/V = 1).
        self.Q = 0.0 if cold_start else float(cfg.q0) * cfg.V
        self.recal = bool(recal) and self.uses_labels and self.conformal
        self.b = np.zeros(3)
        if attrib not in ("posterior", "prior"):
            raise ValueError(f"unknown attribution {attrib}")
        self.attrib = attrib
        self._pi_used = None
        self._qrate = None
        self._chat_chosen = 0.0
        self._pt = np.zeros(3)
        self.last = {}
        self._last_action = "NONE"
        self._hab_int = 1.0
        if self.cost_learn:
            self._cl_prec = np.diag(1.0 / np.square(np.asarray(cost_prior_sd, float)))
            self._cl_b = np.zeros(2)
            self._cl_mean = np.zeros(2)

    def _cost_table(self):
        """Believed interruption-cost table. Without burden learning, the module-level C0.

        With burden learning, the INT row is corrected: log(true/tabled) = m0 + m1 * load,
        with load 0, 0.5, 1 for calm, engaged and strained. Ambient costs get the intercept only.
        """
        if not self.wants_burden:
            return C0
        m = self._cl_mean
        load = np.array([0.0, 0.5, 1.0])
        C = C0.copy()
        C[0] = C0[0] * np.exp(np.clip(m[0] + m[1] * load, -COST_CLIP, COST_CLIP))
        C[1] = C0[1] * np.exp(np.clip(m[0], -COST_CLIP, COST_CLIP))
        return C

    def act(self, obs):
        pi = np.asarray(obs["pi"], dtype=float)
        if self.recal:
            pi = pi * np.exp(self.b)
            pi = pi / pi.sum()
        self._pi_used = pi
        if self.oracle:
            gamma = np.zeros(3, dtype=bool)
            gamma[int(obs["true_state"])] = True
            pt = gamma.astype(float)
        elif self.conformal and self.mondrian:
            q = np.array([conformal_quantile(c, a.alpha)
                          for c, a in zip(self.s_cal_cls, self.aci_cls)])
            gamma = (1.0 - np.asarray(pi)) <= q
            gamma[int(np.argmax(pi))] = True
            pt = np.where(gamma, pi, 0.0)
            pt = pt / pt.sum()
        elif self.conformal:
            q = conformal_quantile(self.s_cal, self.aci.alpha)
            gamma = conformal_set(pi, q)
            pt = np.where(gamma, pi, 0.0)
            pt = pt / pt.sum()
        else:
            gamma = np.ones(3, dtype=bool)
            pt = pi / pi.sum()
        self.last_gamma = gamma

        hab = np.array([1.0 + HAB_COST * self.F, 1.0])
        self._hab_int = float(hab[0])
        C0t = self._cost_table()
        if self.cost_mode == "maxexp":
            # Never below the robust charge (so the guarantees hold) and never below
            # the expected cost under the full belief (guards against set misses).
            belief = pt if self.oracle else pi
            chat = np.array([max(C0t[ai][gamma].max(), C0t[ai] @ belief) * hab[ai] for ai in range(2)])
        elif self.cost_mode == "max":
            chat = np.array([C0t[ai][gamma].max() * hab[ai] for ai in range(2)])
        else:
            chat = np.array([(C0t[ai] @ pi) * hab[ai] for ai in range(2)])

        phat = np.clip(self.A / self.N, 0.01, 0.99)
        h_int = math.exp(-HAB_UPTAKE * self.F)
        uh = np.array([(pt * phat[0]).sum() * h_int, (pt * phat[1]).sum()])

        H_eff = self.H if self.use_H else 0.0
        n_act = 2 if self.use_amb else 1
        self.last = {"gamma_size": int(gamma.sum()), "chat_int": chat[0],
                     "chat_amb": chat[1], "Q": self.Q, "H": H_eff}
        if not obs["items"]:
            self._chat_chosen = 0.0
            self._last_action = "NONE"
            return "NONE", None

        vals = np.array([it["value"] for it in obs["items"]])
        price = max(self.Q, self.cfg.V) if self.price_floor else self.Q
        J = (self.cfg.V + H_eff) * vals[:, None] * uh[None, :n_act] - price * chat[None, :n_act]
        if self.escalation and n_act == 2:
            J[:, 0] = self._escalated_int(obs["items"], uh, chat, price, H_eff)
        flat = int(np.argmax(J))
        i, ai = divmod(flat, n_act)
        if J.flat[flat] <= 0:
            self._chat_chosen = 0.0
            self._last_action = "NONE"
            return "NONE", None
        action = ACTIONS[ai]
        self._chat_chosen = float(chat[ai])
        self._pt = pt
        self.last["J"] = float(J.flat[flat])
        self._last_action = action
        return action, obs["items"][i]["id"]

    def _escalated_int(self, items, uh, chat, price, H_eff):
        """INT column of J under escalation (requires the ambient path, n_act == 2).

        Each interruption is credited only with the value the ambient path would not
        deliver before the item's deadline: the ambient cue's expected discounted uptake
        over the remaining steps K, net of the ambient attention charge, is subtracted.
        """
        W = self.cfg.V + H_eff
        kappa = price / W
        p = float(uh[1])
        rho = 1.0 - p
        col = np.empty(len(items))
        for i, it in enumerate(items):
            v = float(it["value"])
            dl = it["dl"]
            K = max(int(dl - it["age"]), 1)
            d = math.exp(-1.0 / dl)
            g = rho * d
            sv = (1.0 - g ** K) / (1.0 - g) if g < 1.0 else K
            sc = (1.0 - rho ** K) / (1.0 - rho) if rho < 1.0 else K
            C = max(v * p * sv - kappa * chat[1] * sc, 0.0)
            col[i] = W * uh[0] * max(v - C, 0.0) - price * chat[0]
        return col

    def query_rate(self, r):
        if self.report_rate is not None:
            r = self.report_rate
        if self.q_lo == 1.0 and self.q_hi == 1.0:
            self._qrate = r
        else:
            multi = self.last_gamma is not None and self.last_gamma.sum() > 1
            self._qrate = r * (self.q_hi if multi else self.q_lo)
        self._r_base = r
        if self.wants_burden and self._last_action == "INT":
            self._qrate = max(self._qrate, self.burden_rate)
        return self._qrate

    def _on_feedback(self, fb):
        if self.wants_burden and fb.get("burden") is not None and fb["label"] is not None:
            # Gaussian linear regression of log(burden / tabled cost) on (1, load of the state).
            s = int(fb["label"])
            x = np.array([1.0, [0.0, 0.5, 1.0][s]])
            z = math.log(fb["burden"]) - math.log(C0[0, s] * self._hab_int)
            sigma2 = BURDEN_SD ** 2
            self._cl_prec += np.outer(x, x) / sigma2
            self._cl_b += x * z / sigma2
            self._cl_mean = np.linalg.solve(self._cl_prec, self._cl_b)
        cfg = self.cfg
        a = fb["action"]
        chat_a = self._chat_chosen if a != "NONE" else 0.0
        # Ledger Q (cost-budget debt), charged with the self-report cost.
        self.Q = max(self.Q + chat_a + C_QUERY * (1.0 if fb["queried"] else 0.0) - cfg.B, 0.0)
        # Ledger H (help debt) with upper cap; track mass removed by the cap.
        if self.use_H:
            raw = self.H + cfg.rho * fb["arrived"] - fb["delivered"]
            self.H = min(max(raw, 0.0), cfg.Hmax)
            self.clipped_total += max(raw - cfg.Hmax, 0.0)
        # Uptake learning with ratio estimator (spec step 5); on for CALM.
        if self.learn and a != "NONE":
            ai = 0 if a == "INT" else 1
            h = math.exp(-HAB_UPTAKE * self.F) if a == "INT" else 1.0
            y = 1.0 if fb["y"] else 0.0
            self.A[ai] *= cfg.delta
            self.N[ai] *= cfg.delta
            w = self._pt
            if self.attrib == "posterior":
                # Online EM: weight each state by its posterior given the outcome y,
                # P(s | y) ~ pt(s) * (p_s h if y else 1 - p_s h), with p_s the current
                # estimate (before discounting, the ratio below is unchanged).
                ps = np.clip(self.A[ai] / self.N[ai], 0.01, 0.99)
                post = w * (ps * h if y else 1.0 - ps * h)
                if post.sum() > 0:
                    w = post / post.sum()
            # E[y | s] = p_s h, so sum(w*y) / sum(w*h) estimates p_s.
            self.A[ai] += w * y
            self.N[ai] += w * h
        # ACI update on self-report labels (spec step 7).
        if self.conformal and self.uses_labels and fb["label"] is not None:
            lab = int(fb["label"])
            err = 0 if self.last_gamma[lab] else 1
            w = 1.0
            if self._qrate and (self.q_lo != 1.0 or self.q_hi != 1.0):
                w = self._r_base / self._qrate
            if self.recal:
                # One IPW-weighted SGD step on the log-loss of pi' at the label.
                self.b += cfg.eta_b * w * (np.eye(3)[lab] - self._pi_used)
                self.b = np.clip(self.b - self.b.mean(), -3.0, 3.0)
            if self.mondrian:
                self.aci_cls[lab].update(err, weight=w)
            else:
                self.aci.update(err, weight=w)


class WDPolicy(Policy):
    """Prediction-set minimax rule, adapted from Wang and Dobriban (2026).

    Given the static split-conformal set C at miscoverage alpha, the action minimises
    L_C(a) = l_in(a) + alpha * max(l_out(a) - l_in(a), 0), with l_in the worst loss over
    C and l_out the worst loss over the states outside C (l_in when C is every state).
    Silence has loss 0. The loss of (item, action) is lam * c0 * habituation cost minus
    value * p0 * uptake factor, per state, as in EUPolicy.
    """
    name = "WD-minimax"
    has_gamma = True

    def __init__(self, cfg, s_cal):
        super().__init__(cfg)
        self.name = "WD-minimax"
        self.s_cal = np.sort(np.asarray(s_cal, dtype=float))

    def act(self, obs):
        pi = np.asarray(obs["pi"], dtype=float)
        q = conformal_quantile(self.s_cal, self.cfg.alpha)
        C = conformal_set(pi, q)
        self.last_gamma = C
        if not obs["items"]:
            return "NONE", None
        hab = [1.0 + HAB_COST * self.F, 1.0]
        h = [math.exp(-HAB_UPTAKE * self.F), 1.0]
        best_L, best_a, best_id = np.inf, None, None
        for it in obs["items"]:
            v = it["value"]
            for ai, a in enumerate(ACTIONS):
                loss = self.cfg.lam * C0[ai] * hab[ai] - v * P0[ai] * h[ai]
                l_in = loss[C].max()
                out = loss[~C]
                l_out = out.max() if out.size else l_in
                L = l_in + self.cfg.alpha * max(l_out - l_in, 0.0)
                if L < best_L:
                    best_L, best_a, best_id = L, a, it["id"]
        if best_id is None or best_L >= 0:
            return "NONE", None
        return best_a, best_id


class QuotaPolicy(Policy):
    """Hard attention quota, adapted from Zhang et al. (2026).

    The expected-utility rule of EUPolicy (with cfg.lam), restricted to requests whose
    expected attention cost still fits in today's quota B * T_STEPS. Once the day's
    spend reaches the quota, further requests are refused until start_day().
    """
    name = "Quota"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.name = "Quota"
        self.spent = 0.0
        self._pending_cost = 0.0

    def start_day(self):
        super().start_day()
        self.spent = 0.0
        self._pending_cost = 0.0

    def act(self, obs):
        self._pending_cost = 0.0
        if not obs["items"]:
            return "NONE", None
        pi = obs["pi"]
        Ep0 = P0 @ pi
        Ec0 = C0 @ pi
        hab = np.array([1.0 + HAB_COST * self.F, 1.0])
        quota = self.cfg.B * T_STEPS
        best_u, best_id, best_a, best_cost = -np.inf, None, None, 0.0
        for it in obs["items"]:
            for ai, a in enumerate(ACTIONS):
                cost = Ec0[ai] * hab[ai]
                if self.spent + cost > quota:
                    continue
                u = Ep0[ai] * it["value"] - self.cfg.lam * cost
                if u > best_u:
                    best_u, best_id, best_a, best_cost = u, it["id"], a, cost
        if best_id is None or best_u <= 0:
            return "NONE", None
        self._pending_cost = float(best_cost)
        return best_a, best_id

    def _on_feedback(self, fb):
        if fb["action"] != "NONE":
            self.spent += self._pending_cost


def make_policy(name, cfg, s_cal, *, lam=None, K=None, s_cal_cls=None):
    """Factory for every policy named in the spec (section 6).

    "CALM" is the main method: the conformal/ledger rule with online uptake learning
    (posterior attribution), the attention price floor, escalation, burden reports after
    interruptions and the learned correction of the cost table (cost_learn=True).
    "CALM-nocost" is CALM without burden reports (fixed nominal cost table): the previous
    main method. Every CALM ablation also learns (learn=True), floors the price, escalates
    and learns the cost table, so that each one differs from CALM in exactly one component,
    except "CALM-nolearn", which is CALM without uptake learning (the version used before
    uptake learning was added), "CALM-noesc", which is CALM without escalation (price floor
    kept), and "CALM-nofloor", which is CALM without the price floor, without escalation and
    without cost learning.
    ``lam`` is the EU lambda for "EU-lambda", "EU-net" (the net-tuned lambda) and
    "EU-adapt" (the budget-tuned lambda, used as the warm start of the online price).
    "WD-minimax" (prediction-set minimax rule, Wang and Dobriban 2026) takes the
    budget-tuned lambda; "Quota" (hard attention quota, Zhang et al. 2026) takes the
    net-tuned lambda. Both are baselines outside MAIN_POLICIES. The CALM family (CALM, its
    ablations, CALM-oracle and CALM-marg) floors the attention price at the unit exchange
    rate, max(Q_t, V) (price_floor=True). The CALM family also uses escalation=True
    (credit an interruption only with the value the ambient path would not deliver before
    the deadline). "CALM-noesc" is CALM without escalation (price floor kept). "CALM-nofloor"
    is CALM without the price floor, without escalation and without cost learning, with the
    self-report rate r = 0.01: the version pre-registered for the held-out dataset.
    EU-adapt and DPP-plugin are baselines and keep price_floor=False and escalation=False.
    """
    if name == "Push":
        return PushPolicy(cfg)
    if name.startswith("Batch-"):
        return BatchPolicy(cfg, K=int(name.split("-")[1]) if K is None else K)
    if name == "Gate":
        return GatePolicy(cfg)
    if name in ("EU-lambda", "EU-net"):
        # EU-net is the same rule with a lambda tuned for net utility (the caller passes it).
        p = EUPolicy(cfg)
        p.name = name
        p.cfg = PolicyConfig(**{**cfg.__dict__, "lam": lam if lam is not None else cfg.lam})
        return p
    if name == "WD-minimax":
        if lam is None:
            raise ValueError("WD-minimax needs the budget-tuned lambda (lam)")
        c2 = PolicyConfig(**{**cfg.__dict__, "lam": float(lam)})
        return WDPolicy(c2, s_cal)
    if name == "Quota":
        if lam is None:
            raise ValueError("Quota needs the net-tuned lambda (lam)")
        c2 = PolicyConfig(**{**cfg.__dict__, "lam": float(lam)})
        return QuotaPolicy(c2)
    if name == "EU-adapt":
        # EU with an online dual price (ledger on its expected cost, warm-started at the
        # budget-tuned lambda) and the online-EM uptake learner of CALM.
        if lam is None:
            raise ValueError("EU-adapt needs the budget-tuned lambda (lam)")
        c2 = PolicyConfig(**{**cfg.__dict__, "q0": float(lam)})
        return CALMPolicy(c2, name, s_cal, conformal=False, cost_mode="expected",
                          use_H=False, learn=True, uses_labels=False)
    if name == "DPP-plugin":
        return CALMPolicy(cfg, name, s_cal, conformal=False, cost_mode="expected",
                          use_H=False, learn=False, uses_labels=False)
    if name == "CALM-oracle":
        return CALMPolicy(cfg, name, s_cal, oracle=True, learn=True, price_floor=True,
                          escalation=True, cost_learn=True)
    if name == "CALM-marg":
        # Marginal conformal sets with a single ACI level (no per-state coverage).
        return CALMPolicy(cfg, name, s_cal, learn=True, price_floor=True, escalation=True,
                          cost_learn=True)
    if s_cal_cls is None:
        raise ValueError(f"{name} needs per-state calibration scores")
    # Every CALM-family policy floors the attention price at the unit exchange rate,
    # max(Q_t, V), and escalates, unless its entry overrides price_floor or escalation.
    variants = {
        # Main method: burden reports after interruptions and a learned correction of the cost table.
        "CALM": dict(learn=True, cost_learn=True),
        # CALM without burden reports (fixed nominal cost table): the previous main method.
        "CALM-nocost": dict(learn=True),
        # CALM without escalation (price floor kept).
        "CALM-noesc": dict(learn=True, escalation=False, cost_learn=True),
        # CALM without the price floor (Q_t/V may fall below 1) and without escalation:
        # the pre-registered version. No floor, no escalation, self-report rate 0.01, and
        # also no cost learning.
        "CALM-nofloor": dict(learn=True, price_floor=False, escalation=False,
                             report_rate=0.01),
        # CALM without uptake learning (the previous default).
        "CALM-nolearn": dict(learn=False, cost_learn=True),
        # Uptake learning with the ratio (prior-weighted) attribution instead of posterior.
        "CALM-priorattr": dict(learn=True, attrib="prior", cost_learn=True),
        "CALM-static": dict(aci_static=True, uses_labels=False, learn=True, cost_learn=True),
        "CALM-noH": dict(use_H=False, learn=True, cost_learn=True),
        "CALM-noAMB": dict(use_amb=False, learn=True, cost_learn=True),
        # The pure robust charge of the first versions.
        "CALM-maxcharge": dict(cost_mode="max", learn=True, cost_learn=True),
        # Isolates the conformal-robust charge: the ledger is charged E_pi[c0].
        "CALM-expcost": dict(cost_mode="expected", learn=True, cost_learn=True),
        "CALM-uniformSR": dict(uniform_sr=True, learn=True, cost_learn=True),
        "CALM-coldstart": dict(cold_start=True, learn=True, cost_learn=True),
        "CALM-norecal": dict(recal=False, learn=True, cost_learn=True),
    }
    if name in variants:
        kwargs = {"price_floor": True, "escalation": True, **variants[name]}
        return CALMPolicy(cfg, name, s_cal, s_cal_cls=s_cal_cls, **kwargs)
    raise ValueError(f"unknown policy {name}")


MAIN_POLICIES = ["Push", "Batch-60", "Gate", "EU-lambda", "EU-net", "EU-adapt", "DPP-plugin",
                 "CALM-static", "CALM", "CALM-nocost", "CALM-noesc", "CALM-nofloor",
                 "CALM-nolearn",
                 "CALM-priorattr",
                 "CALM-marg",
                 "CALM-uniformSR", "CALM-coldstart", "CALM-noH", "CALM-noAMB", "CALM-expcost",
                 "CALM-maxcharge", "CALM-norecal", "CALM-oracle"]
