import math, numpy as np
from calm.policies import CALMPolicy, EUPolicy, PolicyConfig, ACTIONS
from calm.env import C0, P0, HAB_COST, HAB_UPTAKE, V_MAX
from calm.simulate import run_subject

def trans(h):
    T = np.full((3, 3), h / 2.0); np.fill_diagonal(T, 1.0 - h); return T

class Filter:
    """Forward filter: b_t ~ (T' b_{t-1}) * pi_t^beta; a label resets b to one-hot."""
    def __init__(self, h=0.04, beta=0.5):
        self.T = trans(h); self.beta = beta; self.b = np.ones(3) / 3
    def step(self, pi):
        pred = self.T.T @ self.b
        b = pred * np.power(np.clip(pi, 1e-6, 1), self.beta)
        self.b = b / b.sum(); return self.b
    def label(self, s):
        self.b = np.eye(3)[s].copy()

class EUFilt(EUPolicy):
    name = "EU-filt"
    def __init__(self, cfg, h=0.04, beta=0.5):
        super().__init__(cfg); self.f = Filter(h, beta)
    def act(self, obs):
        b = self.f.step(np.asarray(obs["pi"], float))
        return super().act({**obs, "pi": b})

class CALMF(CALMPolicy):
    """CALM on a filtered belief, with optional decision-driven check-ins."""
    def __init__(self, cfg, name, s_cal, *, h=0.04, beta=0.5, filt=True, checkin=False,
                 vq=3.0, gap=10, cap=12, **kw):
        super().__init__(cfg, name, s_cal, **kw)
        self.f = Filter(h, beta); self.filt = filt; self.checkin = checkin
        self.vq, self.gap, self.cap = vq, gap, cap
        self.since = 10**6; self.nci = 0; self._want = False
    def start_day(self):
        super().start_day(); self.nci = 0
    def act(self, obs):
        pi = np.asarray(obs["pi"], float)
        if self.recal:
            pi = pi * np.exp(self.b); pi = pi / pi.sum()
        if self.filt:
            bel = self.f.step(pi)
            # feed the filtered belief to the base class with recal disabled for this call
            r0 = self.recal; self.recal = False
            a = super().act({**obs, "pi": bel}); self.recal = r0
            self._pi_used = pi
        else:
            a = super().act(obs)
        self.since += 1
        # check-in: ambiguous set, a valuable item is pending, CALM did not interrupt
        vmax = max([it["value"] for it in obs["items"]], default=0.0)
        self._want = (self.checkin and self.last_gamma.sum() > 1 and vmax >= self.vq
                      and a[0] != "INT" and self.since >= self.gap and self.nci < self.cap)
        return a
    def query_rate(self, r):
        q = super().query_rate(r)
        if self._want:
            self._qrate = 1.0; self._r_base = r; return 1.0
        return q
    def _on_feedback(self, fb):
        super()._on_feedback(fb)
        if fb["label"] is not None:
            if self.filt: self.f.label(int(fb["label"]))
            if self._qrate == 1.0: self.nci += 1
            self.since = 0

def pava_dec(y, w):
    """Weighted least-squares projection of y onto non-increasing sequences."""
    blocks = [[float(y[i]), float(w[i]), 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0] - 1e-12:
            a, b = blocks[i], blocks[i + 1]
            wt = a[1] + b[1]; blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / wt, wt, a[2] + b[2]]
            del blocks[i + 1]; i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, _, n in blocks: out += [v] * n
    return np.array(out)

class CALMIso(CALMPolicy):
    """CALM-adapt whose learned uptake is projected to be non-increasing in strain."""
    def __init__(self, cfg, name, s_cal, prior_n=5.0, **kw):
        super().__init__(cfg, name, s_cal, learn=True, **kw)
        self.A = prior_n * P0.copy(); self.N = prior_n * np.ones_like(P0)
    def _on_feedback(self, fb):
        super()._on_feedback(fb)
        if fb["action"] != "NONE":
            ai = 0 if fb["action"] == "INT" else 1
            p = self.A[ai] / self.N[ai]
            q = pava_dec(p, self.N[ai])
            self.A[ai] = q * self.N[ai]
