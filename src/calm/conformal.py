"""Split conformal sets (LAC score) and adaptive conformal inference (ACI).

LAC nonconformity score of a calibration window with true state s and
classifier probabilities pi is ``1 - pi(s)``.
"""

import math

import numpy as np


def conformal_quantile(sorted_scores, alpha):
    """Finite-sample split-conformal threshold at level ``1 - alpha``.

    Returns the ``ceil((n+1)(1-alpha))``-th smallest calibration score. If that
    rank exceeds ``n`` (or ``alpha <= 0``) the threshold is ``+inf`` (full set);
    if the rank is below 1 (``alpha >= 1``) it is ``-inf`` (empty set before the
    argmax is forced in).
    """
    n = len(sorted_scores)
    if alpha <= 0:
        return np.inf
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    if k > n:
        return np.inf
    if k < 1:
        return -np.inf
    return float(sorted_scores[k - 1])


def conformal_set(pi, q):
    """Boolean mask of states with ``1 - pi(s) <= q``; the argmax is always included."""
    pi = np.asarray(pi, dtype=float)
    mask = (1.0 - pi) <= q
    mask[int(np.argmax(pi))] = True
    return mask


class ACI:
    """Adaptive conformal level (spec step 7).

    ``alpha_{t+1} = alpha_t + gamma * (target - err_t)`` on steps where a
    self-report label arrives, with ``err_t = 1[s_t not in Gamma_t]``.
    With ``static=True`` the level is frozen (split conformal with fixed alpha).
    """

    def __init__(self, target, gamma, static=False):
        self.target = float(target)
        self.gamma = float(gamma)
        self.static = bool(static)
        self.alpha = float(target)

    def update(self, err, weight=1.0):
        """ACI step; ``weight`` is the inverse-propensity factor r / r_t of the report."""
        if self.static:
            return
        self.alpha = self.alpha + self.gamma * float(weight) * (self.target - float(err))
