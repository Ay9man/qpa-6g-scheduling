"""Conformal upper limits for next-slot URLLC arrivals (v2).

Score: s(t) = A_u(t) - Ahat_u(t), the forecaster's under-prediction in bits.
The URLLC reservation uses the limit U(t) = Ahat_u(t) + q, so a slot misses only if s(t) > q.

split_margin  : q is the conformal (1 - alpha) quantile of the scores on a held-out
                calibration set. Coverage P(s > q) <= alpha if scores are exchangeable.
online_margins: q(t) is updated after every slot by quantile tracking
                (Angelopoulos, Candes, Tibshirani, "Conformal PID control", NeurIPS 2023),
                q(t+1) = q(t) + eta * (miss(t) - alpha).
                The long-run miss rate tends to alpha for any score sequence, so it
                also works when traffic changes. Cohen et al. (IEEE SPL 2023) use the
                same online-conformal principle for URLLC slot allocation.
"""
import numpy as np


def split_margin(scores, alpha):
    """Conformal (1 - alpha) quantile of calibration scores (finite-sample corrected)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:  # too few calibration points for this alpha: no finite limit
        return np.inf
    return s[k - 1]


def online_margins(scores, alpha, q0, eta):
    """Margin used in each slot. q[t] is fixed before slot t; scores[t] is seen after it."""
    scores = np.asarray(scores, float)
    q = np.empty(len(scores))
    cur = float(q0)
    for t, s in enumerate(scores):
        q[t] = cur
        cur += eta * ((s > cur) - alpha)
    return q
