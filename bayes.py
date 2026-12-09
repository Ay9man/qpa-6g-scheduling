"""Known-model (Bayes) one-step forecasts: E[A(t) | A(0..t-1)] under the true traffic model.

URLLC: forward filter of the two-state MMPP. eMBB: known trend + AR(1) on the
residual (clipping at 0 ignored; it is negligible). mMTC: forward filter over
{normal} plus every (storm length L, age a) state of the storm process.
"""
import numpy as np
from scipy.stats import binom, poisson
from traffic import (U_PKT_BITS, U_RATE, U_P_ON, U_P_OFF, E_PHI, embb_trend,
                     M_DEVICES, M_PKT_BITS, M_P, M_P_STORM, M_Q_STORM, M_LEN)


def urllc(a):
    counts = np.rint(a / U_PKT_BITS).astype(int)
    T = np.array([[1 - U_P_ON, U_P_ON], [U_P_OFF, 1 - U_P_OFF]])
    rate = np.array(U_RATE)
    f = np.array([1., 0.])          # state before slot 0 is normal
    out = np.zeros(len(a))
    for t, c in enumerate(counts):
        prior = f @ T
        out[t] = prior @ rate * U_PKT_BITS
        post = prior * poisson.pmf(c, rate)
        f = post / post.sum() if post.sum() > 0 else prior
    return out


def embb(a):
    t = np.arange(len(a))
    trend = embb_trend(t)
    out = trend.copy()
    out[1:] += E_PHI * (a[:-1] - trend[:-1])
    return np.maximum(out, 0)


def mmtc(a):
    counts = np.rint(a / M_PKT_BITS).astype(int)
    lengths = np.arange(M_LEN[0], M_LEN[1] + 1)
    nL, amax = len(lengths), M_LEN[1]
    valid = np.arange(1, amax + 1)[None, :] <= lengths[:, None]   # (L, age) with age <= L
    at_end = np.arange(1, amax + 1)[None, :] == lengths[:, None]
    f_n, f_s = 1., np.zeros((nL, amax))
    out = np.zeros(len(a))
    like_n_all = binom.pmf(counts, M_DEVICES, M_P)
    like_s_all = binom.pmf(counts, M_DEVICES, M_P_STORM)
    for t in range(len(a)):
        free = f_n + f_s[at_end].sum()          # mass at a decision slot
        p_n = free * (1 - M_Q_STORM)
        p_s = np.zeros_like(f_s)
        p_s[:, 0] = free * M_Q_STORM / nL
        p_s[:, 1:] = np.where(at_end[:, :-1], 0., f_s[:, :-1])
        p_s *= valid
        storm = p_s.sum()
        out[t] = M_DEVICES * M_PKT_BITS * (p_n * M_P + storm * M_P_STORM) / (p_n + storm)
        f_n, f_s = p_n * like_n_all[t], p_s * like_s_all[t]
        z = f_n + f_s.sum()
        if z > 0:
            f_n, f_s = f_n / z, f_s / z
        else:
            f_n, f_s = p_n, p_s
    return out


def forecast(a):
    """a: (n, 3) arrivals. Returns (n, 3) one-step-ahead Bayes forecasts."""
    return np.column_stack([urllc(a[:, 0]), embb(a[:, 1]), mmtc(a[:, 2])])
