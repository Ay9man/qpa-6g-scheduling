"""Synthetic multi-service traffic in bits per 1 ms slot. Column order: URLLC, eMBB, mMTC."""
import numpy as np

CLASSES = ['URLLC', 'eMBB', 'mMTC']

# Model parameters (shared with the known-model Bayes forecaster in bayes.py).
U_PKT_BITS, U_RATE, U_P_ON, U_P_OFF = 2048, (6., 40.), 0.01, 0.05
E_BASE, E_AMP, E_PERIOD, E_PHI, E_SD = 180000., 60000., 2000., 0.95, 30000.
M_DEVICES, M_PKT_BITS, M_P, M_P_STORM, M_Q_STORM, M_LEN = 360, 1024, 0.01, 0.08, 0.002, (10, 30)


def embb_trend(t):
    return E_BASE + E_AMP * np.sin(2 * np.pi * np.asarray(t) / E_PERIOD)


def generate(n, seed):
    r = np.random.default_rng(seed)
    t = np.arange(n)

    # URLLC: two-state Markov-modulated Poisson process (MMPP), 256-byte packets.
    # Normal state 6 pkt/slot, burst state 40 pkt/slot; mean burst length 20 slots.
    burst = np.zeros(n, bool)
    s = False
    for k in range(n):
        s = (r.random() >= U_P_OFF) if s else (r.random() < U_P_ON)
        burst[k] = s
    u = r.poisson(np.where(burst, U_RATE[1], U_RATE[0])) * U_PKT_BITS

    # eMBB: slow periodic trend (period 2 s) plus AR(1) fluctuation, std 30 kbit.
    noise = np.zeros(n)
    x = 0.
    for k in range(n):
        x = E_PHI * x + r.normal(0, E_SD * np.sqrt(1 - E_PHI**2))
        noise[k] = x
    e = np.maximum(0, embb_trend(t) + noise)

    # mMTC: 360 devices, 128-byte reports, activation 1%; correlated alarm storms
    # (10-30 slots at 8%) start with probability 0.002 per slot.
    p = np.full(n, M_P)
    k = 0
    while k < n:
        if r.random() < M_Q_STORM:
            L = int(r.integers(M_LEN[0], M_LEN[1] + 1))
            p[k:k + L] = M_P_STORM
            k += L
        else:
            k += 1
    m = r.binomial(M_DEVICES, p) * M_PKT_BITS

    return np.column_stack([u, e, m]).astype(np.float64)
