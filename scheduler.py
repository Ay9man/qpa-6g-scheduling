"""Class-level bandwidth allocation policies and a FIFO fluid-queue simulator.

Slot timing: at the start of slot t the scheduler sees the backlog Q(t) and a
forecast of A(t). Then A(t) arrives and may be served in the same slot.
Delay of a bit = service slot - arrival slot (in 1 ms TTIs). Bits whose delay
would exceed the class budget are dropped (deadline violation).
"""
from collections import deque
import numpy as np

SNR_DB = np.array([12., 18., 8.])
EFF = np.log2(1 + 10**(SNR_DB / 10))      # bit/s/Hz per class
DT = 1e-3                                  # slot length, s
R = EFF * DT                               # bits per Hz per slot
DEADLINE = np.array([0, 50, 200])          # max queueing delay, slots (URLLC: same slot)
W = np.array([3., 2., 1.])                 # priority weights URLLC > eMBB > mMTC
U_PKT = 2048                               # URLLC packet size, bits (traffic.U_PKT_BITS)


def paper_rule(pred, q, B):
    """Manuscript rule: B_i proportional to w_i * predicted arrivals (ignores queue)."""
    s = W * np.maximum(pred, 0)
    return B * (s / s.sum() if s.sum() > 0 else np.ones(3) / 3)


def demand_matching(pred, q, B):
    """Proposed queue-aware predictive allocation (QPA).

    need_i = (Q_i + Ahat_i) / r_i is the bandwidth that clears backlog plus
    forecast arrivals. If all needs fit, each class gets its need and the
    surplus is shared by priority weight (a margin against forecast error).
    Otherwise URLLC (1-slot budget) is served first and eMBB/mMTC share the
    remainder in proportion to w_i * need_i. For the margin variant the caller
    passes Ahat + kappa * sigma, sigma being the forecaster's validation RMSE.
    """
    need = (q + np.maximum(pred, 0)) / R
    tot = need.sum()
    if tot <= B:
        return need + (B - tot) * W / W.sum()
    b = np.zeros(3)
    b[0] = min(need[0], B)
    s = W[1:] * need[1:]
    b[1:] = (B - b[0]) * (s / s.sum() if s.sum() > 0 else np.ones(2) / 2)
    return b


def equal_split(pred, q, B):
    return np.full(3, B / 3)


# ---- Ablations and extra baselines (reviewer request R-1, R-2) ----

def fp_normalized(pred, q, B):
    """Forecast-proportional on bandwidth need: B_i proportional to w_i * Ahat_i / r_i (no backlog)."""
    s = W * np.maximum(pred, 0) / R
    return B * (s / s.sum() if s.sum() > 0 else np.ones(3) / 3)


def need_proportional(pred, q, B):
    """B_i proportional to w_i * n_i with n_i = (Q_i + Ahat_i)/r_i: QPA's need without its two-branch rule."""
    s = W * (q + np.maximum(pred, 0)) / R
    return B * (s / s.sum() if s.sum() > 0 else np.ones(3) / 3)


def make_qpa(use_queue=True, surplus='weighted', overload='urllc_first'):
    """QPA variants for the ablation; make_qpa() equals demand_matching."""
    share = W / W.sum() if surplus == 'weighted' else np.ones(3) / 3

    def policy(pred, q, B):
        need = ((q if use_queue else 0.) + np.maximum(pred, 0)) / R
        tot = need.sum()
        if tot <= B:
            return need + (B - tot) * share
        if overload == 'proportional':
            s = W * need
            return B * s / s.sum()
        b = np.zeros(3)
        b[0] = min(need[0], B)
        s = W[1:] * need[1:]
        b[1:] = (B - b[0]) * (s / s.sum() if s.sum() > 0 else np.ones(2) / 2)
        return b
    return policy


def maxweight(pred, q, B):
    """Reactive MaxWeight for linear rates: fill backlogs in order of w_i * r_i, leftover by w_i."""
    b = np.zeros(3)
    left = B
    for i in np.argsort(-(W * R)):
        b[i] = min(q[i] / R[i], left)
        left -= b[i]
    return b + left * W / W.sum()


def simulate(arr, pred, policy, B, keep_trace=False, keep_miss=False):
    n = len(arr)
    cap_u = np.zeros(n)
    queues = [deque() for _ in range(3)]
    backlog = np.zeros(3)
    served = np.zeros(3)
    dropped = np.zeros(3)
    hist = [np.zeros(d + 1) for d in DEADLINE]  # bit-weighted delay histogram
    qtrace = np.zeros((n, 3)) if keep_trace else None
    btrace = np.zeros((n, 3)) if keep_trace else None
    for t in range(n):
        b = policy(pred[t], backlog.copy(), B)
        cap = b * R
        cap_u[t] = cap[0]
        if keep_trace:
            qtrace[t] = backlog
            btrace[t] = b
        for i in range(3):
            dq = queues[i]
            if arr[t, i] > 0:
                dq.append([t, arr[t, i]])
                backlog[i] += arr[t, i]
            c = cap[i]
            while c > 1e-9 and dq:
                a, bits = dq[0]
                s = min(bits, c)
                hist[i][t - a] += s
                c -= s
                backlog[i] -= s
                served[i] += s
                if s >= bits - 1e-9:
                    dq.popleft()
                else:
                    dq[0][1] = bits - s
            while dq and t - dq[0][0] >= DEADLINE[i]:
                dropped[i] += dq[0][1]
                backlog[i] -= dq[0][1]
                dq.popleft()
    offered = arr.sum(0)
    residual = np.array([sum(c[1] for c in dq) for dq in queues])
    assert np.allclose(offered, served + dropped + residual, rtol=1e-6)
    mean_delay = np.array([(h * np.arange(len(h))).sum() / max(h.sum(), 1) for h in hist])
    p99 = np.array([np.searchsorted(np.cumsum(h) / max(h.sum(), 1), .99) for h in hist])
    ratio = served / np.maximum(offered, 1)
    thr = served.sum() / (n * DT)
    out = dict(
        throughput_Mbps=thr / 1e6,
        spectral_eff=thr / B,
        drop_ratio=(dropped / np.maximum(offered, 1)).tolist(),
        delivery_ratio=ratio.tolist(),
        mean_delay_ms=(mean_delay * DT * 1e3).tolist(),
        p99_delay_ms=(p99 * DT * 1e3).tolist(),
        jain_delivery=float(ratio.sum()**2 / (3 * (ratio**2).sum())),
    )
    # URLLC per-packet loss. URLLC has a 0-slot budget, so its queue is empty at each
    # slot start and slot t serves min(A_u(t), capacity) bits of that slot's packets.
    n_pkt = np.rint(arr[:, 0] / U_PKT)
    ok_pkt = np.minimum(np.floor(np.minimum(arr[:, 0], cap_u) / U_PKT + 1e-9), n_pkt)
    lost = n_pkt - ok_pkt
    out['urllc_pkt_loss'] = float(lost.sum() / max(n_pkt.sum(), 1))
    out['urllc_slot_miss'] = float((lost > 0).mean())
    out['urllc_res_MHz'] = float(cap_u.mean() / R[0] / 1e6)
    if keep_miss:
        out['miss'] = lost > 0
    if keep_trace:
        out['trace'] = dict(queue=qtrace, bandwidth=btrace)
    return out
