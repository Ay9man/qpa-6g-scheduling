"""v2 replication: conformal URLLC reservation on top of QPA, for several forecasters.

Time split (slots): train [0, 21000) | val [21000, 26000) | calib [26000, 36000) | test [36000, n).
val: early stopping, EWMA alpha, and sigma for the QPA-Mu margin.
calib: conformal calibration (split) and warm-up (online).
Scenario 'drift': the URLLC process changes in the middle of the test split.

Usage: python run_seed_v2.py --seed 0 [--scenario base|drift] [--n 100000] [--out results_v4]
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import bayes
from traffic import generate
from models import NETS, train_net, predict_net, fit_ar, predict_ar
from scheduler import R, demand_matching, fp_normalized, maxweight, simulate
from conformal import split_margin, online_margins
from run_seed import ewma, EWMA_ALPHAS, WINDOW

T_TRAIN, T_VAL, T_CAL = 21000, 26000, 36000
LOADS = [0.6, 0.7, 0.8, 0.9, 1.0]
MAIN_LOAD = 0.9
ALPHAS = [0.01, 0.001]
KAPPA = 2.0
KAPPA_SWEEP = [0.5 * k for k in range(13)]          # 0 ... 6, QPA-Mu at MAIN_LOAD
ETA_REL = {0.01: 0.05, 0.001: 0.5}   # step = ETA_REL[alpha]*std(calib scores), i.e. 5e-4*std/alpha; tuned on held-out seed 100
NETS_V2 = ['LSTM', 'Transformer']
MISS_KEEP = ('EWMA', 'Transformer')                  # per-slot miss series kept for these


def with_urllc(p, upper):
    q = p.copy()
    q[:, 0] = upper
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--scenario', default='base', choices=['base', 'drift'])
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--out', default='results_v4')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out) / args.scenario / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    n = args.n
    drift_at = T_CAL + (n - T_CAL) // 2 if args.scenario == 'drift' else None
    a = generate(n, args.seed, drift_at=drift_at)
    mean, std = a[:T_TRAIN].mean(0), np.maximum(a[:T_TRAIN].std(0), 1.)
    z = ((a - mean) / std).astype(np.float32)
    idx = np.arange(WINDOW, n)
    x = np.stack([z[t - WINDOW:t] for t in idx])
    y = z[idx]
    tr, va = idx < T_TRAIN, (idx >= T_TRAIN) & (idx < T_VAL)
    ca, te = (idx >= T_VAL) & (idx < T_CAL), idx >= T_CAL
    truth = a[idx[te]]

    full = {}  # one-step forecast for every window index (aligned with idx)
    cand = {al: ewma(a, np.full(3, al)) for al in EWMA_ALPHAS}
    best = np.array([min(EWMA_ALPHAS, key=lambda al: ((cand[al][idx[va], c] - a[idx[va], c])**2).mean())
                     for c in range(3)])
    full['EWMA'] = ewma(a, best)[idx]
    coefs = fit_ar(a[:T_TRAIN], WINDOW)
    full['AR(10)'] = predict_ar(coefs, np.stack([a[t - WINDOW:t] for t in idx]))
    for name in NETS_V2:
        torch.manual_seed(args.seed)
        net = NETS[name]()
        hist = train_net(net, x[tr], y[tr], x[va], y[va], epochs=args.epochs)
        full[name] = predict_net(net, x) * std + mean
        print(f'seed {args.seed} {name}: {len(hist)} epochs, best val {min(hist):.4f}', flush=True)
    full['Bayes'] = bayes.forecast(a)[idx]   # true pre-drift parameters (not told about drift)
    full = {k: np.maximum(v, 0) for k, v in full.items()}
    np.savez_compressed(out / 'forecasts.npz', a=a, idx=idx, **{k.replace('(', '_').replace(')', ''): v for k, v in full.items()})

    need = (truth.mean(0) / R).sum()
    zero = np.zeros_like(truth)
    pol = [('Reactive', 'none', '', None, demand_matching, zero),
           ('MaxWeight', 'none', '', None, maxweight, zero),
           ('FP-norm', 'Transformer', '', None, fp_normalized, full['Transformer'][te])]
    info, miss_series = {}, {}
    for name, f in full.items():
        p = f[te]
        sc_cal = a[idx[ca], 0] - f[ca, 0]
        sigma = np.sqrt(((f[va] - a[idx[va]])**2).mean(0))
        info[name] = dict(sigma_bits=sigma.tolist(), score_std=float(sc_cal.std()),
                          rmse_test=np.sqrt(((p - truth)**2).mean(0)).tolist())
        pol.append(('QPA', name, '', None, demand_matching, p))
        pol.append(('QPA-Mu', name, KAPPA, None, demand_matching, with_urllc(p, p[:, 0] + KAPPA * sigma[0])))
        sc_test = truth[:, 0] - p[:, 0]
        for al in ALPHAS:
            q = split_margin(sc_cal, al)
            pol.append(('QPA-SC', name, '', al, demand_matching, with_urllc(p, p[:, 0] + q)))
            eta = ETA_REL[al] * sc_cal.std()
            q_on = online_margins(np.concatenate([sc_cal, sc_test]), al, q, eta)[len(sc_cal):]
            pol.append(('QPA-OC', name, '', al, demand_matching, with_urllc(p, p[:, 0] + q_on)))
            info[name][f'split_q_{al}'] = float(q)
            info[name][f'online_q_mean_{al}'] = float(q_on.mean())

    rows = []
    for rho in LOADS:
        B = need / rho
        for method, fc, kappa, al, policy, p in pol:
            keep = rho == MAIN_LOAD and fc in MISS_KEEP and method != 'QPA'
            m = simulate(truth, p, policy, B, keep_miss=keep)
            if keep:
                miss_series[f'{method}|{fc}|{al}'] = m.pop('miss')
            rows.append(dict(seed=args.seed, scenario=args.scenario, load=rho, method=method,
                             forecaster=fc, alpha=al, kappa=kappa, **m))
    B = need / MAIN_LOAD
    for name, f in full.items():
        p = f[te]
        sigma_u = info[name]['sigma_bits'][0]
        for k in KAPPA_SWEEP:
            m = simulate(truth, with_urllc(p, p[:, 0] + k * sigma_u), demand_matching, B)
            rows.append(dict(seed=args.seed, scenario=args.scenario, load=MAIN_LOAD,
                             method='sweep-Mu', forecaster=name, alpha=None, kappa=k, **m))

    (out / 'schedule.json').write_text(json.dumps(rows, indent=1))
    (out / 'info.json').write_text(json.dumps(dict(info=info, ewma_alpha=best.tolist(), drift_at=drift_at,
                                                   n=n, runtime_s=time.time() - t_start), indent=1))
    np.savez_compressed(out / 'miss.npz', **miss_series)
    print(f'seed {args.seed} {args.scenario} done in {time.time() - t_start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
