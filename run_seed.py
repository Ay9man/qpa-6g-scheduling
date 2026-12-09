"""One independent replication: generate traffic, train forecasters, run schedulers."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import bayes
from traffic import generate
from models import NETS, train_net, predict_net, fit_ar, predict_ar
from scheduler import (R, paper_rule, demand_matching, equal_split, simulate, fp_normalized,
                       need_proportional, make_qpa, maxweight)

WINDOW = 10
LOADS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TRACE_LOAD = 0.9
KAPPA = 2.0  # forecast-error margin multiplier for QPA-M
KAPPA_SWEEP = [round(.25 * k, 2) for k in range(17)]  # 0, 0.25, ..., 4
EWMA_ALPHAS = [.05, .1, .2, .3, .5, .7, .9, 1.]
URLLC_ONLY = np.array([1., 0., 0.])


def ewma(a, alpha):
    """One-step EWMA forecast per class; alpha is a length-3 array."""
    out = np.zeros_like(a)
    out[0] = a[0]
    for t in range(1, len(a)):
        out[t] = alpha * a[t - 1] + (1 - alpha) * out[t - 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, default=30000)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--out', default='results')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out) / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)

    a = generate(args.n, args.seed)
    n = len(a)
    end_train, end_val = int(.7 * n), int(.85 * n)
    mean, std = a[:end_train].mean(0), np.maximum(a[:end_train].std(0), 1.)
    z = ((a - mean) / std).astype(np.float32)
    idx = np.arange(WINDOW, n)
    x = np.stack([z[t - WINDOW:t] for t in idx])
    y = z[idx]
    tr, va, te = idx < end_train, (idx >= end_train) & (idx < end_val), idx >= end_val
    truth = a[idx[te]]
    raw_windows = np.stack([a[t - WINDOW:t] for t in idx[te]])

    val_truth = a[idx[va]]
    preds, histories, train_time, params, sigma = {}, {}, {}, {}, {}

    def val_rmse(p):
        return np.sqrt(((p - val_truth)**2).mean(0))

    def add_series(name, full):
        """Register a forecaster given its one-step forecast for every slot."""
        preds[name] = np.maximum(full[idx[te]], 0)
        sigma[name] = val_rmse(np.maximum(full[idx[va]], 0))

    # Static reservation: training mean (a statistical, non-learned baseline).
    add_series('Mean', np.tile(mean, (n, 1)))
    # EWMA with the per-class alpha that minimizes validation MSE.
    cand = {al: ewma(a, np.full(3, al)) for al in EWMA_ALPHAS}
    best = np.array([min(EWMA_ALPHAS, key=lambda al: ((cand[al][idx[va], c] - val_truth[:, c])**2).mean())
                     for c in range(3)])
    add_series('EWMA', ewma(a, best))
    add_series('Persistence', np.vstack([a[:1], a[:-1]]))
    t0 = time.time()
    coefs = fit_ar(a[:end_train], WINDOW)
    preds['AR(10)'] = np.maximum(predict_ar(coefs, raw_windows), 0)
    train_time['AR(10)'] = time.time() - t0
    sigma['AR(10)'] = val_rmse(np.maximum(predict_ar(
        coefs, np.stack([a[t - WINDOW:t] for t in idx[va]])), 0))
    for name, cls in NETS.items():
        torch.manual_seed(args.seed)
        net = cls()
        params[name] = sum(p.numel() for p in net.parameters())
        t0 = time.time()
        histories[name] = train_net(net, x[tr], y[tr], x[va], y[va], epochs=args.epochs)
        train_time[name] = time.time() - t0
        preds[name] = np.maximum(predict_net(net, x[te]) * std + mean, 0)
        sigma[name] = val_rmse(np.maximum(predict_net(net, x[va]) * std + mean, 0))
        torch.save(net.state_dict(), out / f'{name}.pt')
        print(f'seed {args.seed} {name}: {len(histories[name])} epochs, '
              f'best val {min(histories[name]):.4f}, {train_time[name]:.0f}s', flush=True)
    # Known-model ceiling: uses the full past and the true model parameters.
    add_series('Bayes', bayes.forecast(a))
    preds['Oracle'] = truth.copy()
    sigma['Oracle'] = np.zeros(3)

    forecast = {}
    test_std = truth.std(0)
    for name, p in preds.items():
        err = p - truth
        forecast[name] = dict(
            rmse_bits=np.sqrt((err**2).mean(0)).tolist(),
            mae_bits=np.abs(err).mean(0).tolist(),
            nrmse=(np.sqrt((err**2).mean(0)) / test_std).tolist(),
            mse_standardized=float((((err) / std)**2).mean()))

    # Offered load rho = mean bandwidth needed (empirical, test split of this seed) / B_total.
    # Sweeping B is equivalent to scaling all traffic and buffers by the same factor.
    need = (truth.mean(0) / R).sum()
    zero = np.zeros_like(truth)
    policies = [('Equal split', 'none', equal_split, zero),
                ('Reactive (queue only)', 'none', demand_matching, zero),
                ('MaxWeight', 'none', maxweight, zero)]
    for name, p in preds.items():
        policies.append((f'FP + {name}', name, paper_rule, p))
        policies.append((f'QPA + {name}', name, demand_matching, p))
        policies.append((f'QPA-M + {name}', name, demand_matching, p + KAPPA * sigma[name]))
        policies.append((f'QPA-Mu + {name}', name, demand_matching, p + KAPPA * sigma[name] * URLLC_ONLY))
    p_tf = preds['Transformer']
    policies += [('FP-norm + Transformer', 'Transformer', fp_normalized, p_tf),
                 ('Need-prop + Transformer', 'Transformer', need_proportional, p_tf),
                 ('QPA-noQ + Transformer', 'Transformer', make_qpa(use_queue=False), p_tf),
                 ('QPA-eqS + Transformer', 'Transformer', make_qpa(surplus='equal'), p_tf),
                 ('QPA-propO + Transformer', 'Transformer', make_qpa(overload='proportional'), p_tf)]
    rows, traces = [], {}
    keep_labels = ('Reactive (queue only)', 'FP + Transformer', 'QPA + Transformer',
                   'QPA-M + Transformer', 'Equal split')
    for rho in LOADS:
        B = need / rho
        for label, predictor, policy, p in policies:
            keep = rho == TRACE_LOAD and label in keep_labels
            m = simulate(truth, p, policy, B, keep_trace=keep)
            if keep:
                traces[label] = m.pop('trace')
            rows.append(dict(seed=args.seed, load=rho, bandwidth_MHz=B / 1e6,
                             policy=label, predictor=predictor, **m))

    # Margin sweep at rho = 0.9: margin on all classes ('all') or on URLLC only ('urllc').
    B = need / TRACE_LOAD
    for name, p in preds.items():
        if name == 'Oracle':
            continue
        for scope, mask in (('all', np.ones(3)), ('urllc', URLLC_ONLY)):
            for k in KAPPA_SWEEP:
                m = simulate(truth, p + k * sigma[name] * mask, demand_matching, B)
                rows.append(dict(seed=args.seed, load=TRACE_LOAD, bandwidth_MHz=B / 1e6,
                                 policy=f'sweep|{scope}|{name}|{k}', predictor=name,
                                 kappa=k, margin=scope, **m))

    (out / 'forecast.json').write_text(json.dumps(forecast, indent=1))
    (out / 'schedule.json').write_text(json.dumps(rows, indent=1))
    (out / 'training.json').write_text(json.dumps(dict(
        val_mse=histories, train_time_s=train_time, params=params, ewma_alpha=best.tolist(),
        val_rmse_bits={k: v.tolist() for k, v in sigma.items()}), indent=1))
    np.savez_compressed(out / 'forecasts.npz', truth=truth, **{k: v for k, v in preds.items()})
    np.savez_compressed(out / 'traces.npz', **{f'{k}|{kk}': vv for k, v in traces.items()
                                               for kk, vv in v.items()})
    print(f'seed {args.seed} done', flush=True)


if __name__ == '__main__':
    main()
