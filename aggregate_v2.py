"""Revision analysis: pool results_v2 seeds into tables, paired statistics and paper figures.

Statistics: t-based 95% CIs over seeds, paired-difference CIs, paired t-tests with Holm
correction, TOST equivalence tests, and sign counts.
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from traffic import CLASSES
from scheduler import R, W

RES = Path(os.environ.get('QPA_RES', 'results_v2'))
FIG = RES / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
SEEDS = sorted(int(p.name.split('_')[1]) for p in RES.glob('seed_*') if (p / 'schedule.json').exists())
N = len(SEEDS)
DELTA_NRMSE = 0.01      # equivalence margin on NRMSE
DELTA_URLLC = 0.01      # equivalence margin on URLLC loss (1 percentage point)
TARGETS = [0.01, 0.02, 0.05]  # fixed URLLC loss operating points

STYLE = {
    'Transformer': ('#2a78d6', 'o', '-'), 'LSTM': ('#eb6834', 's', '-'),
    'CNN-LSTM': ('#1baf7a', '^', '-'), 'AR(10)': ('#eda100', 'D', '-'),
    'Persistence': ('#e87ba4', 'v', '-'), 'EWMA': ('#8c6d46', '>', '-'),
    'Mean': ('#a3a29c', '<', '-'), 'Bayes': ('#111111', '*', (0, (1, 1))),
    'Reactive': ('#008300', 'P', '--'), 'MaxWeight': ('#0097a7', 'x', '--'),
    'FP': ('#6250d6', 'X', '--'), 'Equal split': ('#e34948', 'h', ':'),
    'Oracle': ('#52514e', None, (0, (4, 2))),
}
STAT = ['Mean', 'EWMA', 'Persistence', 'AR(10)']
LEARNED = ['LSTM', 'CNN-LSTM', 'Transformer']
FORECASTERS = STAT + LEARNED + ['Bayes']
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.grid': True,
                     'grid.color': '#e4e3df', 'grid.linewidth': .6, 'axes.edgecolor': '#8a8984',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 1.6, 'lines.markersize': 4.5,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})


# ---------- statistics helpers ----------
def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), 0.
    return float(x.mean()), float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def paired(a, b, delta=None):
    """a - b over seeds: mean, 95% CI, paired t p-value, TOST p-value, sign counts."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m, h = ci(d)
    p = float(stats.ttest_1samp(d, 0.).pvalue) if d.std() > 0 else (0. if m != 0 else 1.)
    out = dict(diff=m, ci=h, p=p, n_neg=int((d < 0).sum()), n_pos=int((d > 0).sum()), n=len(d))
    if delta is not None:
        p_lo = stats.ttest_1samp(d, -delta, alternative='greater').pvalue
        p_hi = stats.ttest_1samp(d, delta, alternative='less').pvalue
        out['tost_p'] = float(max(p_lo, p_hi))
        out['delta'] = delta
    return out


def holm(rows, key='p', out='p_holm'):
    ps = np.array([r[key] for r in rows])
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.
    for rank, i in enumerate(order):
        run = max(run, min(1., (len(ps) - rank) * ps[i]))
        adj[i] = run
    for r, a in zip(rows, adj):
        r[out] = float(a)
    return rows


def fmt(m, h, d=3):
    return f'{m:.{d}f} ± {h:.{d}f}' if not np.isnan(m) else 'n/a'


def fp(p):
    return '<0.001' if p < 1e-3 else f'{p:.3f}'


def save(fig, name):
    fig.savefig(FIG / f'{name}.png')
    fig.savefig(FIG / f'{name}.pdf')
    plt.close(fig)


def write(name, lines):
    (RES / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------- load ----------
fc = {s: json.loads((RES / f'seed_{s}/forecast.json').read_text()) for s in SEEDS}
tr = {s: json.loads((RES / f'seed_{s}/training.json').read_text()) for s in SEEDS}
lam = {s: np.load(RES / f'seed_{s}/forecasts.npz')['truth'].mean(0) for s in SEEDS}
rows = pd.DataFrame([r for s in SEEDS for r in json.loads((RES / f'seed_{s}/schedule.json').read_text())])
for i, c in enumerate(CLASSES):
    for k in ('drop_ratio', 'mean_delay_ms', 'p99_delay_ms', 'delivery_ratio'):
        rows[f'{k}_{c}'] = rows[k].apply(lambda v: v[i])
main = rows[~rows.policy.str.startswith('sweep|')]
sweep = rows[rows.policy.str.startswith('sweep|')].copy()
report = dict(seeds=SEEDS)


def series(policy, load, metric):
    d = main[(main.policy == policy) & (main.load == load)].set_index('seed')[metric]
    return d.reindex(SEEDS).values


# ---------- Table: forecasting ----------
lines = ['| Forecaster | ' + ' | '.join(f'NRMSE {c}' for c in CLASSES) + ' | Std. MSE (all) |',
         '|---|' + '---|' * 4]
for name in FORECASTERS:
    cells = [fmt(*ci([fc[s][name]['nrmse'][i] for s in SEEDS])) for i in range(3)]
    lines.append(f'| {name} | ' + ' | '.join(cells) +
                 f" | {fmt(*ci([fc[s][name]['mse_standardized'] for s in SEEDS]))} |")
write('table_forecast.md', lines)

# Paired forecast comparisons (Holm over the family; TOST margin DELTA_NRMSE).
fam = []
for a, b in [('Transformer', 'AR(10)'), ('Transformer', 'LSTM'), ('Transformer', 'CNN-LSTM'),
             ('Transformer', 'EWMA'), ('Bayes', 'Transformer'), ('Bayes', 'AR(10)')]:
    for i, c in enumerate(CLASSES):
        r = paired([fc[s][a]['nrmse'][i] for s in SEEDS], [fc[s][b]['nrmse'][i] for s in SEEDS], DELTA_NRMSE)
        fam.append(dict(a=a, b=b, cls=c, **r))
holm(fam)
holm(fam, 'tost_p', 'tost_p_holm')
report['forecast_pairs'] = fam
lines = [f'NRMSE difference a - b over {N} seeds. Holm-adjusted p; TOST margin ±{DELTA_NRMSE}.', '',
         '| a | b | Class | Diff (95% CI) | p (Holm) | TOST p (Holm) | a<b / a>b |', '|---|---|---|---|---|---|---|']
for r in fam:
    lines.append(f"| {r['a']} | {r['b']} | {r['cls']} | {r['diff']:+.4f} ± {r['ci']:.4f} | {fp(r['p_holm'])} | "
                 f"{fp(r['tost_p_holm'])} | {r['n_neg']}/{r['n_pos']} |")
write('table_forecast_pairs.md', lines)

# ---------- Table: scheduling (all loads) ----------
POL = (['Equal split', 'Reactive (queue only)', 'MaxWeight'] + [f'FP + {p}' for p in ['AR(10)', 'Transformer', 'Bayes']] +
       [f'QPA + {p}' for p in FORECASTERS] + [f'QPA-M + {p}' for p in FORECASTERS] +
       [f'QPA-Mu + {p}' for p in ['AR(10)', 'Transformer', 'Bayes']] + ['QPA + Oracle'])
COLS = [('drop_ratio_URLLC', 'URLLC loss (%)', 100, 2),
        ('mean_delay_ms_eMBB', 'eMBB mean delay (ms)', 1, 2), ('p99_delay_ms_eMBB', 'eMBB p99 (ms)', 1, 1),
        ('drop_ratio_eMBB', 'eMBB loss (%)', 100, 2), ('mean_delay_ms_mMTC', 'mMTC mean delay (ms)', 1, 1),
        ('p99_delay_ms_mMTC', 'mMTC p99 (ms)', 1, 0), ('drop_ratio_mMTC', 'mMTC loss (%)', 100, 2),
        ('jain_delivery', 'Jain', 1, 3)]


def sched_table(policies, loads, fname):
    out = []
    for load in loads:
        out += [f'\n### Offered load ρ = {load}\n', '| Policy | ' + ' | '.join(c[1] for c in COLS) + ' |',
                '|---|' + '---|' * len(COLS)]
        for pol in policies:
            d = main[(main.load == load) & (main.policy == pol)]
            if len(d):
                out.append(f'| {pol} | ' + ' | '.join(fmt(*[v * sc for v in ci(d[k])], dd)
                                                    for k, _, sc, dd in COLS) + ' |')
    write(fname, out)


sched_table(POL, sorted(main.load.unique()), 'table_scheduling.md')
ABL = ['FP + Transformer', 'FP-norm + Transformer', 'Need-prop + Transformer', 'QPA-noQ + Transformer',
       'QPA-eqS + Transformer', 'QPA-propO + Transformer', 'QPA + Transformer', 'QPA-M + Transformer',
       'QPA-Mu + Transformer']
sched_table(ABL, [0.5, 0.9, 1.0], 'table_ablation.md')

# Paired scheduling comparisons at rho = 0.9 for URLLC loss (QPA-M, TOST margin 1 pp).
LOAD = 0.9
fam = []
for p in STAT + ['LSTM', 'CNN-LSTM', 'Bayes']:
    r = paired(series(f'QPA-M + Transformer', LOAD, 'drop_ratio_URLLC'),
               series(f'QPA-M + {p}', LOAD, 'drop_ratio_URLLC'), DELTA_URLLC)
    fam.append(dict(a='QPA-M + Transformer', b=f'QPA-M + {p}', metric='URLLC loss', **r))
for b in ['FP + Transformer', 'Reactive (queue only)', 'MaxWeight', 'QPA-noQ + Transformer',
          'Need-prop + Transformer', 'FP-norm + Transformer']:
    for metric in ('drop_ratio_URLLC', 'drop_ratio_mMTC'):
        r = paired(series('QPA + Transformer', LOAD, metric), series(b, LOAD, metric))
        fam.append(dict(a='QPA + Transformer', b=b, metric=metric, **r))
holm(fam)
for r in fam:
    if 'tost_p' in r:
        r['tost_p_holm'] = r['tost_p']
holm([r for r in fam if 'tost_p' in r], 'tost_p', 'tost_p_holm')
report['sched_pairs'] = fam
lines = [f'Paired differences a - b at ρ = {LOAD} over {N} seeds (fractions, not %). Holm-adjusted p.', '',
         '| a | b | Metric | Diff (95% CI) | p (Holm) | TOST p (±1 pp) | a<b / a>b |', '|---|---|---|---|---|---|---|']
for r in fam:
    lines.append(f"| {r['a']} | {r['b']} | {r['metric']} | {r['diff']:+.4f} ± {r['ci']:.4f} | {fp(r['p_holm'])} | "
                 f"{fp(r['tost_p_holm']) if 'tost_p' in r else '—'} | {r['n_neg']}/{r['n_pos']} |")
write('table_sched_pairs.md', lines)

# ---------- Fixed-URLLC-loss operating points (from the kappa sweeps) ----------
parts = sweep.policy.str.split('|', expand=True)
sweep['scope'] = parts[1]


def at_target(d, target, metric):
    """Interpolate metric at a URLLC loss target, linear in log10(URLLC loss) along kappa."""
    d = d.sort_values('kappa')
    x = np.log10(np.maximum(d.drop_ratio_URLLC.values, 1e-6))
    y = d[metric].values
    # enforce a monotone (non-increasing in kappa) loss curve before interpolating
    x = np.minimum.accumulate(x)
    t = np.log10(target)
    if t > x.max() or t < x.min():
        return np.nan
    xs, idx = np.unique(x, return_index=True)
    return float(np.interp(t, xs, y[idx]))


fixed = []
for scope in ('all', 'urllc'):
    for name in FORECASTERS:
        for target in TARGETS:
            vals = {m: [at_target(sweep[(sweep.seed == s) & (sweep.predictor == name) & (sweep.scope == scope)],
                                  target, m) for s in SEEDS]
                    for m in ('mean_delay_ms_eMBB', 'p99_delay_ms_eMBB', 'drop_ratio_eMBB', 'kappa')}
            fixed.append(dict(scope=scope, forecaster=name, target=target, **vals))
report['fixed'] = [dict(f, **{k: ci(v) for k, v in f.items() if isinstance(v, list)}) for f in fixed]
lines = ['Operating point at a fixed URLLC loss (interpolated linearly in log URLLC loss over the κ grid '
         '0:0.25:4, per seed). n = number of seeds that reach the target inside the grid.', '']
for scope in ('all', 'urllc'):
    lines += [f'\n### Margin on {"all classes" if scope == "all" else "URLLC only"}\n',
              '| Forecaster | Target URLLC loss | κ needed | eMBB mean delay (ms) | eMBB p99 (ms) | eMBB loss (%) | n |',
              '|---|---|---|---|---|---|---|']
    for f in fixed:
        if f['scope'] != scope:
            continue
        nv = int(np.sum(~np.isnan(f['kappa'])))
        lines.append(f"| {f['forecaster']} | {f['target'] * 100:.0f}% | {fmt(*ci(f['kappa']), 2)} | "
                     f"{fmt(*ci(f['mean_delay_ms_eMBB']), 2)} | {fmt(*ci(f['p99_delay_ms_eMBB']), 1)} | "
                     f"{fmt(*[100 * v for v in ci(f['drop_ratio_eMBB'])], 2)} | {nv} |")
# Paired: eMBB delay at 2% URLLC loss, Transformer vs others (all-class margin).
pp = []
get = {(f['scope'], f['forecaster'], f['target']): f for f in fixed}
for b in STAT + ['LSTM', 'CNN-LSTM', 'Bayes']:
    a_, b_ = np.array(get[('all', 'Transformer', .02)]['mean_delay_ms_eMBB']), \
        np.array(get[('all', b, .02)]['mean_delay_ms_eMBB'])
    ok = ~np.isnan(a_) & ~np.isnan(b_)
    if ok.sum() >= 3:
        pp.append(dict(a='Transformer', b=b, **paired(a_[ok], b_[ok])))
holm(pp)
report['fixed_pairs'] = pp
lines += ['\n### Paired eMBB mean delay at 2% URLLC loss (all-class margin), Transformer − other\n',
          '| Other | Diff ms (95% CI) | p (Holm) | T<other / T>other | n |', '|---|---|---|---|---|']
for r in pp:
    lines.append(f"| {r['b']} | {r['diff']:+.2f} ± {r['ci']:.2f} | {fp(r['p_holm'])} | {r['n_neg']}/{r['n_pos']} | {r['n']} |")
write('table_fixed_urllc.md', lines)

# ---------- Fluid threshold of the FP rule (Prop. 1) ----------
rho_star = {s: W * R * (lam[s] / R).sum() / (W * lam[s]).sum() for s in SEEDS}
rs = np.array([rho_star[s] for s in SEEDS])
report['rho_star'] = {c: ci(rs[:, i]) for i, c in enumerate(CLASSES)}
lines = ['| Class | ρ* (empirical test means, mean ± CI) |', '|---|---|'] + \
        [f'| {c} | {fmt(*ci(rs[:, i]), 4)} |' for i, c in enumerate(CLASSES)]
lines += ['', '| ρ | FP+Transformer mMTC loss (%) | FP+Bayes mMTC loss (%) | Fluid 1−ρ*/ρ (%) |', '|---|---|---|---|']
for load in sorted(main.load.unique()):
    fl = [100 * max(0., 1 - rho_star[s][2] / load) for s in SEEDS]
    lines.append(f"| {load} | {fmt(*[100 * v for v in ci(series('FP + Transformer', load, 'drop_ratio_mMTC'))], 2)} | "
                 f"{fmt(*[100 * v for v in ci(series('FP + Bayes', load, 'drop_ratio_mMTC'))], 2)} | {fmt(*ci(fl), 2)} |")
write('table_fluid.md', lines)

# ---------- training / cost ----------
tt = ['| Model | Params | Epochs run (mean) | Train time s (mean ± CI) |', '|---|---|---|---|']
for name in ['AR(10)'] + LEARNED:
    ep = np.mean([len(tr[s]['val_mse'][name]) for s in SEEDS]) if name != 'AR(10)' else 0
    p = 33 if name == 'AR(10)' else tr[SEEDS[0]]['params'][name]
    tt.append(f"| {name} | {p:,} | {ep:.1f} | {fmt(*ci([tr[s]['train_time_s'][name] for s in SEEDS]), 1)} |")
alphas = np.array([tr[s]['ewma_alpha'] for s in SEEDS])
tt += ['', 'EWMA alpha chosen on validation (per class, mode over seeds): ' +
       ', '.join(f'{c}={pd.Series(alphas[:, i]).mode()[0]}' for i, c in enumerate(CLASSES))]
write('table_training.md', tt)

lat_path = RES / 'latency.json'
if lat_path.exists():
    lat = json.loads(lat_path.read_text())
    lt = [f"CPU: {lat['info']['cpu']}; PyTorch {lat['info']['torch']}; int8 engine {lat['info']['quant_engine']}", '',
          '| Model | Variant | Threads | Median (µs) | p99 (µs) | Max abs. diff vs eager |', '|---|---|---|---|---|---|']
    lt += [f"| {r['model']} | {r['variant']} | {r['threads']} | {r['median_us']:.0f} | {r['p99_us']:.0f} | "
           f"{r['max_abs_diff']:.1e} |" for r in lat['rows']]
    write('table_latency.md', lt)
    report['latency'] = lat

# ---------- figures ----------
def load_plot(metric, ylabel, name, scale=1., policies=(), logy=False, fluid=False):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for pol, sty, lab in policies:
        d = main[main.policy == pol].groupby('load')[metric]
        m = d.mean() * scale
        h = d.apply(lambda v: ci(v)[1]) * scale
        c, mk, ls = STYLE[sty]
        ax.plot(m.index, m.values, color=c, marker=mk, ls=ls, label=lab)
        ax.fill_between(m.index, (m - h).values, (m + h).values, color=c, alpha=.15, lw=0)
    if fluid:
        x = np.linspace(.2, 1., 200)
        ax.plot(x, 100 * np.maximum(0, 1 - rs[:, 2].mean() / x), color='#52514e', lw=1, ls=':',
                label=f'Fluid approx. 1−ρ*/ρ, ρ*={rs[:, 2].mean():.3f}')
    ax.set_xlabel('Offered load ρ')
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale('symlog', linthresh=.01)
    ax.legend(fontsize=6.3, loc='upper left' if fluid else 'best')
    save(fig, name)


BASE = [('Equal split', 'Equal split', 'Equal split'), ('Reactive (queue only)', 'Reactive', 'Reactive'),
        ('MaxWeight', 'MaxWeight', 'MaxWeight'), ('FP + Transformer', 'FP', 'Forecast-prop. + Transformer'),
        ('QPA + Transformer', 'Transformer', 'QPA + Transformer'), ('QPA + Oracle', 'Oracle', 'QPA + Oracle')]
load_plot('drop_ratio_mMTC', 'mMTC loss (%)', 'fig_mmtc_loss_vs_load', 100, BASE, fluid=True)
load_plot('drop_ratio_URLLC', 'URLLC loss, same-slot budget (%)', 'fig_urllc_loss_vs_load', 100, BASE)
load_plot('mean_delay_ms_eMBB', 'eMBB mean delay (ms)', 'fig_embb_delay_vs_load', 1, BASE)
load_plot('drop_ratio_URLLC', 'URLLC loss, same-slot budget (%)', 'fig_urllc_loss_by_forecaster', 100,
          [(f'QPA-M + {p}', p, p) for p in FORECASTERS] + [('QPA + Oracle', 'Oracle', 'Oracle')])

fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
for ax, scope, title in zip(axes, ('all', 'urllc'), ('Margin on all classes', 'Margin on URLLC only')):
    for name in FORECASTERS:
        d = sweep[(sweep.predictor == name) & (sweep.scope == scope)].groupby('kappa')[
            ['drop_ratio_URLLC', 'mean_delay_ms_eMBB']].mean()
        c, mk, ls = STYLE[name]
        ax.plot(d.mean_delay_ms_eMBB, d.drop_ratio_URLLC * 100, color=c, marker=mk, ls=ls,
                markevery=4, label=name)
    for t in TARGETS:
        ax.axhline(t * 100, color='#c9c8c2', lw=.7, ls='--')
    ax.set_yscale('log')
    ax.set_ylim(.3, 60)
    ax.set_xlabel('eMBB mean delay (ms)')
    ax.set_title(title + f', ρ = {LOAD}', fontsize=8)
axes[0].set_ylabel('URLLC loss (%)')
axes[1].legend(fontsize=6.3, ncol=2)
save(fig, 'fig_margin_tradeoff')

fig, ax = plt.subplots(figsize=(3.5, 2.4))
wdt = .1
for k, name in enumerate(FORECASTERS):
    mh = [ci([fc[s][name]['nrmse'][i] for s in SEEDS]) for i in range(3)]
    ax.bar(np.arange(3) + (k - 3.5) * wdt, [m for m, _ in mh], wdt * .88, yerr=[h for _, h in mh],
           color=STYLE[name][0], label=name, capsize=1, error_kw=dict(lw=.6))
ax.set_xticks(range(3), CLASSES)
ax.set_ylim(0, 1.3)
ax.set_ylabel('Test NRMSE (RMSE / std)')
ax.legend(ncol=3, fontsize=6)
save(fig, 'fig_forecast_nrmse')

f = np.load(RES / f'seed_{SEEDS[0]}/forecasts.npz')
sl = slice(min(1000, len(f['truth']) - 300), min(1300, len(f['truth'])))
fig, axes = plt.subplots(3, 1, figsize=(7, 4.6), sharex=True)
for i, ax in enumerate(axes):
    t = np.arange(sl.start, sl.stop)
    ax.plot(t, f['truth'][sl, i] / 1e3, color='#b5b4ae', lw=1.2, label='Actual')
    for name in ['AR(10)', 'Transformer', 'Bayes']:
        c, _, ls = STYLE[name]
        ax.plot(t, f[name][sl, i] / 1e3, color=c, ls=ls, lw=1.1, label=name)
    ax.set_ylabel(f'{CLASSES[i]}\n(kbit/slot)')
axes[0].legend(ncol=4, loc='upper right')
axes[-1].set_xlabel('Test slot index (1 ms)')
save(fig, 'fig_forecast_example')

tz = np.load(RES / f'seed_{SEEDS[0]}/traces.npz')
sl = slice(min(1000, len(tz['QPA-M + Transformer|queue']) - 600), min(1600, len(tz['QPA-M + Transformer|queue'])))
fig, axes = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True)
for pol, sty, lab in [('Reactive (queue only)', 'Reactive', 'Reactive'), ('FP + Transformer', 'FP', 'Forecast-prop.'),
                      ('QPA-M + Transformer', 'Transformer', 'QPA-M')]:
    q = tz[f'{pol}|queue'][sl]
    c, _, ls = STYLE[sty]
    t = np.arange(sl.start, sl.stop)
    axes[0].plot(t, q[:, 1] / 1e3, color=c, ls=ls, lw=1.1, label=lab + ' + Transformer' if sty != 'Reactive' else lab)
    axes[1].plot(t, q[:, 2] / 1e3, color=c, ls=ls, lw=1.1)
axes[0].set_ylabel('eMBB backlog\n(kbit)')
axes[1].set_ylabel('mMTC backlog\n(kbit)')
axes[1].set_yscale('symlog', linthresh=1)
axes[1].set_xlabel(f'Test slot index (1 ms), ρ = {LOAD}')
axes[0].legend(fontsize=7, ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.))
save(fig, 'fig_queue_traces')

(RES / 'report.json').write_text(json.dumps(report, indent=1, default=float))
print('seeds:', SEEDS, '| tables and figures in', RES)
