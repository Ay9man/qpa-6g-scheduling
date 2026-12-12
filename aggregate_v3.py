"""v2 analysis: pool seeds into tables and figures.
Usage: python aggregate_v3.py [results_dir]   (default results_v4)  ->  <dir>/summary.md and <dir>/figures/*.png|pdf
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib.ticker

RES = Path(sys.argv[1] if len(sys.argv) > 1 else 'results_v4')
FIG = RES / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
FCS = ['EWMA', 'AR(10)', 'LSTM', 'Transformer', 'Bayes']
MRK = {'EWMA': 'o', 'AR(10)': 's', 'LSTM': '^', 'Transformer': 'v', 'Bayes': 'D'}
LS = {'EWMA': '-', 'AR(10)': '--', 'LSTM': '-.', 'Transformer': ':', 'Bayes': '-'}
COL = {'EWMA': '#8c6d46', 'AR(10)': '#eda100', 'LSTM': '#eb6834', 'Transformer': '#2a78d6', 'Bayes': '#111111'}
MAIN = 0.9
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 9, 'axes.grid': True,
                     'grid.color': '#e4e3df', 'grid.linewidth': .6})



PCT_TICKS = [0.05, 0.1, 0.2, 0.5, 1, 2, 4, 10, 20, 40]


def pct_log(ax):
    """Log y-axis with plain percent labels (0.1, 0.2, 0.5, 1, 2, 5, ...)."""
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(PCT_TICKS))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, which='major', axis='y', alpha=.3)

def load():
    rows = []
    for f in RES.glob('*/seed_*/schedule.json'):
        rows += json.loads(f.read_text())
    d = pd.DataFrame(rows)
    d['alpha'] = d['alpha'].fillna(0)
    d['kappa'] = pd.to_numeric(d['kappa'], errors='coerce')
    for i, c in enumerate(['urllc', 'embb', 'mmtc']):
        d[f'{c}_bitloss'] = d.drop_ratio.str[i]
    d['embb_p99_ms'] = d.p99_delay_ms.str[1]
    return d


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return m, h


def fmt(x, scale=100, nd=2):
    m, h = ci(x)
    return f'{m * scale:.{nd}f} ± {h * scale:.{nd}f}'


def label(r):
    if r.method in ('QPA-SC', 'QPA-OC'):
        return f'{r.method} (α={r.alpha:g})'
    if r.method == 'QPA-Mu':
        return 'QPA-Mu (κ=2)'
    return r.method


def main_table(d, scen):
    x = d[(d.scenario == scen) & (d.load == MAIN) & (d.method != 'sweep-Mu')].copy()
    x['label'] = x.apply(label, axis=1)
    lines = [f'### {scen} traffic, load {MAIN} (mean ± 95% CI over {x.seed.nunique()} seeds; % unless noted)\n',
             '| Method | Forecaster | URLLC slot miss | URLLC packet loss | URLLC MHz | eMBB loss | eMBB p99 (ms) | mMTC loss |',
             '|---|---|---|---|---|---|---|---|']
    for (lab, fc), g in x.groupby(['label', 'forecaster'], sort=False):
        lines.append(f'| {lab} | {fc} | {fmt(g.urllc_slot_miss)} | {fmt(g.urllc_pkt_loss)} | '
                     f'{fmt(g.urllc_res_MHz, 1, 2)} | {fmt(g.embb_bitloss)} | {fmt(g.embb_p99_ms, 1, 1)} | '
                     f'{fmt(g.mmtc_bitloss)} |')
    return '\n'.join(lines)


def paired_table(d, scen):
    """Bandwidth held for URLLC at the same target: each forecaster minus EWMA (paired over seeds)."""
    lines = [f'### Price of the guarantee by forecaster ({scen}, load {MAIN}); difference vs EWMA, paired 95% CI\n',
             '| Method | Forecaster | URLLC MHz | Δ MHz vs EWMA | eMBB loss % | Δ eMBB loss (pp) vs EWMA | p (paired t) |',
             '|---|---|---|---|---|---|---|']
    x = d[(d.scenario == scen) & (d.load == MAIN)]
    for meth in ('QPA-SC', 'QPA-OC'):
        for al in sorted(x[x.method == meth].alpha.unique(), reverse=True):
            g = x[(x.method == meth) & (x.alpha == al)].pivot_table(index='seed', columns='forecaster',
                                                                       values=['urllc_res_MHz', 'embb_bitloss'])
            for fc in FCS:
                mhz, el = g['urllc_res_MHz'][fc], g['embb_bitloss'][fc]
                if fc == 'EWMA':
                    dm = de = p = '—'
                else:
                    dmhz = mhz - g['urllc_res_MHz']['EWMA']
                    demb = el - g['embb_bitloss']['EWMA']
                    dm, de = fmt(dmhz, 1, 2), fmt(demb, 100, 2)
                    p = f'{stats.ttest_1samp(dmhz, 0).pvalue:.1e}'
                lines.append(f'| {meth} (α={al:g}) | {fc} | {fmt(mhz, 1, 2)} | {dm} | {fmt(el)} | {de} | {p} |')
    return '\n'.join(lines)


def fig_coverage(d):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=False)
    for ax, scen in zip(axes, ['base', 'drift']):
        x = d[(d.scenario == scen) & (d.load == MAIN)]
        meths = [('QPA-Mu', 0), ('QPA-SC', .01), ('QPA-OC', .01), ('QPA-SC', .001), ('QPA-OC', .001)]
        for j, fc in enumerate(FCS):
            ys, es = [], []
            for m, al in meths:
                g = x[(x.method == m) & (x.alpha == al) & (x.forecaster == fc)].urllc_slot_miss
                mm, hh = ci(g)
                ys.append(mm * 100)
                es.append(hh * 100)
            ax.errorbar(np.arange(len(meths)) + (j - 2) * .08, ys, es, fmt=MRK[fc], ms=3, color=COL[fc], label=fc)
        for k, (m, al) in enumerate(meths):
            if al:
                ax.plot([k - .3, k + .3], [al * 100] * 2, 'r--', lw=1)
        pct_log(ax)
        ax.set_xticks(range(len(meths)), ['fixed\nκ=2', 'SC\n1%', 'OC\n1%', 'SC\n0.1%', 'OC\n0.1%'])
        ax.text(-0.14, 1.04, '(a)' if scen == 'base' else '(b)', transform=ax.transAxes, va='bottom', fontweight='bold')
        ax.set_ylabel('URLLC slot miss (%)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(FIG / f'fig_coverage.{e}', dpi=600)


def fig_tradeoff(d):
    x = d[(d.scenario == 'base') & (d.load == MAIN)]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for fc in FCS:
        s = x[(x.method == 'sweep-Mu') & (x.forecaster == fc)].groupby('kappa')[['urllc_slot_miss', 'urllc_res_MHz']].mean()
        ax.plot(s.urllc_res_MHz, s.urllc_slot_miss * 100, LS[fc], color=COL[fc], lw=1, label=fc)
        for al in (.01, .001):
            c = x[(x.method == 'QPA-OC') & (x.alpha == al) & (x.forecaster == fc)]
            ax.plot(c.urllc_res_MHz.mean(), c.urllc_slot_miss.mean() * 100, '*', color=COL[fc], ms=8)
    pct_log(ax)
    ax.set_xlabel('Bandwidth held for URLLC (MHz)')
    ax.set_ylabel('URLLC slot miss (%)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(FIG / f'fig_tradeoff.{e}', dpi=600)


def fig_drift():
    seeds = sorted(RES.glob('drift/seed_*/miss.npz'))
    if not seeds:
        return
    info = json.loads((seeds[0].parent / 'info.json').read_text())
    drift_slot = info['drift_at'] - 36000
    win = 2000
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharex=True)
    for ax, al in zip(axes, ('0.01', '0.001')):
        tgt = float(al) * 100
        for key, st, lab in (('QPA-Mu|Transformer|None', ':', 'fixed κ=2'),
                             (f'QPA-SC|Transformer|{al}', '--', 'split conformal'),
                             (f'QPA-OC|Transformer|{al}', '-', 'online conformal')):
            curves = []
            for f in seeds:
                z = np.load(f)
                if key in z:
                    curves.append(np.convolve(z[key].astype(float), np.ones(win) / win, mode='valid'))
            if curves:
                m = np.mean(curves, 0) * 100  # trailing window: value at slot t covers (t-win, t]
                ax.plot(np.arange(win - 1, win - 1 + len(m)), m, st, lw=1.2, label=lab)
        ax.axvline(drift_slot, color='gray', lw=.8)
        ax.axhline(tgt, color='r', lw=.8, ls='--')
        pct_log(ax)
        ax.set_xlabel(f'Test slot (trailing window {win})')
        ax.text(-0.12, 1.04, '(a)' if al == '0.01' else '(b)', transform=ax.transAxes, va='bottom', fontweight='bold')
    axes[0].set_ylabel('URLLC slot miss (%)')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(FIG / f'fig_drift.{e}', dpi=600)


def fig_load(d):
    x = d[(d.scenario == 'base') & (d.method == 'QPA-OC') & (d.alpha == .01)]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for fc in FCS:
        s = x[x.forecaster == fc].groupby('load').embb_bitloss.mean() * 100
        ax.plot(s.index, s.values, LS[fc], marker=MRK[fc], ms=3.5, color=COL[fc], label=fc)
    ax.set_xlabel('Offered load ρ')
    ax.set_ylabel('eMBB loss (%)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    for e in ('png', 'pdf'):
        fig.savefig(FIG / f'fig_embb_vs_load.{e}', dpi=600)


if __name__ == '__main__':
    d = load()
    n = {s: d[d.scenario == s].seed.nunique() for s in d.scenario.unique()}
    parts = [f'# v2 results ({RES})\n\nSeeds per scenario: {n}. Test split: 64 000 slots per seed.\n',
             main_table(d, 'base'), '', paired_table(d, 'base')]
    if 'drift' in n:
        parts += ['', main_table(d, 'drift'), '', paired_table(d, 'drift')]
    (RES / 'summary.md').write_text('\n'.join(parts), encoding='utf-8')
    fig_coverage(d)
    fig_tradeoff(d)
    fig_drift()
    fig_load(d)
    print('ok', n)
