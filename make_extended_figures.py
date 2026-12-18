"""Figures for the extended analyses. Same style as make_publication_figures.py."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_publication_figures as base  # noqa: E402
from make_publication_figures import FULL, K, BLUE, RED, GREEN, ORANGE, PURPLE, GREY, panel, save, no_minor_y, no_minor_x

ROOT = Path(__file__).resolve().parent
R = lambda name: json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def cost_sensitive():
    cs = R('meld_extended_analyses.json')['cost_sensitive']
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.55), sharey=True)
    vmax = max(abs(g['delta_eu']) for g in cs['grid'] if g['split'] == 'test')
    for ax, rule, letter in ((axes[0], 'text-only', 'a'), (axes[1], 'rescaled', 'b')):
        g = [x for x in cs['grid'] if x['split'] == 'test' and x['rule'] == rule]
        deltas = sorted({x['delta'] for x in g}); kappas = sorted({x['kappa'] for x in g})
        Z = np.array([[next(x['delta_eu'] for x in g if x['delta'] == d and x['kappa'] == k) for d in deltas] for k in kappas])
        im = ax.pcolormesh(deltas, kappas, Z, cmap='RdBu', vmin=-vmax, vmax=vmax, shading='nearest', rasterized=True)
        cs0 = ax.contour(deltas, kappas, Z, levels=[0], colors=K, linewidths=0.9)
        ax.plot([0.5], [0.5], marker='*', color='white', mec=K, ms=8, mew=0.6, ls='')
        ax.set_title('text-only inference' if rule == 'text-only' else 'rescaled fusion', fontsize=8, style='italic')
        ax.tick_params(which='both', top=False, right=False)
        ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes, ha='left', va='bottom', fontsize=9)
        ax.text(0.86, 1.75, 'relabeling\nhelps', ha='center', va='center', fontsize=7, color=K)
        ax.text(0.14, 0.25, 'relabeling\nhurts', ha='center', va='center', fontsize=7, color=K)
    axes[0].set_ylabel(r'$\kappa$ (penalty, valence-incongruent music)')
    fig.text(0.45, -0.01, r'$\delta$: utility of Neutral music for a listener in an emotional state (correct match $=1$)',
             ha='center', fontsize=8)
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label(r'$\Delta$ expected utility (relabel $-$ ungated)', fontsize=7.5); cb.ax.tick_params(labelsize=7)
    save(fig, 'cost_sensitive_meld')


def calibration():
    c = R('meld_extended_analyses.json')['calibration']
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=K, lw=0.6, ls=':')
    for split, col, mk in (('test', BLUE, 'o'), ('dev', ORANGE, 's')):
        rel = next(r for r in c['reliability'] if r['split'] == split and r['stage'] == 'temperature' and r['set'] == 'all')
        pts = [(b['mean_prob'], b['freq'], b['n']) for b in rel['bins'] if b['n'] >= 10]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], '-', marker=mk, color=col, ms=3.6,
                label='Test' if split == 'test' else 'Development')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.set_xlabel(r'Predicted $p_{\nu}$ (text, temperature-scaled)'); ax.set_ylabel('Observed Neutral frequency')
    ax.legend(loc='upper left', fontsize=7); panel(ax, 'a', x=0.95, y=0.12, ha='right')
    ax = axes[1]
    rows = [r for r in c['low_set'] if r['stage'] == 'temperature']
    x = np.arange(3); w = 0.19
    for i, split in enumerate(('test', 'dev')):
        rr = [next(r for r in rows if r['split'] == split and r['threshold'] == t) for t in (0.4, 0.6, 0.8)]
        off = -0.3 + 0.6 * i
        a, b = -0.11, -0.04   # Neutral: predicted, observed
        c_, d = 0.04, 0.11    # accuracy: predicted, observed
        for xi, r in zip(x, rr):
            ax.plot([xi + off + a, xi + off + b], [r['mean_p_neutral'], r['freq_neutral']], color=RED, lw=0.6, zorder=1)
            ax.plot([xi + off + c_, xi + off + d], [r['mean_max_p'], r['acc_pred']], color=BLUE, lw=0.6, zorder=1)
        ax.plot(x + off + a, [r['mean_p_neutral'] for r in rr], ls='', marker='o', mfc='white', color=RED, ms=4, zorder=2)
        ax.plot(x + off + b, [r['freq_neutral'] for r in rr], ls='', marker='o', color=RED, ms=4, zorder=2)
        ax.plot(x + off + c_, [r['mean_max_p'] for r in rr], ls='', marker='s', mfc='white', color=BLUE, ms=4, zorder=2)
        ax.plot(x + off + d, [r['acc_pred'] for r in rr], ls='', marker='s', color=BLUE, ms=4, zorder=2)
        for xi in x:
            ax.text(xi + off, 0.04, 'T' if split == 'test' else 'D', ha='center', fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([r'$\tau=0.4$', r'$\tau=0.6$', r'$\tau=0.8$']); no_minor_x(ax)
    ax.tick_params(axis='x', which='both', top=False)
    for xb in (0.5, 1.5):
        ax.axvline(xb, color='0.8', lw=0.4)
    ax.set_ylim(0, 0.95); ax.set_xlim(-0.55, 2.55); ax.set_ylabel(r'Mean over $L=\{c<\tau\}$')
    h = [Line2D([], [], color=RED, marker='o', ls='', mfc='white'), Line2D([], [], color=RED, marker='o', ls=''),
         Line2D([], [], color=BLUE, marker='s', ls='', mfc='white'), Line2D([], [], color=BLUE, marker='s', ls='')]
    ax.legend(h, [r'$E[p_{\nu}\mid L]$', r'$P(Y=\nu\mid L)$', r'$E[\max_e p_e\mid L]$', r'$P(\hat Y=Y\mid L)$'],
              loc='upper left', ncol=2, fontsize=6.8, columnspacing=0.8, handletextpad=0.3)
    panel(ax, 'b', x=0.97, y=0.97, ha='right')
    fig.tight_layout(w_pad=1.5); save(fig, 'calibration_neutral')


def synthetic_extended():
    A = R('synthetic_extended_A.json')['contrasts']; B = R('synthetic_extended_B.json')['contrasts']
    get = lambda src, s, p, f, a, b: next(c for c in src if (c['setting'], c['pref'], c['fusion'], c['bandit'], c['left'], c['right']) == (s, p, f, False, a, b))
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 4.0), sharex=False)
    series = [(r'$W-R$', BLUE, 'o', 'downweight', 'relabel', -0.25), (r'$U-R$', RED, 's', 'ungated', 'relabel', 0.0),
              (r'$H-U$', GREEN, 'D', 'history', 'ungated', 0.25)]
    for ax, src, settings, letter, title in (
            (axes[0], A, ('low', 'high', 'asymmetric'), 'a', 'Original generator, 100 seeds'),
            (axes[1], B, ('middle', 'prior', 'classnoise', 'meldlike'), 'b', 'Generator variants, 100 seeds')):
        cells = [(s, p, f) for s in settings for p in (0.0, 0.5) for f in ('text', 'rescaled')]
        y = np.arange(len(cells))[::-1].astype(float)
        for lab, col, mk, a, b, off in series:
            cs = [get(src, s, p, f, a, b) for s, p, f in cells]
            m = np.array([c['mean'] for c in cs]); lo = np.array([c['t_ci'][0] for c in cs]); hi = np.array([c['t_ci'][1] for c in cs])
            ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt=mk, color=col, ms=3.0, elinewidth=0.7, capsize=1.4, capthick=0.6, label=lab)
        ax.axvline(0, color=K, lw=0.6, ls=':')
        lo_, hi_ = ax.dataLim.intervalx; pad = 0.07 * (hi_ - lo_); ax.set_xlim(lo_ - pad, hi_ + pad)
        for bnd in range(4, len(cells), 4):
            ax.axhline(len(cells) - bnd - 0.5, color=K, lw=0.5)
        names = {'low': 'low', 'high': 'high', 'asymmetric': 'asym.', 'middle': 'middle', 'prior': 'prior',
                 'classnoise': 'class noise', 'meldlike': 'MELD-like'}
        ax.set_yticks(y); ax.set_yticklabels([f'{names[s]}, SD {p}, {"text" if f == "text" else "resc."}' for s, p, f in cells], fontsize=6.8)
        no_minor_y(ax); ax.tick_params(axis='y', which='both', right=False)
        ax.set_ylim(-0.6, len(cells) - 0.4)
        ax.set_xlabel(r'$\Delta$ mean NDCG@10 (95% $t$ interval)')
        ax.set_title(title, fontsize=8, style='italic')
        ax.text(-0.02, 1.005, f'({letter})', transform=ax.transAxes, ha='right', va='bottom', fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [r'$W-R$ (down-weight $-$ relabel)', r'$U-R$ (ungated $-$ relabel)', r'$H-U$ (history fallback $-$ ungated)'],
               loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.0); save(fig, 'synthetic_extended')


if __name__ == '__main__':
    cost_sensitive(); calibration(); synthetic_extended()
    print('extended figures written')
