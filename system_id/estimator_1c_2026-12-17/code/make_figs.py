"""Figures for REPORT.md and the website page, from the results/*.json files.

    python make_figs.py          -> ../results/figures/*.png
"""
import json
import os

import matplotlib
import matplotlib.ticker

matplotlib.use('Agg')
import matplotlib.pyplot as plt                               # noqa: E402
import numpy as np                                            # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
FIG = os.path.join(RES, 'figures')
INK, INK2, GRID, AXIS, BG = '#191919', '#5f6368', '#e7e7e7', '#c2c2c2', '#ffffff'
# validated categorical palette (dataviz skill), fixed per estimator so a colour always means the same thing
COL = {'1A': '#6a4ce2', '1A (car)': '#6a4ce2', '1C (repo)': '#8b8f97', '1C': '#f47230', '1C + tyre': '#00b894',
       '1C + NN + tyre': '#257de0', '1A + NN': '#ee7fac', '1C + bias + tyre': '#f2a600', '1C + NN': '#257de0',
       '1A + tyre': '#6a4ce2', '1A + NN + tyre': '#ee7fac', '1C + tyre (team values)': '#00b894'}
HOR_MS = (0, 60, 100, 200)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
                     'axes.titlecolor': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG})


def load(n):
    p = os.path.join(RES, n)
    if n == 'jf_methods.json':                                # the network rows were scored into their own file
        a, b = (os.path.join(RES, x) for x in ('jf_methods.json', 'jf_methods_nn.json'))
        return {**(json.load(open(a)) if os.path.exists(a) else {}), **(json.load(open(b)) if os.path.exists(b) else {})}
    return json.load(open(p)) if os.path.exists(p) else None


def grid(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('->', name)


def hbar(ax, labels, vals, colors, fmt, xlabel, band=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor=BG, linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v, yi, ' ' + fmt(v), va='center', ha='left', color=INK, fontsize=9)
    ax.set_yticks(y, labels)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel(xlabel)
    if band is not None:
        ax.axvspan(*band, color='#f47230', alpha=0.13, lw=0, zorder=0)
    grid(ax, 'x')
    ax.set_xlim(0, max(vals) * 1.22)


def fig_ladder(lad, choice):
    order = ['M0', 'CA', 'M1', 'M1d', 'M2', 'M3', 'M4', 'M5', 'M5c', 'R1', 'R1c', 'M6', 'M6c', 'M7', 'M6 + bias',
             'M7 + bias']
    order = [m for m in order if m in lad]
    v = [1000 * lad[m]['score']['v60'] for m in order]
    best = min(v)
    win = choice['speed'] + (' + bias' if choice.get('bias') else '')
    names = {'M0': 'M0  constant speed (1B)', 'CA': "CA  constant accel. (1A's model)", 'M1': 'M1  first-order lag',
             'M1d': 'M1d  + delay', 'M2': 'M2  + accel. limits', 'M3': 'M3  + power limit',
             'M4': 'M4  + up/down gains, offset', 'M5': 'M5  + friction circle', 'M5c': 'M5c  + cornering drag',
             'R1': 'R1  VESC ramp', 'R1c': 'R1c  + cornering drag', 'M6': 'M6  lag + accel. build-up',
             'M6c': 'M6c  + limits, cornering drag', 'M7': 'M7  + offset, cornering drag',
             'M6 + bias': 'M6 + drifting bias state', 'M7 + bias': 'M7 + drifting bias state'}
    cols = ['#f47230' if m == win else ('#6a4ce2' if m == 'CA' else '#b9bcc2') for m in order]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    hbar(ax, [names[m] for m in order], v, cols, lambda x: f'{x:.1f}', 'speed error 60 ms ahead [mm/s], inside the filter',
         band=(best, 1.1 * best))
    ax.set_title('Speed models: simplest within 10 % of the best wins', loc='left')
    ax.text(1.1 * best, -0.85, '  within 10 % of the best', color='#b5541f', fontsize=8.5, va='center')
    ax.set_ylim(-1.2, len(order) - 0.4)
    save(fig, 'ladder.png')


def fig_yaw(yw):
    order = ['hold', 'kin1C', 'kinfit', 'st_team', 'st']
    names = {'hold': "constant yaw rate (1A's model)", 'kin1C': '1C as in the repo: v tan(steer) / L',
             'kinfit': 'kinematic + understeer, delay, offset', 'st_team': 'tyre model, team 12-06 values',
             'st': 'tyre model, refit here'}
    cols = {'hold': '#6a4ce2', 'kin1C': '#8b8f97', 'kinfit': '#f47230', 'st_team': '#7fdcc7', 'st': '#00b894'}
    order = [y for y in order if y in yw]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, key, lab, f in ((axs[0], 'psi200_c', 'heading error 200 ms ahead, corners [deg]', lambda x: f'{x:.2f}°'),
                            (axs[1], 'r200', 'yaw-rate error 200 ms ahead [rad/s]', lambda x: f'{x:.3f}')):
        hbar(ax, [names[y] for y in order], [yw[y]['score'][key] for y in order], [cols[y] for y in order], f, lab)
    axs[0].set_title('Yaw models inside the filter (steering held)', loc='left')
    fig.tight_layout()
    save(fig, 'yaw.png')


def _curve(rep, name, final=False):
    r = rep[name] if final else rep[name]['seeds']['0']
    c = r['curves']['held']
    return [0] + [1000 * x for x in c['v']], [0] + c['psi_c'], [0] + [100 * x for x in c['pos']]


def fig_horizon(meth, names, fname='horizon.png', final=None):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    titles = ('Speed', 'Heading, in corners', 'Position')
    units = ('error [mm/s]', 'error [deg]', 'error [cm]')
    for j, ax in enumerate(axs):
        for n in names:
            if n not in meth:
                continue
            y = _curve(meth, n)[j]
            ls = '--' if n in ('1C (repo)', '1A (car)') else '-'
            ax.plot(HOR_MS, y, color=COL[n], lw=2, ls=ls, marker='o', ms=4.5, label=n, solid_capstyle='round')
        ax.set_title(titles[j], loc='left')
        ax.set_ylabel(units[j])
        ax.set_xlabel('prediction time [ms]')
        ax.set_xticks(HOR_MS)
        ax.set_ylim(bottom=0)
        grid(ax)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, fname)


def fig_methods(meth, fin, rows):
    keys = (('psi200_c', 'heading 200 ms, corners [deg]', 1.0), ('v60', 'speed 60 ms [mm/s]', 1000.0),
            ('pos200', 'position 200 ms [cm]', 100.0))
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 0.42 * len(rows) + 1.2), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (k, lab, sc) in zip(axs, keys):
        dev = [sc * meth[n]['seeds']['0']['score'][k] for n in rows]
        ax.scatter(dev, y, s=46, color=[COL.get(n, INK2) for n in rows], zorder=3, label='development runs (cross-validated)',
                   edgecolor=BG, linewidth=1.5)
        if fin:
            te = [sc * fin[n]['score'][k] if n in fin else np.nan for n in rows]
            ax.scatter(te, y, s=46, facecolor='none', edgecolor=[COL.get(n, INK2) for n in rows], linewidth=1.6, zorder=3,
                       label='locked test runs')
        ax.set_xlabel(lab)
        ax.set_xlim(left=0)
        grid(ax, 'x')
        ax.tick_params(axis='y', length=0)
    axs[0].set_yticks(y, rows)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', color=INK2, markersize=7, label='development runs (cross-validated)'),
         Line2D([], [], marker='o', ls='', markerfacecolor='none', markeredgecolor=INK2, markeredgewidth=1.6, markersize=7,
                label='locked test runs, scored once')]
    fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    save(fig, 'methods.png')


def fig_dropout(meth, names, fin=None):
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.7))
    D = [0.1, 0.25, 0.5, 1.0]
    src = fin or meth
    for ax, k, lab in ((axs[0], 'psi_deg', 'heading error at the end [deg]'), (axs[1], 'pos_cm', 'position error at the end [cm]')):
        for n in names:
            if n not in src:
                continue
            dd = src[n]['dropout']
            ax.plot(D, [dd[str(x)][k] for x in D], color=COL[n], lw=2, marker='o', ms=4.5,
                    ls='--' if n in ('1C (repo)', '1A (car)') else '-', label=n)
        ax.set_yscale('log')
        ticks = [0.3, 1, 3, 10, 30, 100] if k == 'pos_cm' else [0.5, 1, 2, 5, 10, 20, 50]
        ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel('wheel speed and gyro lost for [s]')
        ax.set_ylabel(lab)
        ax.set_xticks(D, ['0.1', '0.25', '0.5', '1'])
        grid(ax)
    axs[0].set_title('Sensor dropout: what the model alone can do', loc='left')
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, 'dropout.png')


def _bars(ax, labels, vals, colors):
    """Bars of the mean, a dot per seed beside each bar, the value at the bar's end."""
    x = np.arange(len(vals))
    means = [np.mean(v) for v in vals]
    ax.bar(x, means, color=colors, width=0.62, edgecolor=BG, linewidth=2, zorder=2)
    for xi, v, mu in zip(x, vals, means):
        if len(v) > 1:
            ax.scatter(xi + 0.4 + 0.0 * np.asarray(v), v, color=INK2, s=9, zorder=3)
        ax.text(xi, mu + (0.8 if mu >= 0 else -0.8), f'{mu:+.0f} %'.replace('-', '−'), ha='center',
                va='bottom' if mu >= 0 else 'top', color=INK, fontsize=9.5, fontweight='bold')
    ax.axhline(0, color=INK2, lw=1, zorder=3)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_xlim(-0.6, len(vals) - 0.2)
    grid(ax)


def fig_nn(nn2, meth, base_key, base_name, nn_name):
    """What the network changes at 200 ms, in % of its base. Left: the pack's first network (trained from raw samples
    on the commands really sent) against the redesigned one (from the filter's estimate, half with commands held), in
    simulation and inside the filter. Right: the redesigned network's heading."""
    hor = nn2[base_key]['hor']
    j = hor.index(0.2)
    sim = {k: [[100 * (s['nn'][c][j] / s['base'][c][j] - 1) for s in nn2[base_key]['sim'][k]] for c in (0, 2)]
           for k in ('known', 'held')}
    sd = meth[nn_name]['seeds']
    f_v = [100 * (sd[s]['score']['v200'] / meth[base_name]['seeds']['0']['score']['v200'] - 1) for s in sd]
    f_p = [100 * (sd[s]['score']['psi200'] / meth[base_name]['seeds']['0']['score']['psi200'] - 1) for s in sd]
    v1, v1f = load('residual.json'), load('ekf_pack_residual.json')
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw=dict(width_ratios=(4, 3)))
    labels, vals, cols = [], [], []
    if v1 and v1f:
        k = v1['horizons'].index(0.2)
        labels += ['first network,\nsimulation', 'first network,\ninside the filter']
        vals += [[100 * (n[k] / v1['base_rms'][k] - 1) for n in v1['nn_rms']], [100 * (v1f['M6+NN']['p200'] / v1f['M6']['p200'] - 1)]]
        cols += ['#c9cbd0', '#8b8f97']
    labels += ['redesigned,\nsimulation', 'redesigned,\ninside the filter']
    vals += [sim['held'][0], f_v]
    cols += ['#9cc3f0', '#257de0']
    _bars(axs[0], labels, vals, cols)
    axs[0].set_title('Speed, 200 ms ahead', loc='left')
    axs[0].set_ylabel('change in error from the network [%]')
    _bars(axs[1], ['simulation,\ncommands known', 'simulation,\ncommands held', 'inside the filter'],
          [sim['known'][1], sim['held'][1], f_p], ['#c7dcf6', '#9cc3f0', '#257de0'])
    axs[1].set_title('Heading, 200 ms ahead (redesigned)', loc='left')
    lo = min(min(np.min(v) for v in vals), min(np.min(v) for v in sim['known'][1:] + [f_p])) - 6
    hi = max(max(np.max(v) for v in vals), 0) + 6
    for ax in axs:
        ax.set_ylim(lo, hi)
    fig.tight_layout()
    save(fig, 'nn_sim_vs_filter.png')


def main():
    lad, yw, meth, fin, nn2 = (load(n) for n in ('jf_ladder.json', 'jf_yaw.json', 'jf_methods.json', 'jf_final.json',
                                                 'nn2.json'))
    choice = load('choice.json') or {'speed': 'M6'}
    if lad:
        fig_ladder(lad, choice)
    if yw:
        fig_yaw(yw)
    if meth:
        key = ['1A', '1C (repo)', '1C', '1C + tyre', '1C + NN + tyre']
        fig_horizon(meth, key)
        rows = [n for n in ('1A (car)', '1A', '1A + tyre', '1A + NN', '1A + NN + tyre', '1C (repo)', '1C', '1C + tyre',
                            '1C + tyre (team values)', '1C + tyre + current', '1C + bias + tyre', '1C + NN',
                            '1C + NN + tyre') if n in meth]
        fig_methods(meth, fin, rows)
        fig_dropout(meth, ['1A (car)', '1A', '1C (repo)', '1C', '1C + tyre', '1C + NN + tyre'])
        W = choice['speed']
        if nn2 and f'{W}-st' in nn2 and '1C + NN + tyre' in meth:
            fig_nn(nn2, meth, f'{W}-st', '1C + tyre', '1C + NN + tyre')


if __name__ == '__main__':
    main()
