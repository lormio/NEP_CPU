#!/usr/bin/env python3
"""Parse BENCH lines from raw/*.log -> results.csv, PDF figures and LaTeX tables in
../../interface/lammps/KOKKOS/report/.   usage: python3 make_figs.py
(If raw/ is absent, results.csv is read instead, so the figures can be regenerated from a clone.)"""
import csv, glob, pathlib, re, statistics as st
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

here = pathlib.Path(__file__).resolve().parent
out = here / '../../interface/lammps/KOKKOS/report'
STEPS = 100
rows = {}                                   # (config, atoms) -> [loop times]
for f in glob.glob(str(here / 'raw/*.log')):
    for l in open(f):
        m = re.match(r'BENCH (\S+)_r(\d+) rep=\d+ run=\d+ loop=([\d.]+) atoms=(\d+)', l)
        if m: rows.setdefault((m.group(1), int(m.group(4))), []).append(float(m.group(3)))
if rows:
    with open(here / 'results.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['config', 'atoms', 'median_loop_s', 'n_runs', 'atom_steps_per_s'])
        for (c, n), v in sorted(rows.items()):
            w.writerow([c, n, '%.4f' % st.median(v), len(v), '%.4g' % (n * STEPS / st.median(v))])
    med = {k: st.median(v) for k, v in rows.items()}
else:
    med = {(r['config'], int(r['atoms'])): float(r['median_loop_s']) for r in csv.DictReader(open(here / 'results.csv'))}

# Okabe-Ito colour-blind-safe palette; colour = code, marker/line = hardware class
S = {  # key: (label, colour, marker, linestyle)
    'nep_mpi128':       ('LAMMPS nep, CPU node (128 MPI)',       '#000000', 'o', '-'),
    'kkomp16x8':        ('nep/kk analytic, CPU node',            '#8c8c8c', 's', '--'),
    'kkomp16x8tab':     ('nep/kk table, CPU node',               '#555555', 'D', '--'),
    'mi210_nepkk':      ('nep/kk analytic, MI210',               '#D55E00', 'o', '-'),
    'mi210_nepkktable': ('nep/kk table, MI210',                  '#E69F00', 's', '-'),
    'mi210_gpumdhead':  ('GPUMD, MI210',                         '#CC79A7', '^', ':'),
    'a100_nepkk':       ('nep/kk analytic, A100',                '#0072B2', 'o', '-'),
    'a100_nepkktable':  ('nep/kk table, A100',                   '#56B4E9', 's', '-'),
    'a100_gpumdhead':   ('GPUMD, A100',                          '#009E73', '^', ':'),
}
def series(key):
    pts = sorted((n, t) for (c, n), t in med.items() if c == key)
    return [p[0] for p in pts], [p[1] for p in pts]

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.alpha': .25, 'grid.linewidth': .5, 'savefig.bbox': 'tight', 'axes.axisbelow': True,
                     'legend.frameon': False})
kfmt = FuncFormatter(lambda v, _: '%dk' % round(v / 1000))

# (a) throughput vs size: legend below the axes in two columns, so the plot uses the full text width
fig, ax = plt.subplots(figsize=(6.4, 3.7))
for k, (lab, col, mk, ls) in S.items():
    n, t = series(k)
    if n: ax.plot(n, [a * STEPS / b / 1e6 for a, b in zip(n, t)], color=col, marker=mk, ls=ls, lw=1.6, ms=5, label=lab)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([8000, 27000, 64000, 125000, 216000]); ax.xaxis.set_major_formatter(kfmt); ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ''))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '%g' % v)); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: '%g' % v if v in (2, 3, 5, 7) else ''))
ax.set_xlabel('number of atoms'); ax.set_ylabel('throughput (million atom-steps / s)')
ax.legend(ncol=2, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.19), columnspacing=1.5)
fig.savefig(out / 'fig_throughput.pdf'); plt.close(fig)

# (b) speed-up vs LAMMPS nep on the full CPU node: grouped bars (27k, 125k), reference line at 1
gk = [k for k in S if k.startswith(('mi210', 'a100'))]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
w = .38
for off, n0, shade in ((-w / 2, 27000, 1.0), (w / 2, 125000, .55)):
    ref = dict(zip(*series('nep_mpi128')))[n0]
    for i, k in enumerate(gk):
        t = dict(zip(*series(k))).get(n0)
        if t:
            ax.bar(i + off, ref / t, w, color=S[k][1], alpha=shade, edgecolor='white', linewidth=.5)
            ax.text(i + off, ref / t + .08, '%.1f' % (ref / t), ha='center', va='bottom', fontsize=6.5)
ax.axhline(1, color='k', lw=.8, ls='--')
ax.set_xticks(range(len(gk))); ax.set_xticklabels([S[k][0].replace('nep/kk ', 'nep/kk\n').replace(', ', '\n') for k in gk], fontsize=7)
ax.set_ylabel('speed-up vs LAMMPS nep,\n128-core CPU node'); ax.grid(axis='x', visible=False)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color='#555555', label='27k atoms'), Patch(color='#555555', alpha=.55, label='125k atoms'),
                   Line2D([0], [0], color='k', lw=.8, ls='--', label='LAMMPS nep, CPU node')], loc='upper left', fontsize=8)
fig.savefig(out / 'fig_speedup.pdf'); plt.close(fig)

# (c) optimisation history: loop time of 100 steps after each step, relative to "before" (from TESTING_GPU.md)
hist = [('MI210\nanalytic\n27k', 5.43, 3.50, 2.65, 1.84), ('MI210\ntable\n27k', 5.23, 2.54, 2.09, 1.25),
        ('MI210\nanalytic\n125k', 27.7, 15.7, 11.4, 7.72), ('MI210\ntable\n125k', 27.6, 11.3, 8.89, 5.10),
        ('A100\nanalytic\n27k', 1.45, 1.34, 1.22, 0.56), ('A100\ntable\n27k', 1.87, 1.24, 1.12, 0.45),
        ('A100\nanalytic\n125k', 6.80, 7.05, 5.48, 2.78), ('A100\ntable\n125k', 7.22, 6.37, 5.06, 2.28)]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
cols = ['#b0b0b0', '#56B4E9', '#0072B2', '#D55E00']
names = ['before', '(1) workspace rows', '(2) split + specialised', '(3) per-n angular sums']
for j in range(4):
    ax.bar([i + (j - 1.5) * .2 for i in range(len(hist))], [h[1 + j] / h[1] for h in hist], .2, color=cols[j], label=names[j])
for i, h in enumerate(hist): ax.text(i, 1.06, '%.1f\u00d7' % (h[1] / h[4]), ha='center', va='bottom', fontsize=8, fontweight='bold', color='#D55E00')
ax.set_xticks(range(len(hist))); ax.set_xticklabels([h[0] for h in hist], fontsize=7)
ax.set_ylabel('loop time relative to before'); ax.set_ylim(0, 1.35); ax.set_yticks([0, .25, .5, .75, 1.0])
ax.grid(axis='x', visible=False); ax.legend(ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), columnspacing=1.0, handlelength=1.2)
fig.savefig(out / 'fig_history.pdf'); plt.close(fig)

# (d) scaling: time per atom-step vs N and the fit t = a + b N of the large-N points (A100 codes)
fig, ax = plt.subplots(figsize=(6.4, 3.4)); fits = []
for k in ('a100_nepkk', 'a100_nepkktable', 'a100_gpumdhead'):
    n, t = series(k)
    if len(n) < 3: continue
    n = np.array(n, float); t = np.array(t)
    b, a = np.polyfit(n[2:], t[2:], 1)                   # points >= 64k atoms
    fits.append((S[k][0], a / STEPS * 1e3, 1e-6 * STEPS / b))
    ax.plot(n, t / n / STEPS * 1e6, color=S[k][1], marker=S[k][2], ls=S[k][3], lw=1.6, ms=5, label=S[k][0])
    ax.axhline(b / STEPS * 1e6, color=S[k][1], lw=.7, alpha=.5)
ax.set_xscale('log'); ax.set_xticks([8000, 27000, 64000, 125000, 216000]); ax.xaxis.set_major_formatter(kfmt)
ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ''))
ax.set_xlabel('number of atoms'); ax.set_ylabel('time per atom-step (\u00b5s)'); ax.set_ylim(0)
ax.legend(fontsize=8, loc='upper right'); fig.savefig(out / 'fig_scaling.pdf'); plt.close(fig)
with open(out / 'table_fit.tex', 'w') as fh:
    fh.write('\\begin{tabular}{lcc}\\toprule\n code (A100) & fixed cost (ms/step) & asymptote ($10^6$ atom-steps/s)\\\\\\midrule\n')
    for lab, a, asym in fits: fh.write(' %s & %.2f & %.1f\\\\\n' % (lab.replace('_', '\\_'), a, asym))
    fh.write('\\bottomrule\\end{tabular}\n')
for f in fits: print('fit %-26s fixed %.2f ms/step   asymptote %.1f M atom-steps/s' % f)

# LaTeX table: loop time (s, 100 steps) at all sizes; tabular sized to the text width
sizes = sorted({n for (_, n) in med})
with open(out / 'table_bench.tex', 'w') as fh:
    fh.write('\\begin{tabular}{l' + 'r' * len(sizes) + '}\\toprule\n')
    fh.write('loop time (s), 100 steps & ' + ' & '.join('%dk' % (n // 1000) for n in sizes) + '\\\\\\midrule\n')
    for i, (k, (lab, *_r)) in enumerate(S.items()):
        d = dict(zip(*series(k)))
        if i in (1, 3, 6): fh.write('\\addlinespace\n')
        if d: fh.write(lab.replace('_', '\\_') + ' & ' + ' & '.join('%.2f' % d[n] if n in d else '--' for n in sizes) + '\\\\\n')
    fh.write('\\bottomrule\\end{tabular}\n')
print('wrote figures/tables;', len(med), 'series points')
