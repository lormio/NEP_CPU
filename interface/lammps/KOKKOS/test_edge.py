#!/usr/bin/env python3
"""Edge-case comparison of `pair_style nep` (CPU) and `pair_style nep/kk`.

Covers what test_compare.py does not: pair_coeff element order different from the model, more LAMMPS
types than model types (NULL types are rejected by the CPU `nep` style itself), isolated atoms and a vacuum slab, per-atom virial
(compute stress/atom), the chunk/sort/table options, multi-step MD with neighbor-list reuse, and
re-issuing pair_coeff with a different model.

  python3 test_edge.py --lmp /path/to/lmp [--threads 4 | --gpu] [--only NAME] [--keep]
"""
import argparse, pathlib, random, re, shutil, subprocess, sys, tempfile

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here / '../../../tests/api'))
sys.path.insert(0, str(here))
import fixtures  # noqa: E402
from test_compare import structure  # noqa: E402

LAUNCH = []


def write_data(path, atoms, L, ntypes, masses, zpad=0.0):
    with open(path, 'w') as f:
        f.write('NEP kk edge test\n\n%d atoms\n%d atom types\n\n' % (len(atoms), ntypes))
        f.write('0 %.10f xlo xhi\n0 %.10f ylo yhi\n0 %.10f zlo zhi\n' % (L, L, L + zpad))
        f.write('\nMasses\n\n')
        for t in range(1, ntypes + 1):
            f.write('%d %s\n' % (t, masses[t - 1]))
        f.write('\nAtoms # atomic\n\n')
        for n, (t, p) in enumerate(atoms, 1):
            f.write('%d %d %.12f %.12f %.12f\n' % (n, t, *p))


INPUT = """units metal
atom_style atomic
boundary p p p
newton on
neighbor 1.0 bin
neigh_modify every {every} delay 0 check no
read_data {data}
pair_style {style}
{coeff}
compute pe all pe/atom
compute s all centroid/stress/atom NULL
compute sv all stress/atom NULL
thermo_style custom step pe press pxx pyy pzz pxy pxz pyz
thermo_modify format float %.12g
{md}
dump d all custom {dstep} {dump} id x y z fx fy fz c_pe c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6] c_s[7] c_s[8] c_s[9] &
  c_sv[1] c_sv[2] c_sv[3] c_sv[4] c_sv[5] c_sv[6]
dump_modify d sort id format float %.12g
run {steps}
"""


def run(lmp, wd, tag, data, style, coeff, extra, steps=0, md='', every=1):
    inp = wd / ('in_' + tag)
    dump = wd / ('dump_' + tag)
    inp.write_text(INPUT.format(data=data, style=style, coeff=coeff, dump=dump, steps=steps, md=md, every=every,
                                 dstep=max(steps, 1)))
    cmd = LAUNCH + [lmp] + extra + ['-in', str(inp), '-log', 'none']
    r = subprocess.run(cmd, cwd=wd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0 or not dump.exists():
        raise RuntimeError('%s failed:\n%s\n%s' % (style, r.stdout[-1500:], r.stderr[-1500:]))
    lines = r.stdout.splitlines()
    th = []   # last thermo row of the (last) run: pe press pxx ... pyz
    for n, l in enumerate(lines):
        if l.split()[:1] == ['Step']:
            m = n + 1
            while m < len(lines) and not lines[m].startswith('Loop time'):
                th = [float(v) for v in lines[m].split()[1:]]
                m += 1
    # last dumped frame (step 0 for run 0, the final step for MD)
    rows = [l.split() for l in dump.read_text().split('ITEM: ATOMS')[-1].splitlines()[1:] if l.strip()]
    return [[float(v) for v in row] for row in rows], th


def compare(ref, got, tref, tgot, tol):
    # columns: id x y z fx fy fz pe | centroid stress s1..s9 | stress/atom sv1..sv6
    # (CPU nep fills only the centroid per-atom virial, so stress/atom is compared kk-internally:
    #  nep/kk puts the same j-assigned pair terms into both)
    scale_f = max(1.0, max(abs(v) for r in ref for v in r[4:7]))
    scale_s = max(1.0, max(abs(v) for r in ref for v in r[8:17]))
    dx = max(abs(a - b) for r, g in zip(ref, got) for a, b in zip(r[1:4], g[1:4]))
    df = max(abs(a - b) for r, g in zip(ref, got) for a, b in zip(r[4:7], g[4:7]))
    de = max(abs(r[7] - g[7]) for r, g in zip(ref, got))
    ds = max(abs(a - b) for r, g in zip(ref, got) for a, b in zip(r[8:17], g[8:17]))
    dsv = max(abs(a - b) for g in got for a, b in zip(g[8:14], g[17:23]))
    dt = max([abs(a - b) for a, b in zip(tref, tgot)] or [0.0])
    ok = (len(ref) == len(got) and dx < tol and df < tol * scale_f and de < tol * scale_f and ds < tol * scale_s and dsv < tol * scale_s
          and dt < tol * 1e3)
    return ok, 'dx=%.1e dF=%.1e dE=%.1e dScentroid=%.1e kk|S-Sc|=%.1e dthermo=%.1e (|F|max=%.2f |S|max=%.1f)' % (
        dx, df, de, ds, dsv, dt, scale_f, scale_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lmp', required=True)
    ap.add_argument('--ref-lmp', default='')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--tol', type=float, default=1e-9)
    ap.add_argument('--launcher', default='')
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()
    global LAUNCH
    LAUNCH = args.launcher.split()
    refbin = args.ref_lmp or args.lmp
    kk = (['-k', 'on', 'g', '1'] if args.gpu else ['-k', 'on', 't', str(args.threads)])
    kk += ['-sf', 'kk', '-pk', 'kokkos', 'newton', 'on', 'neigh', 'half']

    tmp = pathlib.Path(tempfile.mkdtemp(prefix='nepkk_edge_'))
    m_all = tmp / 'm_all.txt'          # typewise + ZBL typewise + all many-body terms, L_max 4
    m_all.write_text(fixtures.model_text(typewise=True, zbl='zbl 2 4 0.65'))
    m_l6 = tmp / 'm_l6.txt'
    m_l6.write_text(fixtures.model_text(l_max=6, zbl='zbl 1 3.5'))
    m_mb1 = tmp / 'm_mb1.txt'
    m_mb1.write_text(fixtures.model_text(l_max=4, flags=(1, 1, 1, 0, 0, 0), typewise=True))
    m_flex = tmp / 'm_flex.txt'
    m_flex.write_text(fixtures.model_text(l_max=8, typewise=True, zbl='zbl 0 0'))

    atoms, L, _ = structure(3, tilt=0.0)
    # 2 types, as in the model (1 = Si-ish site, 2 = C-ish site in test_compare)
    d2 = tmp / 'd2'; write_data(d2, atoms, L, 2, ['12.01', '28.09'])
    # 3 LAMMPS types: split type 2 into 2 and 3
    rng = random.Random(3)
    a3 = [((3 if (t == 2 and rng.random() < 0.5) else t), p) for t, p in atoms]
    d3 = tmp / 'd3'; write_data(d3, a3, L, 3, ['12.01', '28.09', '12.01'])
    # vacuum slab along z plus one isolated atom in the middle of the vacuum
    av = list(atoms) + [(1, [L / 2, L / 2, L + 7.5])]
    dv = tmp / 'dv'; write_data(dv, av, L, 2, ['12.01', '28.09'], zpad=15.0)

    md = 'velocity all create 2000 4321 loop geom\nfix 1 all nve\ntimestep 0.0005\nthermo 40'

    cases = [
        # name, data, coeff for nep, kk style options, steps, md, every
        ('swapped_elements', d2, 'pair_coeff * * {m_all} Si C', '', 0, '', 1),
        ('three_types', d3, 'pair_coeff * * {m_all} C Si Si', '', 0, '', 1),
        ('three_types_swapped', d3, 'pair_coeff * * {m_mb1} Si C C', '', 0, '', 1),
        ('vacuum_isolated', dv, 'pair_coeff * * {m_all} C Si', '', 0, '', 1),
        ('l6_zbl_fixed', d2, 'pair_coeff * * {m_l6} C Si', '', 0, '', 1),
        ('flex_l8', d3, 'pair_coeff * * {m_flex} Si C Si', '', 0, '', 1),
        ('chunk7', d3, 'pair_coeff * * {m_all} C Si Si', 'chunk 7', 0, '', 1),
        ('sort', d3, 'pair_coeff * * {m_all} C Si C', 'sort', 0, '', 1),
        ('sort_chunk50', d3, 'pair_coeff * * {m_flex} Si C Si', 'sort chunk 50', 0, '', 1),
        ('recoeff', d2, 'pair_coeff * * {m_l6} C Si\npair_coeff * * {m_all} Si C', '', 0, '', 1),
        # second model larger than the first (descriptor 33 -> 39): workspace must be reallocated
        ('recoeff_grow', d2, 'pair_coeff * * {m_all} Si C\npair_coeff * * {m_l6} C Si', '', 0, '', 1),
        # re-issued pair_style without pair_coeff must switch table -> analytic (kk side only)
        ('restyle_analytic', d2, 'pair_coeff * * {m_all} C Si\n{restyle}', 'table', 0, '', 1),
        ('md_every10', d2, 'pair_coeff * * {m_all} C Si', '', 200, md, 10),
        ('md_every10_l8_sort_chunk', d3, 'pair_coeff * * {m_flex} Si C Si', 'sort chunk 33', 200, md, 10),
        ('md_vacuum', dv, 'pair_coeff * * {m_mb1} C Si', '', 200, md, 5),
    ]
    failures = 0
    for name, data, coeff, opts, steps, mdl, every in cases:
        if args.only not in name:
            continue
        coeff = coeff.format(m_all=m_all, m_l6=m_l6, m_mb1=m_mb1, m_flex=m_flex, restyle='{restyle}')
        wd = tmp / ('w_' + name); wd.mkdir()
        try:
            ref, tref = run(refbin, wd, 'ref', data, 'nep', coeff.replace('{restyle}', ''), [], steps, mdl, every)
            got, tgot = run(args.lmp, wd, 'kk', data, ('nep/kk ' + opts).strip(),
                            coeff.replace('{restyle}', 'pair_style nep/kk analytic'), kk, steps, mdl, every)
        except Exception as e:  # noqa: BLE001
            print('ERROR %-28s %s' % (name, str(e)[-600:])); failures += 1; continue
        # MD runs amplify roundoff: allow a looser tolerance after 200 steps
        ok, msg = compare(ref, got, tref, tgot, args.tol if steps == 0 else 1e-6)
        print('%-5s %-28s %s' % ('ok' if ok else 'FAIL', name, msg))
        failures += 0 if ok else 1
    print('workdir:', tmp if args.keep else '(removed)')
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
