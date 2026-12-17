#!/usr/bin/env python3
"""Compare `pair_style nep` (CPU) with `pair_style nep/kk` on synthetic models.

Uses the fixture generator of tests/api/fixtures.py (ordinary, typewise, fixed/typewise/flexible ZBL,
all angular orders) on a perturbed two-species diamond-like cell and checks energy, per-atom
energy, forces and the global virial.

  python3 test_compare.py --lmp /path/to/lmp [--threads 4] [--gpu] [--only zbl] [--keep]

--gpu runs the Kokkos side with `-k on g 1` instead of OpenMP threads.
"""
import argparse, itertools, math, os, pathlib, random, re, subprocess, sys, tempfile

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here / '../../../tests/api'))
import fixtures  # noqa: E402


def structure(nrep=3, a=4.4, seed=7, tilt=0.0):
    """Perturbed zincblende-like cell, alternating C/Si, optionally triclinic."""
    rng = random.Random(seed)
    base = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
            (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)]
    atoms = []
    for i, j, k in itertools.product(range(nrep), repeat=3):
        for n, (x, y, z) in enumerate(base):
            t = 1 if n >= 4 else 2
            pos = [(x + i) * a, (y + j) * a, (z + k) * a]
            pos = [p + rng.uniform(-0.12, 0.12) for p in pos]
            atoms.append((t, pos))
    L = a * nrep
    return atoms, L, tilt * L


def write_data(path, atoms, L, tilt):
    with open(path, 'w') as f:
        f.write('NEP kk test\n\n%d atoms\n2 atom types\n\n' % len(atoms))
        f.write('0 %.10f xlo xhi\n0 %.10f ylo yhi\n0 %.10f zlo zhi\n' % (L, L, L))
        if tilt:
            f.write('%.10f %.10f %.10f xy xz yz\n' % (tilt, 0.5 * tilt, 0.3 * tilt))
        f.write('\nMasses\n\n1 12.01\n2 28.09\n\nAtoms # atomic\n\n')
        for n, (t, p) in enumerate(atoms, 1):
            f.write('%d %d %.12f %.12f %.12f\n' % (n, t, *p))


LAUNCH = []

INPUT = """units metal
atom_style atomic
boundary p p p
newton on
neighbor 1.0 bin
neigh_modify every 1 delay 0 check no
read_data {data}
pair_style {style}
pair_coeff * * {model} C Si
compute pe all pe/atom
thermo_style custom step pe press pxx pyy pzz pxy pxz pyz
thermo_modify format float %.12g
dump d all custom 1 {dump} id fx fy fz c_pe
dump_modify d sort id format float %.12g
run 0
"""


def run(lmp, workdir, data, model, style, extra):
    tag = re.sub(r'[^A-Za-z0-9]+', '_', style)
    inp = workdir / ('in_' + tag)
    dump = workdir / ('dump_' + tag)
    inp.write_text(INPUT.format(data=data, style=style, model=model, dump=dump))
    cmd = LAUNCH + [lmp] + extra + ['-in', str(inp), '-log', 'none', '-screen', 'none']
    r = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0:
        raise RuntimeError('%s failed:\n%s\n%s' % (style, r.stdout[-2000:], r.stderr[-2000:]))
    rows = [l.split() for l in dump.read_text().split('ITEM: ATOMS')[1].splitlines()[1:] if l.strip()]
    arr = [[float(v) for v in row] for row in rows]
    # global quantities from a second pass via the log is overkill: use thermo from stdout
    return arr


def thermo(lmp, workdir, data, model, style, extra):
    tag = re.sub(r'[^A-Za-z0-9]+', '_', style)
    inp = workdir / ('in_' + tag)
    cmd = LAUNCH + [lmp] + extra + ['-in', str(inp), '-log', 'none']
    r = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    lines = r.stdout.splitlines()
    for n, l in enumerate(lines):
        if l.split()[:1] == ['Step'] or 'Step' in l.split()[:1]:
            return [float(v) for v in lines[n + 1].split()[1:]]
    raise RuntimeError('no thermo output:\n' + r.stdout[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lmp', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--tol', type=float, default=1e-9)
    ap.add_argument('--nrep', type=int, default=2)
    ap.add_argument('--launcher', default='', help='e.g. "srun -n 4 -c 4" for MPI runs (applied to both styles)')
    ap.add_argument('--table', action='store_true', help='test pair_style nep/kk table against a CPU binary built with -DUSE_TABLE_FOR_RADIAL_FUNCTIONS')
    ap.add_argument('--opts', default='', help='extra nep/kk pair_style keywords, e.g. "sort chunk 7"')
    ap.add_argument('--ref-lmp', default='', help='binary used for the CPU `nep` reference (default: --lmp)')
    ap.add_argument('--keep', action='store_true')
    args = ap.parse_args()
    global LAUNCH
    LAUNCH = args.launcher.split()

    cases = {'ordinary': {}, 'typewise': dict(typewise=True),
             'zbl_fixed': dict(zbl='zbl 1 3.5'),
             'zbl_typewise': dict(zbl='zbl 2 4 0.65', typewise=True),
             'zbl_flexible': dict(zbl='zbl 0 0')}
    for name, opt in fixtures.angular_cases().items():
        if opt.get('kind', 'nep') == 'nep':
            cases['ang_' + name] = opt
    # cover every compiled angular specialisation of nep/kk (LMAX, MB): no many-body terms,
    # only q_222/q_1111/q_112, and the generic version without many-body terms
    cases['mb0_l4'] = dict(l_max=4, flags=(0, 0, 0, 0, 0, 0))
    cases['mb1_l4_zbl_typewise'] = dict(l_max=4, flags=(1, 1, 1, 0, 0, 0), zbl='zbl 2 4 0.65', typewise=True)
    cases['mb0_l6'] = dict(l_max=6, flags=(0, 0, 0, 0, 0, 0))
    cases = {k: v for k, v in cases.items() if args.only in k}

    kk_extra = ['-k', 'on', 'g', '1'] if args.gpu else ['-k', 'on', 't', str(args.threads)]
    kk_extra += ['-sf', 'kk', '-pk', 'kokkos', 'newton', 'on', 'neigh', 'half']

    tmp = pathlib.Path(tempfile.mkdtemp(prefix='nepkk_'))
    atoms, L, tilt = structure(args.nrep, tilt=0.0)
    failures = 0
    for tri in (False, True):
        a2, L2, t2 = structure(args.nrep, tilt=0.12 if tri else 0.0)
        data = tmp / ('data_tri' if tri else 'data')
        write_data(data, a2, L2, t2)
        for name, opt in cases.items():
            model = tmp / (name + '.txt')
            model.write_text(fixtures.model_text(**opt))
            wd = tmp / ('w_' + name + ('_tri' if tri else ''))
            wd.mkdir()
            try:
                kk_style = ('nep/kk table ' if args.table else 'nep/kk ') + args.opts
                kk_style = kk_style.strip()
                refbin = args.ref_lmp or args.lmp
                ref = run(refbin, wd, data, model, 'nep', [])
                got = run(args.lmp, wd, data, model, kk_style, kk_extra)
                tref = thermo(refbin, wd, data, model, 'nep', [])
                tgot = thermo(args.lmp, wd, data, model, kk_style, kk_extra)
            except Exception as e:  # noqa: BLE001
                print('ERROR %-24s tri=%d: %s' % (name, tri, e)); failures += 1; continue
            maxf = max(abs(r[1 + k] - g[1 + k]) for r, g in zip(ref, got) for k in range(3))
            maxe = max(abs(r[4] - g[4]) for r, g in zip(ref, got))
            maxt = max(abs(a - b) for a, b in zip(tref, tgot))
            scale = max(1.0, max(abs(r[1 + k]) for r in ref for k in range(3)))
            ok = maxf < args.tol * scale and maxe < args.tol * scale and maxt < args.tol * 1e3
            print('%-5s %-24s tri=%d  max|dF|=%.2e max|dE_atom|=%.2e max|dthermo|=%.2e  (|F|max=%.2f)'
                  % ('ok' if ok else 'FAIL', name, tri, maxf, maxe, maxt, scale))
            failures += 0 if ok else 1
    print('workdir:', tmp if args.keep else '(removed)')
    if not args.keep:
        import shutil; shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
