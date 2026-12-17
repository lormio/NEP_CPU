#!/usr/bin/env python3
"""Generate nep_kokkos_utilities.h (device-callable NEP math) from src/nep_utilities.h.

The CPU header uses global constant arrays that device code cannot read, so every
function that needs them takes a `const NEPTab& tab` (pointers into a device View).
Run from anywhere:  python3 gen_utilities.py
"""
import re, pathlib

here = pathlib.Path(__file__).resolve().parent
src = (here / '../../../src/nep_utilities.h').resolve().read_text().split('\n')

# keep the math between complex_product and the table section, drop the charge ANN
start = next(i for i, l in enumerate(src) if l.startswith('void complex_product'))
end = next(i for i, l in enumerate(src) if l.startswith('#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS'))
lines = src[start:end]

# split into top-level blocks (optional template line + function)
blocks, cur = [], []
for l in lines:
    cur.append(l)
    if l == '}':
        blocks.append('\n'.join(cur).strip('\n'))
        cur = []
blocks = [b for b in blocks if 'apply_ann_one_layer_charge' not in b]

TABLES = ['C3B', 'C4B2', 'C4B_123', 'C4B_233', 'C4B_134', 'C4B', 'C5B']
def fname(b):
    m = re.search(r'^(?:void|double|inline int)\s+(\w+)\(', b, re.M)
    return m.group(1)
names = [fname(b) for b in blocks]

def uses_tab_direct(b):
    return bool(re.search(r'\b(' + '|'.join(TABLES) + r')\[|Z_COEFFICIENT_', b))

need = {n for n, b in zip(names, blocks) if uses_tab_direct(b)}
changed = True
while changed:
    changed = False
    for n, b in zip(names, blocks):
        if n in need:
            continue
        for m in need:
            if re.search(r'\b' + m + r'\s*(<\s*\w+\s*>)?\s*\(', b):
                need.add(n); changed = True; break

out = []
for n, b in zip(names, blocks):
    # math functions
    b = re.sub(r'(?<![\w:.])(cos|sin|exp|tanh|sqrt|pow)\(', r'Kokkos::\1(', b)
    # tables
    for t in TABLES:
        b = re.sub(r'\b' + t + r'\[', 'tab.' + t + '[', b)
    b = re.sub(r'Z_COEFFICIENT_(\d)\[n1\]\[n2\]', r'tab.Z[zoff(\1) + n1 * (\1 + 1) + n2]', b)
    # calls into functions needing tab
    for m in need:
        b = re.sub(r'(?<![\w])(' + m + r')(\s*<\s*\w+\s*>)?\(\s*', lambda mo: mo.group(1) + (mo.group(2) or '') + '(tab, ' if not re.match(r'(void|double|inline int)', '') else '', b)
    # definition: fix the header (it was also matched by the call regex)
    if n in need:
        b = re.sub(r'^((?:void|double|inline int)\s+' + n + r'(?:\s*<\s*\w+\s*>)?)\(tab, \s*', r'\1(\n  const NEPTab& tab,\n  ', b, count=1, flags=re.M)
    # qualifiers
    if b.startswith('template'):
        first, rest = b.split('\n', 1)
        b = first + '\nKOKKOS_INLINE_FUNCTION\n' + rest
    else:
        b = 'KOKKOS_INLINE_FUNCTION\n' + b
    b = b.replace('inline int get_c_index', 'int get_c_index')
    # per-atom workspace arrays may be strided (coalesced LayoutLeft on GPUs): use the SV accessor
    if n in ('accumulate_s', 'accumulate_s_one', 'find_q', 'find_q_one'):
        b = re.sub(r'(?:const )?double\* s\b', 'const SV s', b)
    if n == 'find_q':
        b = re.sub(r'double\* q\)', 'const SV q)', b)
    if n in ('calculate_s_one', 'accumulate_f12'):
        b = re.sub(r'const double\* Fp\b', 'const SV Fp', b)
        b = re.sub(r'const double\* sum_fxyz\b', 'const SV sum_fxyz', b)
    # compile-time specialisation: LMAX caps the angular order compiled in, MB the many-body
    # terms (0: none, 1: q_222/q_1111/q_112, 2: all). Dead branches vanish, so the register
    # allocator no longer sizes the kernels for L = 8 and q_123/q_233/q_134 when the model
    # does not use them. LMAX = 8, MB = 2 is the generic version.
    if n in ('accumulate_s', 'find_q', 'accumulate_f12'):
        b = re.sub(r'if \(L_max >= (\d)\)', r'if (LMAX >= \1 && L_max >= \1)', b)
        for flag, lvl in (('has_q_222', 1), ('has_q_1111', 1), ('has_q_112', 1),
                          ('has_q_123', 2), ('has_q_233', 2), ('has_q_134', 2)):
            b = re.sub(r'if \(' + flag + r'\)', 'if (MB >= %d && %s)' % (lvl, flag), b)
        b = b.replace('if (has_q_123 || has_q_233)', 'if (MB >= 2 && (has_q_123 || has_q_233))')
        b = b.replace('if (num_L > L_max)', 'if (MB >= 1 && num_L > L_max)')
        b = 'template <int LMAX, int MB>\n' + b
    out.append(b)

hdr = '''/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/
// GENERATED by gen_utilities.py from src/nep_utilities.h -- do not edit by hand.
// Device-callable (Kokkos) copy of the NEP descriptor/force math. Constant tables are
// passed via NEPTab because device code cannot read host globals.
#pragma once

#include <Kokkos_Core.hpp>

namespace nep_kk {

constexpr int MAX_NEURON = 120;
constexpr int NUM_OF_ABC = 80;
constexpr int MAX_NUM_N = 17;
constexpr int MAX_DIM = 103;
constexpr int MAX_DIM_ANGULAR = 90;
constexpr double K_C_SP = 14.399645;
constexpr double PI = 3.141592653589793;
constexpr double PI_HALF = 1.570796326794897;
// radial-function table (same grid as the CPU USE_TABLE_FOR_RADIAL_FUNCTIONS build)
constexpr int TABLE_LENGTH = 2001;
constexpr int TABLE_SEGMENTS = TABLE_LENGTH - 1;
constexpr double TABLE_RESOLUTION = 0.0005;

struct NEPTab {
  const double* C3B;
  const double* C4B;
  const double* C5B;
  const double* C4B2;
  const double* C4B_123;
  const double* C4B_233;
  const double* C4B_134;
  const double* Z;   // Z_COEFFICIENT_1..8, each (L+1)x(L+1) row-major, concatenated
  const double* COV; // covalent radii (94)
};

// strided view of one per-atom row of a workspace: element k lives at p[k * st]
// (st = 1 for contiguous rows, st = number of rows for coalesced LayoutLeft storage)
struct SV {
  double* p;
  int st;
  KOKKOS_INLINE_FUNCTION double& operator[](int k) const { return p[(size_t)k * st]; }
  KOKKOS_INLINE_FUNCTION SV operator+(int k) const { return SV{p + (size_t)k * st, st}; }
};
KOKKOS_INLINE_FUNCTION SV make_sv(double* p, int st) { return SV{p, st}; }

// offset of Z_COEFFICIENT_L inside NEPTab::Z
KOKKOS_INLINE_FUNCTION constexpr int zoff(int L)
{
  return L * (L + 1) * (2 * L + 1) / 6 - 1;  // sum_{m=2..L} m^2 (non-recursive: GPU-safe)
}

'''
(here / 'nep_kokkos_utilities.h').write_text(hdr + '\n\n'.join(out) + '\n\n} // namespace nep_kk\n')
print('wrote', len(out), 'functions; tab-needing:', sorted(need))
