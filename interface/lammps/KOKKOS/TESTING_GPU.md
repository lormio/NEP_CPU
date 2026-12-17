# Kokkos NEP (`pair_style nep/kk`) – build and test

Pure Kokkos code (no CUDA/HIP sources): the same files build for NVIDIA, AMD, OpenMP and Serial.
Supports ordinary NEP (no charge), typewise cutoffs, and fixed/typewise/flexible ZBL.
Requires `-pk kokkos newton on neigh half` (the style internally uses a full list; LAMMPS refuses `neigh full` together with `newton on`, so the package option must be `neigh half`). Double precision only.

## Radial functions: analytic or tabulated
`pair_style nep/kk` (= `analytic`, default, exact parity with CPU `nep`) or `pair_style nep/kk table`.
The table path interpolates linearly on the same 2001-point grid as the CPU `USE_TABLE_FOR_RADIAL_FUNCTIONS`
build (tables are built on the device in `coeff`), so it matches a CPU binary built with
`-DCMAKE_CXX_FLAGS=-DUSE_TABLE_FOR_RADIAL_FUNCTIONS` to ~1e-12 and differs from analytic by ~1e-8.
Test it with `test_compare.py --table --lmp <binary built with that flag>`.

Timing (27000-atom diamond, 100 NVE steps, whole-run loop time, single GPU; the LAMMPS `Pair` timer is not usable
because kernel launches are asynchronous), after the register-pressure fixes below: A100 analytic 0.56 s vs table 0.45 s,
MI210 analytic 1.84 s vs table 1.25 s. `table` is faster on both GPUs; `analytic` stays the default only because it
gives exact parity with the default CPU `nep` build. (Before the fixes the table was not faster: A100 1.45 vs 1.86 s.)

## Install into LAMMPS
    interface/lammps/KOKKOS/Install.sh /path/to/lammps     # after installing USER-NEP as in the top README

## Configure (LAMMPS CMake, C++20)
NVIDIA:  `cmake ../cmake -DPKG_KOKKOS=yes -DPKG_USER-NEP=on -DKokkos_ENABLE_CUDA=yes -DKokkos_ARCH_AMPERE80=yes`
         (use `-DKokkos_ARCH_HOPPER90=yes`, `ADA89`, ... per GPU; compiler is set to `nvcc_wrapper` by LAMMPS)
AMD:     `cmake ../cmake -DPKG_KOKKOS=yes -DPKG_USER-NEP=on -DKokkos_ENABLE_HIP=yes -DKokkos_ARCH_AMD_GFX90A=yes -DGPU_TARGETS=gfx90a -DAMDGPU_TARGETS=gfx90a -DCMAKE_CXX_COMPILER=hipcc`
         (set `GPU_TARGETS`/`AMDGPU_TARGETS` too, otherwise hip's detected `gfx90a:sramecc+:xnack-` conflicts with Kokkos' `gfx90a`;
          add `-DCMAKE_PREFIX_PATH=/opt/rocm-X` if `hip` is not found)
         (GFX942 for MI300, GFX1100 for RDNA3, ...)
Host check: `-DBUILD_OMP=on -DKokkos_ENABLE_OPENMP=yes` (this is how it was validated here).

## Run
    lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lammps      # GPU
    lmp -k on t 8 -sf kk -pk kokkos newton on neigh half -in in.lammps      # OpenMP

## Validate (compares nep vs nep/kk: energy, per-atom energy, forces, pressure tensor)
    python3 interface/lammps/KOKKOS/test_compare.py --lmp /path/to/lmp --gpu
    python3 interface/lammps/KOKKOS/test_edge.py --lmp /path/to/lmp --gpu [--ref-lmp <analytic CPU build>]

`test_compare.py`: 40 cases (ordinary, typewise, fixed/typewise/flexible ZBL, L_max 2-8 with all 4/5-body flags, and
one model per compiled angular variant; orthogonal and triclinic). `test_edge.py`: 15 cases with pair_coeff element
order different from the model, 3 LAMMPS types for 2 model types, vacuum slab + isolated atom, `chunk`/`sort` options,
re-issued `pair_coeff` (smaller and larger model), re-issued `pair_style` (table -> analytic), 200-step NVE runs with
neighbor-list reuse, and per-atom virial (`centroid/stress/atom`, all 9 components, against CPU `nep`).
Both pass (forces/energies ~1e-12, centroid per-atom stress ~1e-13 relative) on host OpenMP, MPI+OpenMP (4 x 4),
AMD MI210 and NVIDIA A100; `--table` passes on both GPUs against a CPU build with `USE_TABLE_FOR_RADIAL_FUNCTIONS`.
When the `--lmp` binary was built with that flag, pass an analytic build as `--ref-lmp` for the analytic tests.

## Known limits
- Descriptor/ANN bounds from `nep_utilities.h` (dim<=103, neurons<=120, L_max<=8); checked in `coeff`.
- Per-atom virial follows the CPU `nep` (GPUMD convention): each pair term `-r12 (x) f12` goes to the neighbor j.
  `centroid/stress/atom` gets all 9 components (identical to CPU `nep`); `stress/atom` gets the first 6 of the same
  numbers (CPU `nep` leaves `stress/atom` at zero, so only the centroid version is comparable).
- NULL types in `pair_coeff` are rejected (as by CPU `nep`: "All pair coeffs are not set").
- As in CPU `nep`, the neighbor cutoff is the NEP radial cutoff; a ZBL outer cutoff larger than it is not supported
  (pairs beyond the neighbor list are missed).
- `nep_kokkos_utilities.h` is generated: edit `src/nep_utilities.h` then run `gen_utilities.py`.

## Options and changes (summary)
`pair_style nep/kk [analytic|table] [sort] [chunk N]` (all optional; defaults: `analytic`, no sort, `chunk 32768`).
- **Block-size cap (the AMD fault):** the two heavy kernels use `Kokkos::LaunchBounds<256,1>` (override: `-DNEPKK_LB=n`).
  Without it Kokkos-HIP launched them with 1024-thread blocks and on the MI210 the result was wrong or faulted
  (zero energy reduction, garbage per-atom values, build-dependent). Capping at 64, 128 or 256 fixed it for every
  layout tested; the mechanism (resource limits at 1024 threads) is inferred from that, not proven.
- **Memory:** kernels live in a small trivially-copyable `NEPKernel` functor; per-atom workspaces (`Fp`, angular sums)
  use the execution space's default layout (LayoutLeft on GPUs: coalesced, LayoutRight on CPUs) through a strided
  accessor (`nep_kk::SV`); per-type-pair cutoffs and `(Z+1)^0.23` are precomputed; read-only model views carry the
  RandomAccess hint.
- **`chunk N`:** atoms are processed in chunks, so workspace memory is ~11 KB x N instead of ~11 KB x natoms. It is a
  memory knob only: with one thread per atom a small chunk underfills the GPU (4096: 2.7x slower on A100, 4x on MI210),
  so keep the default unless the workspace does not fit.
- **`sort`:** orders each short-list row by neighbor type (multi-type models, 2-16 types). No effect on the
  single-species benchmark; untested for speed on multi-species models.
- **`table`:** optional and off by default (see above); no table memory is allocated otherwise.
- **Not adopted:** float storage for the angular sums, `LaunchBounds` tuning beyond the cap, half neighbor list
  (tabgap, tersoff and snap all use a full list too; `neigh half` only selects the scatter mode, and NEP's per-atom
  sums would need ghost communication).
- **Requirement:** run on GPU with `-pk kokkos newton on neigh half`.

Results (27,000-atom diamond, 100 NVE steps, one GPU, loop time): MI210 5.5 s -> 3.64 s, A100 1.45 s -> 1.38 s versus the
previous version. All options (default, `chunk 7`, `sort`, `sort chunk 50`, `table`) pass 34/34 on host OpenMP,
MI210 and A100. MPI+OpenMP on the CPU node has not been re-run since these changes.

## CPU vs GPU benchmark

Diamond, 1 species, one NEP model (`~/nepkk/diamond/nep.txt`), 100 NVE steps, neighbor rebuild every 10 steps,
median of 3 runs of the LAMMPS `Loop time`. Same input for every configuration; thermo output at step 100 is
identical to the printed digits across `nep`, `nep/kk` OpenMP and GPU (T = 862.68427 K for 27,000 atoms).
CPU = one 128-core CPU node (128 cores, `-N1 --exclusive`); GPU = one MI210 (AMD node) or one A100 (NVIDIA node), `-pk kokkos newton on neigh half`.

| Configuration | 27,000 atoms (s) | 125,000 atoms (s) |
|---|---|---|
| `nep`, 1 MPI rank | 155.8 | not run |
| `nep/kk` OpenMP, 1 thread | 146.8 | not run |
| `nep`, 128 MPI ranks | 2.00 | 8.94 |
| `nep/kk` OpenMP, 1 rank x 128 threads | 2.35 | 10.7 |
| `nep/kk` OpenMP, 16 ranks x 8 threads | 1.86 | 8.11 |
| `nep/kk` MI210, analytic | 5.43 | 27.7 |
| `nep/kk table` MI210 | 5.23 | 27.6 |
| `nep/kk` A100, analytic | 1.45 | 6.80 |
| `nep/kk table` A100 | 1.87 | 7.22 |

Observations
- Full-node CPU (128 cores) and one A100 are comparable at 27,000 atoms (about 1.9-2.0 s vs 1.45 s); at 125,000 atoms the A100 is about 1.2x faster than the best CPU configuration. Speedup of the A100 over a single CPU core is about 100x.
- (Table above is before the register-pressure fixes.) The MI210 was about 3.7-4x slower than the A100 because its kernels were register-bound; see the next two sections. After the fixes: MI210 1.84 / 1.25 s (analytic / table) at 27k atoms and 7.72 / 5.10 s at 125k; A100 0.56 / 0.45 s and 2.78 / 2.28 s. One A100 is now about 3.5-4x faster than the full 128-core CPU node running `nep` (2.00 / 8.94 s).
- Table vs analytic (before the fixes): no speedup on either GPU. After the fixes the table is about 18-20 % faster on the A100 and 32-34 % on the MI210.
- `nep/kk` on OpenMP matches `nep` within about 20% on the full node and 7% faster with hybrid MPI+OpenMP (16 x 8). Pure threading (1 x 128) is slowest because of the ScatterView duplication across 128 threads.
- MPI+OpenMP correctness was re-run on the refactored code: 34/34 at 1, 2, 4 and 8 ranks.

## MI210 kernel profile (27,000 atoms, analytic, `rocprofv3 --kernel-trace`)

| Kernel | ms/call | share of GPU time | VGPR / AGPR | scratch (B/lane) | waves/SIMD |
|---|---|---|---|---|---|
| Force (`TagPairNEPForce`) | 34.5 | 60 % | 256 / 210-222 | 288 | 1 |
| Descriptor (`TagPairNEPDescriptor`) | 21.1 | 37 % | 191-197 / 0 | 1664 | 2 |
| Short neighbor list | 0.25 | 0.4 % | 62 / 0 | 0 | 8 |

The two NEP kernels are about 97 % of the GPU time. Both are register-bound: the force kernel uses the full 256 VGPRs
plus 210-222 AGPRs (accumulation registers used as spill space) and runs at one wave per SIMD; the descriptor kernel
spills to scratch (1664 B/lane) at two waves per SIMD. Latency is therefore not hidden. Resource numbers come from
`-Rpass-analysis=kernel-resource-usage` on `pair_NEP_kokkos.cpp`.

## Register-pressure fixes (applied)

Each step was validated (40 cases, analytic against an analytic CPU `nep`, table against a tabulated one, on MI210
and A100; 40/40 on host OpenMP) and timed with the benchmark above (median loop time, seconds).

1. **No private arrays in the descriptor.** `q` and the ANN hidden-layer derivative live in per-atom workspace rows
   (`d_q`, `d_ann`); the ANN runs as two passes with scalar accumulators (same summation order as the CPU).
2. **Force kernel split + compile-time angular specialisation.** `TagPairNEPForceRadial` (radial + ZBL) and
   `TagPairNEPForceAngular<EVFLAG, LMAX, MB>`. `gen_utilities.py` emits `accumulate_s`, `find_q` and
   `accumulate_f12` as `template<int LMAX, int MB>` so code for unused angular orders and many-body terms is not
   compiled in. `coeff()` picks the smallest of (4, 0), (4, 1), (8, 2) that covers the model (MB: 0 = no many-body
   terms, 1 = q_222/q_1111/q_112, 2 = all); (8, 2) is the generic fallback.
3. **Angular sums per (atom, n).** `TagPairNEPAngularSums<LMAX, MB>` runs one thread per (atom, n), keeps the sums of
   that n in registers and writes `sum_fxyz` and the angular part of `q`; the descriptor kernel keeps radial q + ANN.

| | before | step 1 | step 2 | step 3 |
|---|---|---|---|---|
| MI210 analytic, 27k atoms | 5.43 | 3.50 | 2.65 | 1.84 |
| MI210 table, 27k | 5.23 | 2.54 | 2.09 | 1.25 |
| MI210 analytic, 125k | 27.7 | 15.7 | 11.4 | 7.72 |
| MI210 table, 125k | 27.6 | 11.3 | 8.89 | 5.10 |
| A100 analytic, 27k | 1.45 | 1.34 | 1.22 | 0.56 |
| A100 table, 27k | 1.87 | 1.24 | 1.12 | 0.45 |
| A100 analytic, 125k | 6.80 | 7.05 | 5.48 | 2.78 |
| A100 table, 125k | 7.22 | 6.37 | 5.06 | 2.28 |

(A100 step-3 numbers are from a fresh build; an earlier incremental build had silently kept the step-2
object because `rsync -a` preserved an older source mtime. The validation scripts now touch the source first.)

MI210 resources after step 3 (variant (4, 1), used by the benchmark model):

| Kernel | VGPR / AGPR | scratch (B/lane) | waves/SIMD |
|---|---|---|---|
| Angular sums | 129 / 0 | 144 | 3 |
| Descriptor (radial q + ANN) | 95-109 / 0 | 144 | 4-5 |
| Force radial + ZBL | 121-130 / 0 | 144 | 3-4 |
| Force angular | 197-205 / 0 | 288 | 2 |

The generic (8, 2) force-angular kernel still uses 256 VGPRs + ~190 AGPRs (1 wave/SIMD); models with L > 4 or
q_123/q_233/q_134 run that variant. With these changes the table path is the fastest on both GPUs.

Host (Kokkos OpenMP) cost of the fixes, one 128-core CPU node: `nep/kk` analytic 16 ranks x 8 threads went from 1.86 to
2.14 s (27k atoms) and 8.11 to 9.80 s (125k); 1 x 128 threads from 2.35 to 2.83 s and 10.7 to 11.6 s. Most likely
cause: step 3 recomputes the angular Chebyshev basis once per n (not profiled). `nep/kk table` on the same 16 x 8
layout takes 1.59 / 7.35 s, faster than the old analytic numbers and than CPU `nep` with 128 MPI ranks (2.00 / 8.94 s).
MPI+OpenMP correctness after the fixes: 40/40 at 4 ranks x 4 threads.

## CPU vs GPU vs GPUMD benchmark and report
Full matrix (8k-216k atoms; LAMMPS `nep` 128 MPI, `nep/kk` CPU/MI210/A100 analytic and table, GPUMD a1b80c78) in
`benchmarks/kokkos_gpu/results.csv` (raw logs in `raw/`, figures via `make_figs.py`); write-up in `report/nep_kk_report.tex` (+ PDF).
At 125k atoms, loop time for 100 steps: CPU `nep` 8.98 s; `nep/kk` table 2.27 s (A100) / 5.13 s (MI210); GPUMD 1.37 s (A100) / 8.64 s (MI210).
GPUMD step-0 energy/forces agree with `nep`/`nep/kk` (dE 1e-7 relative, dF 1.3e-4 eV/A); the January-2026 GPUMD build (v4.7, `nep3`/`nep4` converted header) gives -24092.677 eV too (a first apparent -24168.5 eV was a stale row: old GPUMD appends to thermo.out/force.out, so `head -1` read an earlier 1 fs-step run). Old GPUMD segfaults with a `nep5` header; current GPUMD rejects `nep3` headers and old-format files lacking NEP4 type.
