/* ----------------------------------------------------------------------
   Portable Kokkos version of the NEP pair style (NEP_CPU).  See pair_NEP_kokkos.h.
   Part of NEP_CPU, licensed like the rest of the LAMMPS interface (GNU General Public
   License). No separate copyright is claimed for this file; it is derived from NEP_CPU/GPUMD
   and LAMMPS code and carries the same license.
   Algorithm mirrors NEP::compute_for_lammps (src/nep.cpp):
     1. short neighbor list (pairs within the largest cutoff)
     2. per-atom descriptor + ANN  -> Fp (dE/dq), sum_fxyz, energy
     3. per-pair forces: radial + angular + ZBL fused, scattered to i and j
------------------------------------------------------------------------- */

#include "pair_NEP_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair_kokkos.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

// host copies of the constant tables (single source of truth: src/nep_utilities.h)
namespace nep_host_tables {
#include "nep_utilities.h"
}

using namespace LAMMPS_NS;

namespace {
constexpr int SORT_MAX_TYPES = 16;
#define SORT_MAX_TYPES_K 16
// Block-size cap for the two heavy kernels. Without it Kokkos-HIP picks 1024-thread blocks for
// these register/scratch-hungry kernels, and on the MI210 the launch then returned wrong data
// (zero reduction, garbage per-atom values); 256 is safe and portable (ignored by host backends).
#ifndef NEPKK_LB
#define NEPKK_LB 256
#endif
#define NEPKK_LB_ARG Kokkos::LaunchBounds<NEPKK_LB, 1>,
#define PAIR_RC_RAD(a, b) d_pairs(4 * ((a) * nt + (b)) + 0)
#define PAIR_RCINV_RAD(a, b) d_pairs(4 * ((a) * nt + (b)) + 1)
#define PAIR_RC_ANG(a, b) d_pairs(4 * ((a) * nt + (b)) + 2)
#define PAIR_RCINV_ANG(a, b) d_pairs(4 * ((a) * nt + (b)) + 3)
template<class V, class T>
void upload(V &dview, const T *src, size_t n, const char *name)
{
  using Plain = Kokkos::View<typename V::non_const_value_type *, typename V::device_type>;
  Plain tmp(std::string(name), n);
  auto h = Kokkos::create_mirror_view(tmp);
  for (size_t i = 0; i < n; ++i) h(i) = src[i];
  Kokkos::deep_copy(tmp, h);
  dview = tmp;
}
}    // namespace

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairNEPKokkos<DeviceType>::PairNEPKokkos(LAMMPS *lmp) : PairNEP(lmp)
{
  respa_enable = 0;
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | TYPE_MASK | ENERGY_MASK | VIRIAL_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  // per-atom virial as in the CPU nep (GPUMD convention): each pair term r12 (x) f12 goes to the
  // neighbor j; the full 9-component (centroid) version and its first 6 components (vatom)
  centroidstressflag = CENTROID_AVAIL;
  nmax_atoms = 0;
  use_table_opt = 0;
  chunk_size = 32768;
  sort_opt = 0;
  need_dup = 0;
  variant = 2;
  model_loaded = 0;
}

template<class DeviceType>
PairNEPKokkos<DeviceType>::~PairNEPKokkos()
{
  if (!copymode) {
    memoryKK->destroy_kokkos(k_eatom, eatom);
    memoryKK->destroy_kokkos(k_vatom, vatom);
    memoryKK->destroy_kokkos(k_cvatom, cvatom);
    eatom = nullptr;
    vatom = nullptr;
    cvatom = nullptr;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairNEPKokkos<DeviceType>::settings(int narg, char **arg)
{
  use_table_opt = 0;
  chunk_size = 32768;
  sort_opt = 0;
  const char *usage = "Illegal pair_style command: nep/kk [analytic|table] [sort] [chunk N]";
  for (int iarg = 0; iarg < narg; ++iarg) {
    const std::string a(arg[iarg]);
    if (a == "table") use_table_opt = 1;
    else if (a == "analytic") use_table_opt = 0;
    else if (a == "sort") sort_opt = 1;
    else if (a == "chunk") {
      if (iarg + 1 >= narg) error->all(FLERR, usage);
      chunk_size = std::atoi(arg[++iarg]);
      if (chunk_size < 1) error->all(FLERR, "pair_style nep/kk: chunk must be >= 1");
    } else error->all(FLERR, usage);
  }
  // a re-issued pair_style keeps the model (no new pair_coeff): apply the new options to it
  if (model_loaded) apply_options();
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairNEPKokkos<DeviceType>::init_style()
{
  PairNEP::init_style();    // requests a full neighbor list

  if (force->newton_pair == 0)
    error->all(FLERR, "Pair style nep/kk requires newton pair on");

  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType, LMPHostType> &&
                           !std::is_same_v<DeviceType, LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
}

/* ----------------------------------------------------------------------
   read the model on the host (base class) and mirror it to the device
------------------------------------------------------------------------- */

template<class DeviceType>
void PairNEPKokkos<DeviceType>::coeff(int narg, char **arg)
{
  PairNEP::coeff(narg, arg);

  const auto &pm = nep_model.paramb;
  const auto &an = nep_model.annmb;
  const double *p0 = nep_model.parameters.data();

  k.num_types = static_cast<int>(pm.num_types);
  k.dim = an.dim;
  k.num_neurons1 = an.num_neurons1;
  k.n_max_radial = pm.n_max_radial;
  k.n_max_angular = pm.n_max_angular;
  k.L_max = pm.L_max;
  k.num_L = pm.num_L;
  k.num_abc = (k.L_max + 1) * (k.L_max + 1) - 1;
  k.basis_size_radial = pm.basis_size_radial;
  k.basis_size_angular = pm.basis_size_angular;
  k.has_q_222 = pm.has_q_222;
  k.has_q_1111 = pm.has_q_1111;
  k.has_q_112 = pm.has_q_112;
  k.has_q_123 = pm.has_q_123;
  k.has_q_233 = pm.has_q_233;
  k.has_q_134 = pm.has_q_134;
  k.num_c_radial = static_cast<int>(pm.num_c_radial);
  k.stride_sum = (k.n_max_angular + 1) * nep_kk::NUM_OF_ABC;
  k.b1off = static_cast<int>(an.b1 - p0);
  k.coff = static_cast<int>(an.c - p0);

  if (k.dim > nep_kk::MAX_DIM || k.num_neurons1 > nep_kk::MAX_NEURON ||
      k.n_max_angular + 1 > nep_kk::MAX_NUM_N || k.basis_size_radial + 1 > nep_kk::MAX_NUM_N ||
      k.basis_size_angular + 1 > nep_kk::MAX_NUM_N || k.L_max > 8)
    error->all(FLERR, "NEP model exceeds the compile-time limits of pair style nep/kk");

  // flat parameter vector and per-type offsets
  upload(k.d_params, p0, nep_model.parameters.size(), "nep:params");
  std::vector<int> w0off(k.num_types), b0off(k.num_types), w1off(k.num_types);
  for (int t = 0; t < k.num_types; ++t) {
    w0off[t] = static_cast<int>(an.w0[t] - p0);
    b0off[t] = static_cast<int>(an.b0[t] - p0);
    w1off[t] = static_cast<int>(an.w1[t] - p0);
  }
  upload(k.d_w0off, w0off.data(), k.num_types, "nep:w0off");
  upload(k.d_b0off, b0off.data(), k.num_types, "nep:b0off");
  upload(k.d_w1off, w1off.data(), k.num_types, "nep:w1off");

  upload(k.d_q_scaler, pm.q_scaler, 140, "nep:q_scaler");
  upload(k.d_rc_radial, pm.rc_radial, 94, "nep:rc_radial");
  upload(k.d_rc_angular, pm.rc_angular, 94, "nep:rc_angular");
  upload(k.d_energy_ref, pm.energy_reference, 94, "nep:energy_reference");
  upload(k.d_atomic_numbers, pm.atomic_numbers, 94, "nep:atomic_numbers");

  // per type-pair cutoffs and their inverses (same expressions as the CPU code: bit-identical)
  {
    const int nt = k.num_types;
    std::vector<double> pr(4 * nt * nt), pz(nt);
    for (int t1 = 0; t1 < nt; ++t1) {
      for (int t2 = 0; t2 < nt; ++t2) {
        const double rr = (pm.rc_radial[t1] + pm.rc_radial[t2]) * 0.5;
        const double ra = (pm.rc_angular[t1] + pm.rc_angular[t2]) * 0.5;
        double *q = &pr[4 * (t1 * nt + t2)];
        q[0] = rr; q[1] = 1.0 / rr; q[2] = ra; q[3] = 1.0 / ra;
      }
      pz[t1] = std::pow(static_cast<double>(pm.atomic_numbers[t1] + 1), 0.23);
    }
    upload(k.d_pairs, pr.data(), pr.size(), "nep:pairs");
    upload(k.d_pow_z, pz.data(), pz.size(), "nep:pow_z");
  }
  // smallest compiled angular specialisation that covers the model
  {
    const bool mb2 = k.has_q_123 || k.has_q_233 || k.has_q_134;
    const bool mb1 = k.has_q_222 || k.has_q_1111 || k.has_q_112;
    if (k.L_max <= 4 && !mb2) variant = mb1 ? 1 : 0;
    else variant = 2;
  }

  // LAMMPS type -> NEP type (base class has already updated type_map)
  upload(k.d_type_map, type_map, atom->ntypes + 1, "nep:type_map");

  // ZBL
  const auto &zbl = nep_model.zbl;
  k.zbl_enabled = zbl.enabled ? 1 : 0;
  k.zbl_flexible = zbl.flexibled ? 1 : 0;
  k.zbl_num_types = zbl.num_types;
  k.zbl_rc_inner = zbl.rc_inner;
  k.zbl_rc_outer = zbl.rc_outer;
  k.zbl_typewise = pm.use_typewise_cutoff_zbl ? 1 : 0;
  k.zbl_typewise_factor = pm.typewise_cutoff_zbl_factor;
  k.zbl_max_rc_outer = zbl.rc_outer;
  if (zbl.enabled && zbl.flexibled) {
    const int ntz = zbl.num_types * (zbl.num_types + 1) / 2;
    for (int n = 0; n < ntz; ++n) k.zbl_max_rc_outer = std::max(k.zbl_max_rc_outer, zbl.para[10 * n + 1]);
  }
  upload(k.d_zbl_para, zbl.para, 550, "nep:zbl_para");

  // constant tables
  namespace H = nep_host_tables;
  std::vector<double> c;
  auto add = [&c](const double *a, int n) {
    int off = static_cast<int>(c.size());
    for (int i = 0; i < n; ++i) c.push_back(a[i]);
    return off;
  };
  const int o_c3b = add(H::C3B, 80), o_c4b = add(H::C4B, 5), o_c5b = add(H::C5B, 3);
  const int o_c4b2 = add(H::C4B2, 5), o_123 = add(H::C4B_123, 7), o_233 = add(H::C4B_233, 10);
  const int o_134 = add(H::C4B_134, 10);
  const int o_z = static_cast<int>(c.size());
  for (int L = 1; L <= 8; ++L) {
    const double *z = nullptr;
    switch (L) {
      case 1: z = &H::Z_COEFFICIENT_1[0][0]; break;
      case 2: z = &H::Z_COEFFICIENT_2[0][0]; break;
      case 3: z = &H::Z_COEFFICIENT_3[0][0]; break;
      case 4: z = &H::Z_COEFFICIENT_4[0][0]; break;
      case 5: z = &H::Z_COEFFICIENT_5[0][0]; break;
      case 6: z = &H::Z_COEFFICIENT_6[0][0]; break;
      case 7: z = &H::Z_COEFFICIENT_7[0][0]; break;
      default: z = &H::Z_COEFFICIENT_8[0][0]; break;
    }
    add(z, (L + 1) * (L + 1));
  }
  const int o_cov = add(H::COVALENT_RADIUS, 94);
  upload(d_consts, c.data(), c.size(), "nep:consts");
  const double *base = d_consts.data();
  k.tab.C3B = base + o_c3b;
  k.tab.C4B = base + o_c4b;
  k.tab.C5B = base + o_c5b;
  k.tab.C4B2 = base + o_c4b2;
  k.tab.C4B_123 = base + o_123;
  k.tab.C4B_233 = base + o_233;
  k.tab.C4B_134 = base + o_134;
  k.tab.Z = base + o_z;
  k.tab.COV = base + o_cov;

  double cutmax = std::max(pm.rc_radial_max, pm.rc_angular_max);
  if (k.zbl_enabled) cutmax = std::max(cutmax, k.zbl_max_rc_outer);
  k.cutmax_sq = cutmax * cutmax;

  // the model sizes may have changed: reallocate the per-chunk workspace on the next compute()
  nmax_atoms = 0;
  model_loaded = 1;
  apply_options();
}

/* ----------------------------------------------------------------------
   options that depend on the loaded model; called by coeff() and by settings()
------------------------------------------------------------------------- */

template<class DeviceType>
void PairNEPKokkos<DeviceType>::apply_options()
{
  k.sort_types = (sort_opt && k.num_types > 1 && k.num_types <= SORT_MAX_TYPES) ? 1 : 0;

  // optional tabulated radial functions (built on the device, same grid/formulas as the CPU build)
  k.use_table = use_table_opt;
  const size_t nrad = (size_t) nep_kk::TABLE_LENGTH * k.num_types * k.num_types * (k.n_max_radial + 1);
  const size_t nang = (size_t) nep_kk::TABLE_LENGTH * k.num_types * k.num_types * (k.n_max_angular + 1);
  if (k.use_table) {
    k.d_gn_rad = Kokkos::View<double*, DeviceType>("nep:gn_rad", nrad);
    k.d_gnp_rad = Kokkos::View<double*, DeviceType>("nep:gnp_rad", nrad);
    k.d_gn_ang = Kokkos::View<double*, DeviceType>("nep:gn_ang", nang);
    k.d_gnp_ang = Kokkos::View<double*, DeviceType>("nep:gnp_ang", nang);
    const int ntt = nep_kk::TABLE_LENGTH * k.num_types * k.num_types;
    NEPTableBuild<DeviceType> br{k.d_params.data() + k.coff, k.d_rc_radial, k.d_gn_rad, k.d_gnp_rad,
                                 k.num_types, k.n_max_radial, k.basis_size_radial, 0};
    Kokkos::parallel_for("nep:table_radial", Kokkos::RangePolicy<DeviceType>(0, ntt), br);
    NEPTableBuild<DeviceType> ba{k.d_params.data() + k.coff, k.d_rc_angular, k.d_gn_ang, k.d_gnp_ang,
                                 k.num_types, k.n_max_angular, k.basis_size_angular, k.num_c_radial};
    Kokkos::parallel_for("nep:table_angular", Kokkos::RangePolicy<DeviceType>(0, ntt), ba);
    Kokkos::fence();
  } else {
    k.d_gn_rad = k.d_gnp_rad = k.d_gn_ang = k.d_gnp_ang = Kokkos::View<double*, DeviceType>();
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairNEPKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  eflag = eflag_in;
  vflag = vflag_in;

  ev_init(eflag, vflag, 0);

  if (eflag_atom) {
    memoryKK->destroy_kokkos(k_eatom, eatom);
    memoryKK->create_kokkos(k_eatom, eatom, maxeatom, "pair:eatom");
    k.d_eatom = k_eatom.view<DeviceType>();
  }
  if (vflag_atom) {
    memoryKK->destroy_kokkos(k_vatom, vatom);
    memoryKK->create_kokkos(k_vatom, vatom, maxvatom, "pair:vatom");
    k.d_vatom = k_vatom.view<DeviceType>();
  }
  if (cvflag_atom) {
    memoryKK->destroy_kokkos(k_cvatom, cvatom);
    memoryKK->create_kokkos(k_cvatom, cvatom, maxcvatom, "pair:cvatom");
    k.d_cvatom = k_cvatom.view<DeviceType>();
  }

  atomKK->sync(execution_space, datamask_read);
  if (eflag || vflag) atomKK->modified(execution_space, datamask_modify);
  else atomKK->modified(execution_space, F_MASK);

  x = atomKK->k_x.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  k.x = x;
  k.f = f;
  k.type = atomKK->k_type.view<DeviceType>();

  const int inum = list->inum;
  NeighListKokkos<DeviceType> *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  k.d_ilist = k_list->d_ilist;
  k.d_numneigh = k_list->d_numneigh;
  k.d_neighbors = k_list->d_neighbors;

  // full list, every pair visited from both ends; forces on j are scattered
  need_dup = std::is_same_v<NeedDup_v<NEPKernel<DeviceType>::NEIGHFLAG_USED, DeviceType>, Kokkos::Experimental::ScatterDuplicated>;
  using Kokkos::Experimental::create_scatter_view;
  using Kokkos::Experimental::ScatterDuplicated;
  using Kokkos::Experimental::ScatterNonDuplicated;
  using Kokkos::Experimental::ScatterSum;
  if (need_dup) {
    k.dup_f = create_scatter_view<ScatterSum, ScatterDuplicated>(k.f);
    k.dup_eatom = create_scatter_view<ScatterSum, ScatterDuplicated>(k.d_eatom);
    k.dup_vatom = create_scatter_view<ScatterSum, ScatterDuplicated>(k.d_vatom);
    k.dup_cvatom = create_scatter_view<ScatterSum, ScatterDuplicated>(k.d_cvatom);
  } else {
    k.ndup_f = create_scatter_view<ScatterSum, ScatterNonDuplicated>(k.f);
    k.ndup_eatom = create_scatter_view<ScatterSum, ScatterNonDuplicated>(k.d_eatom);
    k.ndup_vatom = create_scatter_view<ScatterSum, ScatterNonDuplicated>(k.d_vatom);
    k.ndup_cvatom = create_scatter_view<ScatterSum, ScatterNonDuplicated>(k.d_cvatom);
  }

  if (std::getenv("NEPKK_VERBOSE") && comm->me == 0) {
    static bool printed = false;
    if (!printed) {
      fprintf(stderr, "nep/kk: sizeof(NEPKernel)=%zu sizeof(PairNEPKokkos)=%zu\n", sizeof(k), sizeof(*this));
      printed = true;
    }
  }

  copymode = 1;

  k.eflag_global = eflag_global; k.eflag_atom = eflag_atom;
  k.vflag_global = vflag_global; k.vflag_atom = vflag_atom; k.cvflag_atom = cvflag_atom;
  k.vflag_either = vflag_either;

  // per-chunk workspace: rows = atoms of one chunk, independent of the system size
  const int clen = std::max(1, std::min(chunk_size, inum));
  if (nmax_atoms < clen) {
    nmax_atoms = std::min(chunk_size, static_cast<int>(clen * 1.2) + 16);
    k.d_Fp = decltype(k.d_Fp)("nep:Fp", nmax_atoms, k.dim);
    k.d_sum_fxyz = decltype(k.d_sum_fxyz)("nep:sum_fxyz", nmax_atoms, k.stride_sum);
    k.d_q = decltype(k.d_q)("nep:q", nmax_atoms, k.dim);
    k.d_ann = decltype(k.d_ann)("nep:ann", nmax_atoms, k.num_neurons1);
  }

  // short neighbor list (rows = atoms of the chunk)
  const int max_neighs = k.d_neighbors.extent(1);
  if (((int) k.d_neighbors_short.extent(1) < max_neighs) || ((int) k.d_neighbors_short.extent(0) < clen))
    k.d_neighbors_short = typename AT::t_int_2d_dl("nep:neighbors_short", clen, max_neighs);
  if ((int) k.d_numneigh_short.extent(0) < clen)
    k.d_numneigh_short = typename AT::t_int_1d("nep:numneigh_short", clen);

  EV_FLOAT ev_desc;
  for (int start = 0; start < inum; start += clen) {
    const int n = std::min(clen, inum - start);
    k.chunk_start = start;
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagPairNEPShortNeigh>(0, n), k);

    if (variant == 0) launch_chunk<4, 0>(n, ev_desc);
    else if (variant == 1) launch_chunk<4, 1>(n, ev_desc);
    else launch_chunk<8, 2>(n, ev_desc);
  }

  if (need_dup) Kokkos::Experimental::contribute(k.f, k.dup_f);

  if (eflag_global) eng_vdwl += static_cast<double>(ev_desc.evdwl);
  if (vflag_global) {
    for (int m = 0; m < 6; ++m) virial[m] += static_cast<double>(ev_desc.v[m]);
  }

  if (eflag_atom) {
    if (need_dup) Kokkos::Experimental::contribute(k.d_eatom, k.dup_eatom);
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }
  if (vflag_atom) {
    if (need_dup) Kokkos::Experimental::contribute(k.d_vatom, k.dup_vatom);
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }
  if (cvflag_atom) {
    if (need_dup) Kokkos::Experimental::contribute(k.d_cvatom, k.dup_cvatom);
    k_cvatom.template modify<DeviceType>();
    k_cvatom.sync_host();
  }

  if (vflag_fdotr) pair_virial_fdotr_compute(this);

  copymode = 0;

  if (need_dup) {
    k.dup_f = {};
    k.dup_eatom = {};
    k.dup_vatom = {};
    k.dup_cvatom = {};
  }
}

/* ----------------------------------------------------------------------
   descriptor, radial+ZBL forces and angular forces of one chunk
------------------------------------------------------------------------- */

template<class DeviceType>
template<int LMAX, int MB>
void PairNEPKokkos<DeviceType>::launch_chunk(int n, EV_FLOAT &ev)
{
  k.chunk_n = n;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPAngularSums<LMAX, MB>>(0, n * (k.n_max_angular + 1)), k);
  if (evflag) {
    EV_FLOAT ev_a, ev_b, ev_c;
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPDescriptor<1, LMAX, MB>>(0, n), k, ev_a);
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPForceRadial<1>>(0, n), k, ev_b);
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPForceAngular<1, LMAX, MB>>(0, n), k, ev_c);
    ev += ev_a;
    ev += ev_b;
    ev += ev_c;
  } else {
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPDescriptor<0, LMAX, MB>>(0, n), k);
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPForceRadial<0>>(0, n), k);
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, NEPKK_LB_ARG TagPairNEPForceAngular<0, LMAX, MB>>(0, n), k);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPShortNeigh, const int &r) const
{
  const int i = d_ilist(r + chunk_start);
  int count = 0;
  if (d_type_map(type(i)) >= 0) {
    const int jnum = d_numneigh(i);
    const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
    if (!sort_types) {
      for (int jj = 0; jj < jnum; ++jj) {
        const int j = d_neighbors(i, jj) & NEIGHMASK;
        if (d_type_map(type(j)) < 0) continue;
        const double dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
        if (dx * dx + dy * dy + dz * dz < cutmax_sq) d_neighbors_short(r, count++) = j;
      }
    } else {
      // counting sort by neighbor NEP type: neighboring lanes then share type-dependent
      // branches/table rows (multi-type models). Two passes over the full list.
      int off[SORT_MAX_TYPES_K];
      for (int t = 0; t < num_types; ++t) off[t] = 0;
      for (int jj = 0; jj < jnum; ++jj) {
        const int j = d_neighbors(i, jj) & NEIGHMASK;
        const int tj = d_type_map(type(j));
        if (tj < 0) continue;
        const double dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
        if (dx * dx + dy * dy + dz * dz < cutmax_sq) ++off[tj];
      }
      for (int t = 0, acc = 0; t < num_types; ++t) { const int c = off[t]; off[t] = acc; acc += c; count = acc; }
      for (int jj = 0; jj < jnum; ++jj) {
        const int j = d_neighbors(i, jj) & NEIGHMASK;
        const int tj = d_type_map(type(j));
        if (tj < 0) continue;
        const double dx = x(j, 0) - xi, dy = x(j, 1) - yi, dz = x(j, 2) - zi;
        if (dx * dx + dy * dy + dz * dz < cutmax_sq) d_neighbors_short(r, off[tj]++) = j;
      }
    }
  }
  d_numneigh_short(r) = count;
}

/* ----------------------------------------------------------------------
   angular sums of one (atom, n): the NUM_OF_ABC sums of this n stay in registers;
   writes them to the sum_fxyz row (used by the angular force kernel) and the
   angular descriptor entries of this n to the q row. Consecutive threads take
   consecutive atoms (coalesced row writes).
------------------------------------------------------------------------- */

template<class DeviceType>
template<int LMAX, int MB>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPAngularSums<LMAX, MB>, const int &idx) const
{
  const int r = idx % chunk_n;
  const int n = idx / chunk_n;
  const int i = d_ilist(r + chunk_start);
  const int t1 = d_type_map(type(i));
  if (t1 < 0) return;

  constexpr int NS = (LMAX + 1) * (LMAX + 1) - 1;   // sums touched by the compiled orders
  double s_loc[NS];
  for (int k = 0; k < NS; ++k) s_loc[k] = 0.0;
  const nep_kk::SV s = nep_kk::make_sv(s_loc, 1);

  const int jnum = d_numneigh_short(r);
  const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const double *c = d_params.data() + coff;
  const int nt = num_types;

  for (int jj = 0; jj < jnum; ++jj) {
    const int j = d_neighbors_short(r, jj);
    const int t2 = d_type_map(type(j));
    const double rc = PAIR_RC_ANG(t1, t2);
    const double rcinv = PAIR_RCINV_ANG(t1, t2);
    const double r12[3] = {x(j, 0) - xi, x(j, 1) - yi, x(j, 2) - zi};
    const double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
    if (d12sq >= rc * rc) continue;
    const double d12 = Kokkos::sqrt(d12sq);
    double gn12;
    if (use_table) {
      int il; double wr;
      table_index(d12 * rcinv, il, wr);
      const double *g = d_gn_ang.data() + ((size_t) (t1 * nt + t2) * nep_kk::TABLE_LENGTH + il) * (n_max_angular + 1);
      gn12 = g[n] * (1.0 - wr) + g[n + n_max_angular + 1] * wr;
    } else {
      double fc12;
      nep_kk::find_fc(rc, rcinv, d12, fc12);
      double fn12[nep_kk::MAX_NUM_N];
      nep_kk::find_fn(basis_size_angular, rcinv, d12, fc12, fn12);
      gn12 = 0.0;
      for (int k = 0; k <= basis_size_angular; ++k) {
        const int c_index = nep_kk::get_c_index(t1 * nt + t2, n, k, n_max_angular, basis_size_angular, num_c_radial);
        gn12 += fn12[k] * c[c_index];
      }
    }
    nep_kk::accumulate_s<LMAX, MB>(tab, L_max, d12, r12[0], r12[1], r12[2], gn12, s);
  }

  const int sst = static_cast<int>(d_sum_fxyz.stride(1));
  const nep_kk::SV s_row = nep_kk::make_sv(&d_sum_fxyz(r, n * nep_kk::NUM_OF_ABC), sst);
  for (int k = 0; k < NS; ++k) s_row[k] = s_loc[k];

  const nep_kk::SV q = nep_kk::make_sv(&d_q(r, n_max_radial + 1), static_cast<int>(d_q.stride(1)));
  nep_kk::find_q<LMAX, MB>(tab, L_max, has_q_222, has_q_1111, has_q_112, has_q_123, has_q_233, has_q_134,
                           n_max_angular + 1, n, s, q);
}

/* ----------------------------------------------------------------------
   descriptor + ANN for atom i
------------------------------------------------------------------------- */

template<class DeviceType>
template<int EVFLAG, int LMAX, int MB>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPDescriptor<EVFLAG, LMAX, MB>, const int &r, EV_FLOAT &ev) const
{
  const int i = d_ilist(r + chunk_start);
  const int t1 = d_type_map(type(i));
  if (t1 < 0) return;

  const int jnum = d_numneigh_short(r);
  const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const double *c = d_params.data() + coff;
  const int nt = num_types;

  // q[0..n_max_radial] is built here; the angular entries were written by TagPairNEPAngularSums
  const nep_kk::SV q = nep_kk::make_sv(&d_q(r, 0), static_cast<int>(d_q.stride(1)));
  for (int n = 0; n <= n_max_radial; ++n) q[n] = 0.0;

  // radial part
  for (int jj = 0; jj < jnum; ++jj) {
    const int j = d_neighbors_short(r, jj);
    const int t2 = d_type_map(type(j));
    const double rc = PAIR_RC_RAD(t1, t2);
    const double rcinv = PAIR_RCINV_RAD(t1, t2);
    const double r12[3] = {x(j, 0) - xi, x(j, 1) - yi, x(j, 2) - zi};
    const double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
    if (d12sq >= rc * rc) continue;
    const double d12 = Kokkos::sqrt(d12sq);
    if (use_table) {
      int il; double wr;
      table_index(d12 * rcinv, il, wr);
      const double wl = 1.0 - wr;
      const double *g = d_gn_rad.data() + ((size_t) (t1 * nt + t2) * nep_kk::TABLE_LENGTH + il) * (n_max_radial + 1);
      for (int n = 0; n <= n_max_radial; ++n) q[n] += g[n] * wl + g[n + n_max_radial + 1] * wr;
      continue;
    }
    double fc12;
    nep_kk::find_fc(rc, rcinv, d12, fc12);
    double fn12[nep_kk::MAX_NUM_N];
    nep_kk::find_fn(basis_size_radial, rcinv, d12, fc12, fn12);
    for (int n = 0; n <= n_max_radial; ++n) {
      double gn12 = 0.0;
      for (int k = 0; k <= basis_size_radial; ++k) {
        const int c_index = nep_kk::get_c_index(t1 * nt + t2, n, k, n_max_radial, basis_size_radial);
        gn12 += fn12[k] * c[c_index];
      }
      q[n] += gn12;
    }
  }

  for (int d = 0; d < dim; ++d) q[d] *= d_q_scaler(d);

  // ANN with one hidden layer, two passes with scalar accumulators only (no private arrays):
  // 1) hidden layer, store tanh' per neuron; 2) Fp[d] = sum_n w1[n] tanh'[n] w0[n][d]
  // (same operations and summation order per output as the CPU apply_ann_one_layer)
  const double *w0 = d_params.data() + d_w0off(t1);
  const double *b0 = d_params.data() + d_b0off(t1);
  const double *w1 = d_params.data() + d_w1off(t1);
  const nep_kk::SV tder = nep_kk::make_sv(&d_ann(r, 0), static_cast<int>(d_ann.stride(1)));
  double F = 0.0;
  for (int n = 0; n < num_neurons1; ++n) {
    double w0_times_q = 0.0;
    for (int d = 0; d < dim; ++d) w0_times_q += w0[n * dim + d] * q[d];
    const double x1 = Kokkos::tanh(w0_times_q - b0[n]);
    tder[n] = 1.0 - x1 * x1;
    F += w1[n] * x1;
  }
  F -= d_params(b1off);
  F += d_energy_ref(t1);

  for (int d = 0; d < dim; ++d) {
    double Fp = 0.0;
    for (int n = 0; n < num_neurons1; ++n) Fp += w1[n] * (tder[n] * w0[n * dim + d]);
    d_Fp(r, d) = Fp * d_q_scaler(d);
  }

  if (EVFLAG) {
    if (eflag_global) ev.evdwl += static_cast<KK_ACC_FLOAT>(F);
    if (eflag_atom) {
      auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG_USED, DeviceType>, decltype(dup_eatom), decltype(ndup_eatom)>::get(dup_eatom, ndup_eatom);
      auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG_USED, DeviceType>>();
      a_eatom(i) += static_cast<KK_ACC_FLOAT>(F);
    }
  }
}

template<class DeviceType>
template<int EVFLAG, int LMAX, int MB>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPDescriptor<EVFLAG, LMAX, MB>, const int &ii) const
{
  EV_FLOAT ev;
  this->template operator()<EVFLAG, LMAX, MB>(TagPairNEPDescriptor<EVFLAG, LMAX, MB>(), ii, ev);
}

/* ----------------------------------------------------------------------
   energy-virial bookkeeping for one ordered pair (i,j): force +f12 on i, -f12 on j
------------------------------------------------------------------------- */

template<class DeviceType>
template<int EVFLAG>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::tally_pair(EV_FLOAT &ev, const int &i, const int &j, const double *r12, const double *f12) const
{
  if (!EVFLAG) return;
  if (!vflag_either) return;
  const double v[6] = {-r12[0] * f12[0], -r12[1] * f12[1], -r12[2] * f12[2],
                       -r12[0] * f12[1], -r12[0] * f12[2], -r12[1] * f12[2]};
  if (vflag_global) {
    for (int k = 0; k < 6; ++k) ev.v[k] += static_cast<KK_ACC_FLOAT>(v[k]);
  }
  // per-atom virial: the whole pair term goes to the neighbor j, as in the CPU nep
  // (find_force_*_for_lammps in src/nep.cpp)
  if (vflag_atom) {
    auto v_vatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG_USED, DeviceType>, decltype(dup_vatom), decltype(ndup_vatom)>::get(dup_vatom, ndup_vatom);
    auto a_vatom = v_vatom.template access<AtomicDup_v<NEIGHFLAG_USED, DeviceType>>();
    for (int k = 0; k < 6; ++k) a_vatom(j, k) += static_cast<KK_ACC_FLOAT>(v[k]);
  }
  if (cvflag_atom) {
    auto v_cvatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG_USED, DeviceType>, decltype(dup_cvatom), decltype(ndup_cvatom)>::get(dup_cvatom, ndup_cvatom);
    auto a_cvatom = v_cvatom.template access<AtomicDup_v<NEIGHFLAG_USED, DeviceType>>();
    for (int k = 0; k < 6; ++k) a_cvatom(j, k) += static_cast<KK_ACC_FLOAT>(v[k]);
    a_cvatom(j, 6) += static_cast<KK_ACC_FLOAT>(-r12[1] * f12[0]);   // yx
    a_cvatom(j, 7) += static_cast<KK_ACC_FLOAT>(-r12[2] * f12[0]);   // zx
    a_cvatom(j, 8) += static_cast<KK_ACC_FLOAT>(-r12[2] * f12[1]);   // zy
  }
}

/* ----------------------------------------------------------------------
   forces on the pairs of atom i, split in two kernels so each keeps less state:
   radial + ZBL here, angular in TagPairNEPForceAngular (compiled per LMAX/MB)
------------------------------------------------------------------------- */

template<class DeviceType>
template<int EVFLAG>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPForceRadial<EVFLAG>, const int &r, EV_FLOAT &ev) const
{
  const int i = d_ilist(r + chunk_start);
  const int t1 = d_type_map(type(i));
  if (t1 < 0) return;

  auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG_USED, DeviceType>, decltype(dup_f), decltype(ndup_f)>::get(dup_f, ndup_f);
  auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG_USED, DeviceType>>();
  auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG_USED, DeviceType>, decltype(dup_eatom), decltype(ndup_eatom)>::get(dup_eatom, ndup_eatom);
  auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG_USED, DeviceType>>();

  const int jnum = d_numneigh_short(r);
  const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const double *c = d_params.data() + coff;
  const int nt = num_types;
  const int fst = static_cast<int>(d_Fp.stride(1));
  const nep_kk::SV Fp_rad = nep_kk::make_sv(&d_Fp(r, 0), fst);

  // ZBL per-atom quantities
  const int zi_atomic = zbl_enabled ? d_atomic_numbers(t1) + 1 : 0;
  const double pow_zi = zbl_enabled ? d_pow_z(t1) : 0.0;

  double fi[3] = {0.0, 0.0, 0.0};

  for (int jj = 0; jj < jnum; ++jj) {
    const int j = d_neighbors_short(r, jj);
    const int t2 = d_type_map(type(j));
    const double r12[3] = {x(j, 0) - xi, x(j, 1) - yi, x(j, 2) - zi};
    const double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
    double f12[3] = {0.0, 0.0, 0.0};
    bool any = false;
    double d12 = -1.0;

    // ---- radial ----
    {
      const double rc = PAIR_RC_RAD(t1, t2);
      if (d12sq < rc * rc) {
        any = true;
        const double rcinv = PAIR_RCINV_RAD(t1, t2);
        d12 = Kokkos::sqrt(d12sq);
        const double d12inv = 1.0 / d12;
        if (use_table) {
          int il; double wr;
          table_index(d12 * rcinv, il, wr);
          const double wl = 1.0 - wr;
          const double *g = d_gnp_rad.data() + ((size_t) (t1 * nt + t2) * nep_kk::TABLE_LENGTH + il) * (n_max_radial + 1);
          for (int n = 0; n <= n_max_radial; ++n) {
            const double gnp12 = g[n] * wl + g[n + n_max_radial + 1] * wr;
            const double tmp12 = Fp_rad[n] * gnp12 * d12inv;
            for (int d = 0; d < 3; ++d) f12[d] += tmp12 * r12[d];
          }
        } else {
          double fc12, fcp12;
          nep_kk::find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
          double fn12[nep_kk::MAX_NUM_N], fnp12[nep_kk::MAX_NUM_N];
          nep_kk::find_fn_and_fnp(basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
          for (int n = 0; n <= n_max_radial; ++n) {
            double gnp12 = 0.0;
            for (int k = 0; k <= basis_size_radial; ++k) {
              const int c_index = nep_kk::get_c_index(t1 * nt + t2, n, k, n_max_radial, basis_size_radial);
              gnp12 += fnp12[k] * c[c_index];
            }
            const double tmp12 = Fp_rad[n] * gnp12 * d12inv;
            for (int d = 0; d < 3; ++d) f12[d] += tmp12 * r12[d];
          }
        }
      }
    }

    // ---- ZBL (full list: each pair visited twice, hence the 0.5) ----
    if (zbl_enabled && d12sq < zbl_max_rc_outer * zbl_max_rc_outer) {
      if (d12 < 0.0) d12 = Kokkos::sqrt(d12sq);
      const double d12inv = 1.0 / d12;
      const int zj = d_atomic_numbers(t2) + 1;
      const double a_inv = (pow_zi + d_pow_z(t2)) * 2.134563;
      const double zizj = nep_kk::K_C_SP * zi_atomic * zj;
      double fz, fpz;
      if (zbl_flexible) {
        const int ta = t1 < t2 ? t1 : t2;
        const int tb = t1 < t2 ? t2 : t1;
        const int idx = ta * zbl_num_types - (ta * (ta - 1)) / 2 + (tb - ta);
        double para[10];
        for (int k = 0; k < 10; ++k) para[k] = d_zbl_para(10 * idx + k);
        nep_kk::find_f_and_fp_zbl(para, zizj, a_inv, d12, d12inv, fz, fpz);
      } else {
        double rc_inner = zbl_rc_inner;
        double rc_outer = zbl_rc_outer;
        if (zbl_typewise) {
          const double rr = (tab.COV[zi_atomic - 1] + tab.COV[zj - 1]) * zbl_typewise_factor;
          rc_outer = rr < rc_outer ? rr : rc_outer;
          rc_inner = 0.0;
        }
        nep_kk::find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, fz, fpz);
      }
      const double f2 = fpz * d12inv * 0.5;
      any = true;
      f12[0] += r12[0] * f2;
      f12[1] += r12[1] * f2;
      f12[2] += r12[2] * f2;
      if (EVFLAG) {
        if (eflag_global) ev.evdwl += static_cast<KK_ACC_FLOAT>(fz * 0.5);
        if (eflag_atom) a_eatom(i) += static_cast<KK_ACC_FLOAT>(fz * 0.5);
      }
    }

    if (!any) continue;

    fi[0] += f12[0];
    fi[1] += f12[1];
    fi[2] += f12[2];
    a_f(j, 0) -= static_cast<KK_ACC_FLOAT>(f12[0]);
    a_f(j, 1) -= static_cast<KK_ACC_FLOAT>(f12[1]);
    a_f(j, 2) -= static_cast<KK_ACC_FLOAT>(f12[2]);
    this->template tally_pair<EVFLAG>(ev, i, j, r12, f12);
  }

  a_f(i, 0) += static_cast<KK_ACC_FLOAT>(fi[0]);
  a_f(i, 1) += static_cast<KK_ACC_FLOAT>(fi[1]);
  a_f(i, 2) += static_cast<KK_ACC_FLOAT>(fi[2]);
}

template<class DeviceType>
template<int EVFLAG>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPForceRadial<EVFLAG>, const int &ii) const
{
  EV_FLOAT ev;
  this->template operator()<EVFLAG>(TagPairNEPForceRadial<EVFLAG>(), ii, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int EVFLAG, int LMAX, int MB>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPForceAngular<EVFLAG, LMAX, MB>, const int &r, EV_FLOAT &ev) const
{
  const int i = d_ilist(r + chunk_start);
  const int t1 = d_type_map(type(i));
  if (t1 < 0) return;

  auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG_USED, DeviceType>, decltype(dup_f), decltype(ndup_f)>::get(dup_f, ndup_f);
  auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG_USED, DeviceType>>();

  const int jnum = d_numneigh_short(r);
  const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
  const double *c = d_params.data() + coff;
  const int nt = num_types;
  const int fst = static_cast<int>(d_Fp.stride(1));
  const nep_kk::SV Fp_ang = nep_kk::make_sv(&d_Fp(r, n_max_radial + 1), fst);
  const nep_kk::SV sum_fxyz = nep_kk::make_sv(&d_sum_fxyz(r, 0), static_cast<int>(d_sum_fxyz.stride(1)));

  double fi[3] = {0.0, 0.0, 0.0};

  for (int jj = 0; jj < jnum; ++jj) {
    const int j = d_neighbors_short(r, jj);
    const int t2 = d_type_map(type(j));
    const double r12[3] = {x(j, 0) - xi, x(j, 1) - yi, x(j, 2) - zi};
    const double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
    const double rc = PAIR_RC_ANG(t1, t2);
    if (d12sq >= rc * rc) continue;
    const double rcinv = PAIR_RCINV_ANG(t1, t2);
    const double d12 = Kokkos::sqrt(d12sq);
    double f12[3] = {0.0, 0.0, 0.0};
    if (use_table) {
      int il; double wr;
      table_index(d12 * rcinv, il, wr);
      const double wl = 1.0 - wr;
      const size_t row = ((size_t) (t1 * nt + t2) * nep_kk::TABLE_LENGTH + il) * (n_max_angular + 1);
      const double *g = d_gn_ang.data() + row;
      const double *gp = d_gnp_ang.data() + row;
      for (int n = 0; n <= n_max_angular; ++n) {
        const double gn12 = g[n] * wl + g[n + n_max_angular + 1] * wr;
        const double gnp12 = gp[n] * wl + gp[n + n_max_angular + 1] * wr;
        nep_kk::accumulate_f12<LMAX, MB>(tab, L_max, has_q_222, has_q_1111, has_q_112, has_q_123, has_q_233,
                                         has_q_134, num_L, n, n_max_angular + 1, d12, r12, gn12, gnp12,
                                         Fp_ang, sum_fxyz, f12);
      }
    } else {
      double fc12, fcp12;
      nep_kk::find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      double fn12[nep_kk::MAX_NUM_N], fnp12[nep_kk::MAX_NUM_N];
      nep_kk::find_fn_and_fnp(basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= n_max_angular; ++n) {
        double gn12 = 0.0, gnp12 = 0.0;
        for (int k = 0; k <= basis_size_angular; ++k) {
          const int c_index = nep_kk::get_c_index(t1 * nt + t2, n, k, n_max_angular, basis_size_angular, num_c_radial);
          gn12 += fn12[k] * c[c_index];
          gnp12 += fnp12[k] * c[c_index];
        }
        nep_kk::accumulate_f12<LMAX, MB>(tab, L_max, has_q_222, has_q_1111, has_q_112, has_q_123, has_q_233,
                                         has_q_134, num_L, n, n_max_angular + 1, d12, r12, gn12, gnp12,
                                         Fp_ang, sum_fxyz, f12);
      }
    }

    fi[0] += f12[0];
    fi[1] += f12[1];
    fi[2] += f12[2];
    a_f(j, 0) -= static_cast<KK_ACC_FLOAT>(f12[0]);
    a_f(j, 1) -= static_cast<KK_ACC_FLOAT>(f12[1]);
    a_f(j, 2) -= static_cast<KK_ACC_FLOAT>(f12[2]);
    this->template tally_pair<EVFLAG>(ev, i, j, r12, f12);
  }

  a_f(i, 0) += static_cast<KK_ACC_FLOAT>(fi[0]);
  a_f(i, 1) += static_cast<KK_ACC_FLOAT>(fi[1]);
  a_f(i, 2) += static_cast<KK_ACC_FLOAT>(fi[2]);
}

template<class DeviceType>
template<int EVFLAG, int LMAX, int MB>
KOKKOS_INLINE_FUNCTION
void NEPKernel<DeviceType>::operator()(TagPairNEPForceAngular<EVFLAG, LMAX, MB>, const int &ii) const
{
  EV_FLOAT ev;
  this->template operator()<EVFLAG, LMAX, MB>(TagPairNEPForceAngular<EVFLAG, LMAX, MB>(), ii, ev);
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class PairNEPKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairNEPKokkos<LMPHostType>;
#endif
}    // namespace LAMMPS_NS
