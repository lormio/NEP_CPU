/* -*- c++ -*- ----------------------------------------------------------
   Portable Kokkos version of the NEP pair style (NEP_CPU).
   Runs on any Kokkos backend (CUDA, HIP, SYCL, OpenMP, Serial). Pure Kokkos: no
   vendor-specific code.  Supports ordinary NEP (model_type 0, charge_mode 0), typewise
   cutoffs, and fixed / typewise / flexible ZBL.

   Design note: the kernels are NOT members of the Pair object. The Pair class
   (PairNEP -> NEP nep_model) is large and holds std::vectors; copying it into every GPU
   launch breaks the launch mechanism of some backends. All device state therefore lives in
   the small trivially-copyable struct NEPKernel below.

   Part of NEP_CPU, licensed like the rest of the LAMMPS interface (GNU General Public
   License). No separate copyright is claimed for this file; it is derived from NEP_CPU/GPUMD
   and LAMMPS code and carries the same license.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(nep/kk, PairNEPKokkos<LMPDeviceType>);
PairStyle(nep/kk/device, PairNEPKokkos<LMPDeviceType>);
PairStyle(nep/kk/host, PairNEPKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_PAIR_NEP_KOKKOS_H
#define LMP_PAIR_NEP_KOKKOS_H

#include "pair_kokkos.h"
#include "pair_NEP.h"
#include "neigh_list_kokkos.h"
#include "nep_kokkos_utilities.h"

namespace LAMMPS_NS {

struct TagPairNEPShortNeigh {};
// LMAX / MB: compile-time cap on the angular order and on the many-body terms compiled into the
// angular code (see gen_utilities.py); picked per model in coeff(), (8, 2) is the generic version
template<int LMAX, int MB> struct TagPairNEPAngularSums {};        // one thread per (atom, n)
template<int EVFLAG, int LMAX, int MB> struct TagPairNEPDescriptor {};
template<int EVFLAG> struct TagPairNEPForceRadial {};              // radial + ZBL
template<int EVFLAG, int LMAX, int MB> struct TagPairNEPForceAngular {};

/* ----------------------------------------------------------------------
   device-side state and kernels (trivially copyable)
------------------------------------------------------------------------- */

template<class DeviceType>
struct NEPKernel {
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef EV_FLOAT value_type;

  static constexpr int NEIGHFLAG_USED = HALFTHREAD;  // full list, scatter to neighbor j

  using KKDeviceType = typename KKDevice<DeviceType>::value;
  template<typename DataType, typename Layout>
  using DupScatterView = KKScatterView<DataType, Layout, KKDeviceType, KKScatterSum, KKScatterDuplicated>;
  template<typename DataType, typename Layout>
  using NonDupScatterView = KKScatterView<DataType, Layout, KKDeviceType, KKScatterSum, KKScatterNonDuplicated>;

  // ---- atom data (set every step) ----
  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_kkacc_1d_3 f;
  typename AT::t_int_1d_randomread type;
  typename AT::t_kkacc_1d d_eatom;
  typename AT::t_kkacc_1d_6 d_vatom;
  typename AT::t_kkacc_1d_9 d_cvatom;

  DupScatterView<KK_ACC_FLOAT*[3], typename DAT::t_kkacc_1d_3::array_layout> dup_f;
  DupScatterView<KK_ACC_FLOAT*, typename DAT::t_kkacc_1d::array_layout> dup_eatom;
  DupScatterView<KK_ACC_FLOAT*[6], typename DAT::t_kkacc_1d_6::array_layout> dup_vatom;
  DupScatterView<KK_ACC_FLOAT*[9], typename DAT::t_kkacc_1d_9::array_layout> dup_cvatom;
  NonDupScatterView<KK_ACC_FLOAT*[3], typename DAT::t_kkacc_1d_3::array_layout> ndup_f;
  NonDupScatterView<KK_ACC_FLOAT*, typename DAT::t_kkacc_1d::array_layout> ndup_eatom;
  NonDupScatterView<KK_ACC_FLOAT*[6], typename DAT::t_kkacc_1d_6::array_layout> ndup_vatom;
  NonDupScatterView<KK_ACC_FLOAT*[9], typename DAT::t_kkacc_1d_9::array_layout> ndup_cvatom;

  typename AT::t_neighbors_2d d_neighbors;
  typename AT::t_int_1d_randomread d_ilist;
  typename AT::t_int_1d_randomread d_numneigh;
  typename AT::t_int_2d_dl d_neighbors_short;
  typename AT::t_int_1d d_numneigh_short;

  // ---- model (set in coeff); read-only data carries the RandomAccess hint ----
  template<class T> using RView = Kokkos::View<T*, DeviceType, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  RView<double> d_params;                          // whole NEP parameter vector
  RView<int> d_w0off, d_b0off, d_w1off;            // per NEP type offsets
  RView<double> d_q_scaler, d_rc_radial, d_rc_angular, d_energy_ref;
  RView<int> d_atomic_numbers;
  RView<int> d_type_map;                           // LAMMPS type -> NEP type (-1 = none)
  RView<double> d_zbl_para;
  RView<double> d_pairs;                           // per type pair: rc_rad, 1/rc_rad, rc_ang, 1/rc_ang
  RView<double> d_pow_z;                           // per type: (Z+1)^0.23 for ZBL
  nep_kk::NEPTab tab;

  // optional tabulated radial functions, layout [t12][idx][n] (n fastest): the left and right
  // interpolation rows are adjacent in memory
  Kokkos::View<double*, DeviceType> d_gn_rad, d_gnp_rad, d_gn_ang, d_gnp_ang;
  int use_table;

  // per-chunk workspace (row = atom index within the chunk). Default layout of the execution
  // space: LayoutLeft on GPUs (lane-adjacent atoms hit adjacent addresses), LayoutRight on CPUs.
  Kokkos::View<double**, DeviceType> d_Fp;        // (chunk, dim)
  Kokkos::View<double**, DeviceType> d_sum_fxyz;  // (chunk, (n_max_ang+1)*NUM_OF_ABC)
  // descriptor and ANN hidden-layer derivative rows: kept in global memory instead of
  // dynamically indexed private arrays (which land in GPU scratch memory)
  Kokkos::View<double**, DeviceType> d_q;         // (chunk, dim)
  Kokkos::View<double**, DeviceType> d_ann;       // (chunk, num_neurons1)
  int chunk_start;                                // first ilist index of the current chunk
  int sort_types;                                 // sort short-list rows by neighbor type

  // ---- scalars ----
  int num_types, dim, num_neurons1, n_max_radial, n_max_angular, L_max, num_L, num_abc;
  int basis_size_radial, basis_size_angular;
  int has_q_222, has_q_1111, has_q_112, has_q_123, has_q_233, has_q_134;
  int b1off, coff, num_c_radial, stride_sum;
  int zbl_enabled, zbl_flexible, zbl_num_types, zbl_typewise;
  double zbl_rc_inner, zbl_rc_outer, zbl_typewise_factor, zbl_max_rc_outer;
  double cutmax_sq;
  int eflag_global, eflag_atom, vflag_global, vflag_atom, cvflag_atom, vflag_either;

  KOKKOS_INLINE_FUNCTION
  static void table_index(const double d12_reduced, int &il, double &wr)
  {
    const double di = d12_reduced * nep_kk::TABLE_SEGMENTS;
    il = static_cast<int>(di);
    if (il == nep_kk::TABLE_SEGMENTS) --il;
    wr = di - il;
  }

  // ---- kernels ----
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPShortNeigh, const int &ii) const;

  int chunk_n;   // atoms in the current chunk (index mapping of the (atom, n) kernel)

  template<int LMAX, int MB>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPAngularSums<LMAX, MB>, const int &idx) const;

  template<int EVFLAG, int LMAX, int MB>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPDescriptor<EVFLAG, LMAX, MB>, const int &ii, EV_FLOAT &ev) const;

  template<int EVFLAG, int LMAX, int MB>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPDescriptor<EVFLAG, LMAX, MB>, const int &ii) const;

  template<int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPForceRadial<EVFLAG>, const int &ii, EV_FLOAT &ev) const;

  template<int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPForceRadial<EVFLAG>, const int &ii) const;

  template<int EVFLAG, int LMAX, int MB>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPForceAngular<EVFLAG, LMAX, MB>, const int &ii, EV_FLOAT &ev) const;

  template<int EVFLAG, int LMAX, int MB>
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairNEPForceAngular<EVFLAG, LMAX, MB>, const int &ii) const;

  template<int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void tally_pair(EV_FLOAT &ev, const int &i, const int &j, const double *r12, const double *f12) const;
};

/* ----------------------------------------------------------------------
   builds one radial or angular table (gn and gnp) on the device
------------------------------------------------------------------------- */

template<class DeviceType>
struct NEPTableBuild {
  typedef DeviceType device_type;
  const double *c;                                 // coefficient block (radial or angular)
  typename NEPKernel<DeviceType>::template RView<double> rc_type;
  Kokkos::View<double*, DeviceType> gn, gnp;
  int nt, n_max, basis_size, c_offset;

  KOKKOS_INLINE_FUNCTION
  void operator()(const int tt) const
  {
    const int t12 = tt / nep_kk::TABLE_LENGTH;
    const int idx = tt % nep_kk::TABLE_LENGTH;
    const int t1 = t12 / nt, t2 = t12 % nt;
    const double rc = (rc_type(t1) + rc_type(t2)) * 0.5;
    const double rcinv = 1.0 / rc;
    const double d12 = idx * nep_kk::TABLE_RESOLUTION * rc;
    double fc12, fcp12;
    nep_kk::find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
    double fn12[nep_kk::MAX_NUM_N], fnp12[nep_kk::MAX_NUM_N];
    nep_kk::find_fn_and_fnp(basis_size, rcinv, d12, fc12, fcp12, fn12, fnp12);
    for (int n = 0; n <= n_max; ++n) {
      double gn12 = 0.0, gnp12 = 0.0;
      for (int k = 0; k <= basis_size; ++k) {
        const int c_index = nep_kk::get_c_index(t12, n, k, n_max, basis_size, c_offset);
        gn12 += fn12[k] * c[c_index];
        gnp12 += fnp12[k] * c[c_index];
      }
      gn(tt * (n_max + 1) + n) = gn12;
      gnp(tt * (n_max + 1) + n) = gnp12;
    }
  }
};

/* ---------------------------------------------------------------------- */

template<class DeviceType>
class PairNEPKokkos : public PairNEP {
 public:
  enum {EnabledNeighFlags = FULL};
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  PairNEPKokkos(class LAMMPS *);
  ~PairNEPKokkos() override;

  void settings(int, char **) override;
  void compute(int, int) override;
  void coeff(int, char **) override;
  void init_style() override;

 protected:
  NEPKernel<DeviceType> k;   // device functor state
  Kokkos::View<double*, DeviceType> d_consts;  // owner of the constant tables pointed to by k.tab

  typename AT::t_kkfloat_1d_3_lr_randomread x;   // used by pair_virial_fdotr_compute
  typename AT::t_kkacc_1d_3 f;

  DAT::ttransform_kkacc_1d k_eatom;
  DAT::ttransform_kkacc_1d_6 k_vatom;
  DAT::ttransform_kkacc_1d_9 k_cvatom;

  int need_dup;
  int nmax_atoms;      // rows of the per-chunk workspace
  int chunk_size;      // pair_style nep/kk chunk N
  int sort_opt;        // pair_style nep/kk sort
  int use_table_opt;   // pair_style nep/kk table
  int eflag, vflag;
  int variant;         // compiled angular specialisation: 0 = (4,0), 1 = (4,1), 2 = (8,2)

  int model_loaded;    // coeff() has run

  template<int LMAX, int MB>
  void launch_chunk(int n, EV_FLOAT &ev);
  void apply_options();   // settings that depend on the loaded model (table, sort)

  friend void pair_virial_fdotr_compute<PairNEPKokkos>(PairNEPKokkos *);
};

}    // namespace LAMMPS_NS

#endif
#endif
