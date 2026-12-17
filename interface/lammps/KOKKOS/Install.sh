#!/bin/bash
# Install the portable Kokkos NEP pair style into a LAMMPS source tree.
# usage: Install.sh /path/to/lammps
# Requires: USER-NEP installed (see top-level README), then configure with -DPKG_KOKKOS=yes.
set -e
L=${1:?usage: Install.sh /path/to/lammps}
H=$(cd "$(dirname "$0")" && pwd)
cp "$H"/pair_NEP_kokkos.h "$H"/pair_NEP_kokkos.cpp "$H"/nep_kokkos_utilities.h "$L/src/KOKKOS/"
# nep_utilities.h (host constant tables) is included by pair_NEP_kokkos.cpp
cp "$H"/../../../src/nep_utilities.h "$L/src/USER-NEP/" 2>/dev/null || true
echo "Installed. Build with -DPKG_KOKKOS=yes -DPKG_USER-NEP=on (+ backend flags, see TESTING_GPU.md)."
