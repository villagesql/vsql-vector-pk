// Copyright (c) 2026 VillageSQL Contributors
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License, version 2.0,
// as published by the Free Software Foundation.
//
// This program is designed to work with certain software (including
// but not limited to OpenSSL) that is licensed under separate terms,
// as designated in a particular file or component or in included license
// documentation.  The authors of MySQL hereby grant you an additional
// permission to link the program and your derivative works with the
// separately licensed software that they have either included with
// the program or referenced in the documentation.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License, version 2.0, for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301  USA

#ifndef VILLAGESQL_EXAMPLES_VSQL_SVECTOR_SRC_DISTANCE_REGISTRY_H
#define VILLAGESQL_EXAMPLES_VSQL_SVECTOR_SRC_DISTANCE_REGISTRY_H

#include <cstring>

#include "native_vector.h"

// The single owner of the HNSW profile <-> distance KERNEL correspondence.
//
// One name per HNSW profile, and one map from name to the matching kernel in
// native_vector.h. Both sides of the extension bind against these symbols:
//   - index registration (vector.cc) names each HNSW profile with kProfile*,
//     and
//   - index code reads the name of the profile bound to the vector column
//     (Index::profile_name()) and maps it to its kernel via dist_for_profile().
// Keeping both on these symbols means a rename can never silently mismatch the
// two.
// This lives in its own file (not native_vector.h) so the kernels stay pure
// math and the profile policy has one obvious home.
namespace svector::native {

// The kernels over dim floats at each operand (the native_vector.h form that
// can read stored bytes in place).
using DistFn = double (*)(const float *, const float *, uint32_t);

inline constexpr const char kProfileL1[] = "hnsw_l1";
inline constexpr const char kProfileL2[] = "hnsw_l2";
inline constexpr const char kProfileCosine[] = "hnsw_cosine";
inline constexpr const char kProfileInnerProduct[] = "hnsw_inner_product";

// Map a profile name to its kernel; nullptr if the name is unknown.
//
// The inner-product profile maps to the negated inner product: the raw inner
// product is a similarity (higher = more similar), and a graph built with it
// as its distance links each vector to the ones pointing away from it.
inline DistFn dist_for_profile(const char *name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, kProfileL2) == 0) return &dist_squared_l2;
  if (std::strcmp(name, kProfileL1) == 0) return &dist_l1;
  if (std::strcmp(name, kProfileCosine) == 0) return &dist_cosine;
  if (std::strcmp(name, kProfileInnerProduct) == 0)
    return &dist_negative_inner_product;
  return nullptr;
}

}  // namespace svector::native

#endif  // VILLAGESQL_EXAMPLES_VSQL_SVECTOR_SRC_DISTANCE_REGISTRY_H
