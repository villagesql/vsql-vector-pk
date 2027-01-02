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

#include "native_vector.h"

// The single owner of the HNSW profile <-> distance KERNEL correspondence.
//
// One name and one metric code per HNSW profile, and one map from code to the
// matching kernel in native_vector.h. Both sides of the extension bind against
// these symbols:
//   - index registration (vector.cc) names each HNSW profile with kProfile*,
//     and gives it a metric helper returning its DistMetric code, and
//   - index code calls the metric helper of the profile bound to the vector
//     column and maps the code to its kernel via dist_for_metric().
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

// The code an HNSW profile's metric helper returns, as a REAL.
enum class DistMetric : int {
  L1 = 1,
  L2_SQUARED = 2,
  COSINE = 3,
  NEGATIVE_INNER_PRODUCT = 4,
};

// Map a metric code to its kernel; nullptr if the code is unknown.
//
// The inner-product profile uses the negated inner product: the raw inner
// product is a similarity (higher = more similar), and a graph built with it
// as its distance links each vector to the ones pointing away from it.
inline DistFn dist_for_metric(double code) {
  if (code == static_cast<double>(DistMetric::L2_SQUARED))
    return &dist_squared_l2;
  if (code == static_cast<double>(DistMetric::L1)) return &dist_l1;
  if (code == static_cast<double>(DistMetric::COSINE)) return &dist_cosine;
  if (code == static_cast<double>(DistMetric::NEGATIVE_INNER_PRODUCT))
    return &dist_negative_inner_product;
  return nullptr;
}

// The metrics with a quantized (int16) kernel in quantize.h. An enum rather
// than a function pointer so the evaluator's switch inlines the kernel, as
// it did when squared L2 was the only one.
enum class QuantizedMetric { NONE, L2_SQUARED, COSINE, NEGATIVE_INNER_PRODUCT };

// Map a metric code to its quantized kernel; NONE if it has none. L1 has no
// precomputable per-vector reduction, so it never gets one. The list lives
// here, next to the metric codes, so adding a metric means touching one place.
inline QuantizedMetric quantized_metric_for(double metric) {
  if (metric == static_cast<double>(DistMetric::L2_SQUARED))
    return QuantizedMetric::L2_SQUARED;
  if (metric == static_cast<double>(DistMetric::COSINE))
    return QuantizedMetric::COSINE;
  if (metric == static_cast<double>(DistMetric::NEGATIVE_INNER_PRODUCT))
    return QuantizedMetric::NEGATIVE_INNER_PRODUCT;
  return QuantizedMetric::NONE;
}

// Whether this metric has a quantized kernel, and so whether an index on it
// can attach a vector cache.
inline bool has_quantized_kernel(double metric) {
  return quantized_metric_for(metric) != QuantizedMetric::NONE;
}

}  // namespace svector::native

#endif  // VILLAGESQL_EXAMPLES_VSQL_SVECTOR_SRC_DISTANCE_REGISTRY_H
