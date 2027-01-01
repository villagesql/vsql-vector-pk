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


#ifndef VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_PREFETCH_CONFIG_H
#define VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_PREFETCH_CONFIG_H

#include <cstddef>

namespace svector::hnsw {

// How many candidates ahead of the one being compared the search prefetches
// the cached vector of (LayerOperations::PREFETCH_AHEAD). Set at build time,
// for measuring: -DVSQL_VECTOR_PREFETCH_AHEAD=<n>.
#ifndef VSQL_VECTOR_PREFETCH_AHEAD
#define VSQL_VECTOR_PREFETCH_AHEAD 1
#endif
inline constexpr size_t kPrefetchAhead = VSQL_VECTOR_PREFETCH_AHEAD;
static_assert(kPrefetchAhead >= 1);

} // namespace svector::hnsw

#endif // VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_PREFETCH_CONFIG_H
