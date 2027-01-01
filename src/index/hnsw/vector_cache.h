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

// VectorCache: a byte-bounded, VID-keyed cache of vectors in the form the
// distance kernel consumes -- decoded, quantized to int16, with the per-vector
// terms the metric needs already folded in.
//
// CONTRACT: this cache exists solely to drive graph traversal and candidate
// ranking inside the index. What it holds is a DERIVED, LOSSY, metric-specific
// form -- not the stored vector. It must never be read to answer anything the
// user sees; an entry is an operand for the kernel and nothing else.
//
// Why not raw bytes: a first version cached the page bytes as fetched, and made
// queries ~5% SLOWER despite a 99.98% hit rate. A hit replaced a (warm) page
// fetch with a hash lookup but left every per-call cost in place -- the decode
// still ran on every distance call, the copy into the evaluator's scratch still
// happened. Caching the kernel-ready form removes both, and halves the bytes so
// twice as many vectors fit a given budget.
//
// LIFETIME CONTRACT the caller depends on: get()/insert() return a pointer to
// an entry that the caller then reads in place -- resolve_node_data() hands it
// straight to the distance kernel, with no copy. That is the point of the
// design (the paged path must copy, because its bytes live under a page latch
// that has to be released before the distance loop runs; a cache entry has no
// latch, so it can be read where it lies).
//
// FILL ONCE. A slot is written exactly once, when it is filled, and is never
// rewritten. Once the cache is full it stops admitting: a miss is handed back
// in its stored f32 form without becoming resident. Nothing is evicted
// to make room for anything else. So an entry's address AND its contents are
// stable for the life of the cache, and a QData* stays valid until the whole
// cache is torn down.
//
// Why not a replacement policy: measured on GCP at 60k x 784 (92 MB working
// set), an evicting cache held below that set runs at 0.66x of no cache at
// all -- the miss path, the quantize and the eviction are paid on top of the
// page read that happens anyway, for a hit rate too low to pay for them. Above
// the working set it never evicted at all. There is no budget at which
// replacement earned its cost, so the policy is to fill what fits and leave
// the rest to the paged path. Recency is also a poor predictor here: every
// query enters at the same top-layer points and fans out along different
// paths, so a leaf's recency says little about the next query.
//
// MIXED FORMS ARE DELIBERATE. A vector the cache refused is compared in f32,
// one it holds is compared in int16, within the same search. The alternative --
// quantizing a refused vector so every comparison matches -- measured WORSE
// than having no cache at all once the cache is full: the quantize is paid on
// every read and immediately thrown away, which at a quarter of the working
// set cost 3.6x on build and 0.41x on queries. Choosing the kernel per
// comparison instead brings that to 0.92x of no cache, degrading gracefully
// rather than falling off.
//
// What it gives up is that a distance no longer depends only on the two
// vectors: which kernel ran depends on what happened to be resident. int16
// error here is ~1e-4 relative, far below the gaps that decide neighbour
// ordering, and recall measured identical (1.0000) at every budget from a
// quarter of the working set to eight times it -- but two near-equidistant
// candidates could in principle order differently than they would have.
//
// VISIBILITY. An entry carries the trx_ref of the transaction that wrote the
// vector, so a hit gives the search what it needs for visible() without
// reading the vector record. Only a vector that is not delete marked is
// admitted, and delete marking (or undeleting) a vector retires its entry
// before the deleting transaction commits. So a hit is never delete marked,
// and a vector whose delete marking a reader must weigh is read from its
// record, as without a cache.
//
// Invalidate retires a slot rather than recycling it: the resident set only
// ever shrinks between rebuilds. Its callers are delete marking and the
// VID-reuse guards on the write path, so query-only work never tombstones
// anything.
//
// CONCURRENCY. Readers run lock-free and write nothing. Fill-once is what
// makes that possible: a slot is written once, so there is no reclamation to
// protect against and a reader's QData* can never be invalidated under it --
// no pin, no epoch, no refcount on the read path.
//
// The protocol is two atomics:
//
//   - m_used is the allocation cursor. One fetch_add claims a slot, which is
//     what makes ownership exclusive without a lock. A claim past the limit is
//     given back and the insert is refused.
//   - Bucket::vid is the publication point. A filling thread writes the slot's
//     bytes and its index first, then RELEASES vid; a reader ACQUIRES vid
//     before trusting either. So a reader either does not see the key, and
//     takes the miss path, or sees it and is guaranteed finished bytes.
//
// invalidate() releases a tombstone the same way: a concurrent reader sees the
// key or does not, and both are correct answers.
//
// Filling is serialized by m_fill_mutex, which insert() holds only to publish
// and invalidate() holds throughout. Readers fill too (every miss on a
// cache-enabled index), so two threads can miss the same vid at once; under
// the mutex the second finds the first's entry and returns it, and no two
// fills claim the same bucket. invalidate() also bumps the generation of the
// vid's stripe, so a fill whose record was read before a delete mark was
// written, but which publishes after the invalidation, is refused rather than
// publishing a vector that looks not delete marked.
//
// Construction and replacement are serialized by a mutex in
// IndexStore::vector_cache(), taken once per scan -- never during traversal
// and never under a storage latch, so it sits outside the lock hierarchy
// rather than inside it.
//
// WHAT IS STILL NOT SAFE: nothing tracks which scans are using a cache, so a
// cache that is replaced is retired rather than freed (see
// retire_vector_cache()). A scan already in flight keeps using the old one,
// which is correct but means a budget or mode change leaks one cache until the
// store is destroyed. Bounded by operator actions, not by workload.
//
// The counters (hits, misses, resident bytes) are relaxed atomics, so they are
// exact in aggregate but may be read mid-update. entries() is likewise a
// snapshot. None of them is load-bearing for correctness.

#ifndef VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_VECTOR_CACHE_H
#define VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_VECTOR_CACHE_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "../../quantize.h"
#include "hnsw.h"
#include "stats.h"

namespace svector::hnsw {

// Cache lines of an entry prefetch_entry() loads; 0 loads the whole entry.
// Set at build time, for measuring: -DVSQL_VECTOR_PREFETCH_LINES=<n>.
#ifndef VSQL_VECTOR_PREFETCH_LINES
#define VSQL_VECTOR_PREFETCH_LINES 4
#endif
inline constexpr uintptr_t kPrefetchEntryLines = VSQL_VECTOR_PREFETCH_LINES;

// 1: prefetch_entry() loads the lines past the first kPrefetchEntryLines into
// L2 only, instead of leaving them to the hardware prefetcher. Set at build
// time, for measuring: -DVSQL_VECTOR_PREFETCH_REST_L2=1.
#ifndef VSQL_VECTOR_PREFETCH_REST_L2
#define VSQL_VECTOR_PREFETCH_REST_L2 0
#endif
inline constexpr bool kPrefetchEntryRestL2 = VSQL_VECTOR_PREFETCH_REST_L2;

// How many candidates ahead of the one being compared the search prefetches
// the cached vector of (LayerOperations::PREFETCH_AHEAD). Set at build time,
// for measuring: -DVSQL_VECTOR_PREFETCH_AHEAD=<n>.
#ifndef VSQL_VECTOR_PREFETCH_AHEAD
#define VSQL_VECTOR_PREFETCH_AHEAD 1
#endif
inline constexpr size_t kPrefetchAhead = VSQL_VECTOR_PREFETCH_AHEAD;
static_assert(kPrefetchAhead >= 1);

class VectorCache {
public:
  // `padded_dim` is the quantized vector length every entry is built to (see
  // quant::qvector_padded_dim); the kernel requires it to be uniform, so it is
  // fixed for the cache's lifetime rather than carried per entry.
  VectorCache(size_t max_bytes, uint32_t dim, uint32_t padded_dim);

  using TrxRef = vsql::preview_storage::Segment::TrxRef;

  // Takes its resident entries off the cache_bytes gauge, which counts every
  // live cache. The SDK destroys an index's store, and with it this cache,
  // after the index is dropped.
  ~VectorCache();

  // Look up vid. Returns the resident QData and sets trx_ref to the
  // transaction that wrote the vector, or returns nullptr on a miss.
  const quant::QData *get(VID vid, TrxRef &trx_ref);

  // The generation insert() checks for vid. Read it BEFORE reading the
  // vector record whose floats will be passed to insert().
  uint64_t fill_generation(VID vid) const;

  // As get(), but counts neither a hit nor a miss. For a look-ahead that
  // finds an entry ahead of the comparison that uses it: that comparison
  // counts the hit (count_hit()), or looks the vid up with get() if peek()
  // missed, so counting here would count the lookup twice.
  const quant::QData *peek(VID vid, TrxRef &trx_ref);

  // Counts the hit get() would have counted, for a caller that uses an entry
  // peek() returned instead of looking it up again.
  void count_hit() const;

  // Starts loading vid's index bucket into the CPU cache without reading it,
  // so a get() or peek() of vid shortly after does not wait on memory. Issued
  // for every candidate of a batch at once, the bucket misses overlap instead
  // of being paid one after another.
  void prefetch_bucket(VID vid) const {
    if (m_capacity == 0) return;
    __builtin_prefetch(&m_index[static_cast<size_t>(mix(vid.value) &
                                                    m_index_mask)]);
  }

  // Starts loading the first kPrefetchEntryLines cache lines of entry q,
  // which peek() or get() returned, or the whole entry when that is 0. The
  // kernel reads an entry end to end, so after the first lines the hardware
  // prefetcher can stream the rest; each software prefetch beyond that costs
  // an instruction and a fill buffer. With kPrefetchEntryRestL2 the rest is
  // loaded into L2, so it starts early without taking L1 space from the
  // entries compared before it.
  void prefetch_entry(const quant::QData *q) const {
    constexpr uintptr_t kLine = 64;
    const auto begin = reinterpret_cast<uintptr_t>(q) & ~(kLine - 1);
    const auto end = reinterpret_cast<uintptr_t>(q) + m_entry_bytes;
    auto head_end = end;
    if (kPrefetchEntryLines > 0) {
      head_end = std::min(end, begin + kPrefetchEntryLines * kLine);
    }
    for (uintptr_t p = begin; p < head_end; p += kLine) {
      __builtin_prefetch(reinterpret_cast<const void *>(p));
    }
    if constexpr (kPrefetchEntryRestL2) {
      for (uintptr_t p = head_end; p < end; p += kLine) {
        __builtin_prefetch(reinterpret_cast<const void *>(p), 0, 2);
      }
    }
  }

  // Quantize `dim` floats at `src` and make the result resident for vid,
  // written by trx_ref, returning the entry. The vector must not be delete
  // marked. `generation` is fill_generation(vid) from before the record was
  // read: if vid was invalidated since, the record may be stale and the entry
  // is refused. If another thread made vid resident meanwhile, its entry is
  // returned. Returns NULLPTR when the entry is refused or the cache is full:
  // nothing is evicted to make room, so the caller must use the stored form
  // instead. A refusal is not an error.
  const quant::QData *insert(VID vid, const float *src, TrxRef trx_ref,
                             uint64_t generation);

  // Drop one entry: its vector is being delete marked or undeleted, or its
  // VID was freed and may be reused.
  void invalidate(VID vid);

  // Note a budget change. Returns true when the budget actually differs, which
  // means this cache must be REPLACED -- the slab is sized once at construction
  // and its slots never move, so a budget cannot be applied in place. The owner
  // drops the cache and builds one at the new size.
  bool set_max_bytes(size_t max_bytes);

  uint32_t dim() const { return m_dim; }
  uint32_t padded_dim() const { return m_padded_dim; }
  size_t resident_bytes() const {
    return m_live.load(std::memory_order_relaxed) * m_entry_bytes;
  }
  size_t entries() const { return m_live.load(std::memory_order_relaxed); }

private:
  // SLOT STORAGE. One slab, mapped once at capacity, entries at fixed stride,
  // so a slot's address never moves and the lifetime contract above holds
  // by construction rather than by a container's guarantees. One mapping for
  // the whole cache, and a QData is reached by indexing rather than by chasing
  // a pointer. The mapping reserves the budget; the OS commits each page only
  // when a fill first writes to it (see the constructor).
  struct SlabUnmap {
    size_t bytes;
    void operator()(unsigned char *p) const;
  };
  std::unique_ptr<unsigned char, SlabUnmap> m_slab;
  // Slots the slab was BUILT to hold. Fixed for the cache's life: the slab is
  // never reallocated, because that would move every entry and invalidate the
  // pointers callers hold.
  uint32_t m_capacity = 0;
  // Slots the CURRENT budget allows, <= m_capacity. Separate from capacity so
  // max_cache_size can be lowered at runtime: the slab keeps its allocation
  // but the cache holds fewer entries. Raising it again takes effect only up
  // to m_capacity.
  uint32_t m_limit = 0;
  std::atomic<uint32_t> m_live{0};  // slots currently occupied
  // Slots ever handed out, and the ALLOCATION CURSOR: a filling thread claims
  // its slot with one fetch_add, which is what makes slot ownership exclusive
  // without a lock. Only ever grows, and never past m_limit -- a retired slot
  // is not returned for reuse, so this is a cursor rather than a high-water
  // mark.
  std::atomic<uint32_t> m_used{0};

  quant::QData *slot_data(uint32_t slot) {
    return reinterpret_cast<quant::QData *>(m_slab.get() +
                                            size_t{slot} * m_entry_bytes);
  }

  // Per-slot bookkeeping. No recency or reference bit: nothing is ever chosen
  // for replacement, so there is no ordering to maintain and get() stays a
  // pure read.
  struct Meta {
    uint64_t vid = 0;
    bool occupied = false;
  };
  std::vector<Meta> m_meta;

  // OPEN-ADDRESSED INDEX, vid -> slot. A chaining map (std::unordered_map)
  // costs two dependent cache misses per probe: the bucket array, then the
  // chain node. This is one flat array of {vid, slot}: linear probing
  // keeps the common case to a single miss, and probes that do collide land on
  // the same cache line. Power-of-two sized and kept at <= 50% load so probe
  // runs stay short.
  //
  // A direct-mapped table would be better still, but a VID is a Column::Ref --
  // a {page, slot} encoding, not a sequence number -- so the key space is far
  // larger than the row count and sparse. Hence a hash, with a mixing step:
  // the low bits of a ref are slot indices that repeat across pages, and
  // libstdc++'s std::hash<uint64_t> is the identity, so the raw key clusters
  // badly.
  // 0 == never used, kTombstone == retired. VID::INVALID is 0, so neither
  // sentinel can collide with a real key.
  static constexpr uint64_t kTombstone = ~uint64_t{0};
  // `vid` is the PUBLICATION POINT for an entry. A filling thread writes the
  // slot's bytes and its `slot` index first, then releases `vid` last; a
  // reader acquires `vid` before touching either. So a reader that sees a key
  // is guaranteed to see finished bytes behind it, and one that does not
  // simply takes the miss path. Nothing else about a bucket ever changes
  // after publication -- entries are written once -- so this one pair of
  // atomics is the whole protocol.
  struct Bucket {
    std::atomic<uint64_t> vid{0};
    uint32_t slot = 0;
    TrxRef trx_ref{};
  };
  std::vector<Bucket> m_index;
  uint64_t m_index_mask = 0;

  static uint64_t mix(uint64_t x) {
    // splitmix64 finalizer: cheap, and spreads the low-entropy slot bits of a
    // Column::Ref across the whole word.
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  // Serializes fills and invalidations; never taken by get() or peek().
  std::mutex m_fill_mutex;
  // Bumped by invalidate() for every vid in a stripe; see fill_generation().
  static constexpr size_t kGenerationStripes = 1024;
  std::array<std::atomic<uint64_t>, kGenerationStripes> m_generation{};
  static size_t generation_stripe(uint64_t vid) {
    return static_cast<size_t>(mix(vid) & (kGenerationStripes - 1));
  }

  // Index probe: returns the bucket for vid, occupied or free to claim.
  Bucket *probe(uint64_t vid);
  void index_insert(uint64_t vid, uint32_t slot, TrxRef trx_ref);
  void index_erase(uint64_t vid);


  size_t m_max_bytes;
  const uint32_t m_dim;
  const uint32_t m_padded_dim;
  const size_t m_entry_bytes;
};

} // namespace svector::hnsw

#endif // VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_VECTOR_CACHE_H
