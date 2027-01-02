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


#include "vector_cache.h"

#include <algorithm>
#include <cassert>
#include <cstring>

#include <sys/mman.h>

namespace svector::hnsw {

namespace {
// Index kept at <= 50% load so linear-probe runs stay short.
constexpr double kMaxLoad = 0.5;

uint64_t round_up_pow2(uint64_t v) {
  uint64_t p = 1;
  while (p < v) p <<= 1;
  return p;
}
}  // namespace

VectorCache::VectorCache(size_t max_bytes, uint32_t dim, uint32_t padded_dim)
    : m_max_bytes(max_bytes), m_dim(dim), m_padded_dim(padded_dim),
      m_entry_bytes(quant::qdata_length(padded_dim)) {
  m_capacity = static_cast<uint32_t>(m_max_bytes / m_entry_bytes);
  m_limit = m_capacity;
  if (m_capacity == 0) return;  // budget below one entry: insert() uses scratch

  // The slab is RESERVED up front, for the whole budget, because that is what
  // makes slot addresses stable for the cache's life: growing it later would
  // move it and invalidate every pointer a caller holds. It is not COMMITTED
  // up front. An anonymous mapping is backed by memory only as each page is
  // first written, and fills write slots in order, so a 512 MB budget over an
  // index that needs 96 MB costs 96 MB. Building the cache costs only the
  // mapping call; zeroing the whole budget here would stall the first scan,
  // and every scan waiting on the cache mutex behind it.
  //
  // No MAP_NORESERVE: a budget the machine plainly cannot back is refused here
  // rather than failing on some later fill. A refused mapping leaves the cache
  // at capacity 0, so every insert is a refusal and the index runs from pages,
  // as with no cache at all.
  const size_t slab_bytes = size_t{m_capacity} * m_entry_bytes;
  void *slab = mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (slab == MAP_FAILED) {
    m_capacity = 0;
    m_limit = 0;
    return;
  }
  m_slab = std::unique_ptr<unsigned char, SlabUnmap>(
      static_cast<unsigned char *>(slab), SlabUnmap{slab_bytes});
  m_meta.resize(m_capacity);

  const uint64_t buckets = round_up_pow2(
      static_cast<uint64_t>(static_cast<double>(m_capacity) / kMaxLoad) + 1);
  // Bucket holds an atomic, so it is not copy-assignable: size the vector and
  // let each element default-construct in place.
  m_index = std::vector<Bucket>(static_cast<size_t>(buckets));
  m_index_mask = buckets - 1;
}

VectorCache::~VectorCache() {
  // Retired entries already left the gauge in invalidate(), so only what is
  // still resident comes off here.
  stat_add(vcache_resident_bytes, -static_cast<long long>(resident_bytes()));
}

void VectorCache::SlabUnmap::operator()(unsigned char *p) const {
  munmap(p, bytes);
}

VectorCache::Bucket *VectorCache::probe(uint64_t vid) {
  uint64_t i = mix(vid) & m_index_mask;
  for (;;) {
    Bucket &b = m_index[static_cast<size_t>(i)];
    // Acquire: pairs with the release in index_insert(). Seeing the key here
    // guarantees the slot's bytes, written before that release, are visible.
    const uint64_t cur = b.vid.load(std::memory_order_acquire);
    if (cur == vid) return &b;
    // Only a never-used bucket ends the run. A tombstone is walked past and
    // NOT reclaimed: claiming one would place a key earlier in its run than
    // the empty bucket that bounds some other key's run, and that other key
    // would then be unreachable. Tombstones therefore accumulate until the
    // cache is rebuilt, which is affordable because the resident set only
    // shrinks -- nothing re-fills a full cache, so probe runs cannot grow
    // without bound.
    if (cur == 0) return &b;
    i = (i + 1) & m_index_mask;
  }
}

void VectorCache::index_insert(uint64_t vid, uint32_t slot, TrxRef trx_ref) {
  Bucket *b = probe(vid);
  b->slot = slot;
  b->trx_ref = trx_ref;
  // Release LAST: everything written before this -- the slot and trx_ref here, and
  // the entry's bytes in the caller -- is visible to any reader that acquires
  // this vid.
  b->vid.store(vid, std::memory_order_release);
}

void VectorCache::index_erase(uint64_t vid) {
  Bucket *b = probe(vid);
  if (b->vid.load(std::memory_order_relaxed) != vid) return;
  // Leave a tombstone rather than reinserting the run that follows: relocating
  // a bucket is cheap, but repairing requires rewriting buckets a concurrent
  // probe may be walking. kTombstone keeps the run intact for lookups while
  // marking the slot gone; probe() treats it as occupied-but-not-matching.
  // Tombstones lengthen probe runs as they accumulate, which only a rebuild
  // clears -- acceptable because nothing erases during query-only work.
  b->vid.store(kTombstone, std::memory_order_release);
}

const quant::QData *VectorCache::get(VID vid, TrxRef &trx_ref) {
  if (m_capacity == 0) {
    stat_add(vcache_misses, 1);
    return nullptr;
  }
  Bucket *b = probe(vid.value);
  if (b->vid.load(std::memory_order_acquire) != vid.value) {
    stat_add(vcache_misses, 1);
    return nullptr;
  }
  stat_add(vcache_hits, 1);
  trx_ref = b->trx_ref;
  return slot_data(b->slot);
}

void VectorCache::count_hit() const { stat_add(vcache_hits, 1); }

const quant::QData *VectorCache::peek(VID vid, TrxRef &trx_ref) {
  if (m_capacity == 0) return nullptr;
  Bucket *b = probe(vid.value);
  if (b->vid.load(std::memory_order_acquire) != vid.value) return nullptr;
  trx_ref = b->trx_ref;
  return slot_data(b->slot);
}


uint64_t VectorCache::fill_generation(VID vid) const {
  return m_generation[generation_stripe(vid.value)].load(
      std::memory_order_acquire);
}

const quant::QData *VectorCache::insert(VID vid, const float *src,
                                        TrxRef trx_ref, uint64_t generation) {
  // Budget below one entry: nothing can ever become resident, so every insert
  // is a refusal.
  if (m_capacity == 0) {
    stat_add(vcache_admissions_refused, 1);
    return nullptr;
  }

  // Claim a slot. fetch_add is what makes ownership exclusive without a lock:
  // whatever else is filling concurrently, no two threads get the same index.
  // A claim past the limit is given back -- the cursor may briefly read above
  // m_limit, which costs nothing because nothing is sized from it.
  uint32_t slot = m_used.fetch_add(1, std::memory_order_relaxed);
  if (slot >= m_limit) {
    m_used.fetch_sub(1, std::memory_order_relaxed);
    // Full. Nothing is evicted to make room: a slot is written once and never
    // rewritten, which is what keeps a QData* valid for the cache's life.
    // Report the refusal and let the caller quantize into its OWN buffer --
    // this cache has no per-caller storage to lend, and two operands are live
    // at once during a comparison.
    stat_add(vcache_admissions_refused, 1);
    return nullptr;
  }

  // Fill the slot BEFORE publishing it. index_insert()'s release store is what
  // makes these bytes visible to a reader that later finds the key.
  auto *q = slot_data(slot);
  quant::quantize(src, m_dim, m_padded_dim, q);

  std::lock_guard lock(m_fill_mutex);
  // Another thread missed the same vid and published it first: use its entry.
  // The slot claimed above stays unused, as a retired slot does.
  Bucket *b = probe(vid.value);
  if (b->vid.load(std::memory_order_relaxed) == vid.value) {
    return slot_data(b->slot);
  }
  // vid was invalidated after the caller read its record, which may predate a
  // delete mark.
  if (m_generation[generation_stripe(vid.value)].load(
          std::memory_order_relaxed) != generation) {
    stat_add(vcache_admissions_refused, 1);
    return nullptr;
  }
  m_meta[slot].occupied = true;
  m_meta[slot].vid = vid.value;
  m_live.fetch_add(1, std::memory_order_relaxed);
  stat_add(vcache_resident_bytes, static_cast<long long>(m_entry_bytes));
  index_insert(vid.value, slot, trx_ref);
  return q;
}

void VectorCache::invalidate(VID vid) {
  if (m_capacity == 0) return;
  std::lock_guard lock(m_fill_mutex);
  m_generation[generation_stripe(vid.value)].fetch_add(
      1, std::memory_order_release);
  Bucket *b = probe(vid.value);
  if (b->vid.load(std::memory_order_acquire) != vid.value) return;
  const uint32_t slot = b->slot;
  index_erase(vid.value);
  // The slot is retired, not recycled: its bytes stay untouched because a
  // caller may still be reading them, and a later fill takes a fresh slot. So
  // the resident set only ever shrinks until the cache is rebuilt.
  m_meta[slot].occupied = false;
  m_live.fetch_sub(1, std::memory_order_relaxed);
  stat_add(vcache_tombstones, 1);
  stat_add(vcache_resident_bytes, -static_cast<long long>(m_entry_bytes));
}

bool VectorCache::set_max_bytes(size_t max_bytes) {
  if (max_bytes == m_max_bytes) return false;  // called per scan; usually a no-op
  // A budget change is a rebuild, not a resize. The slab is sized once at
  // construction and its slots never move, so there is no in-place way to
  // honour a raise: the caller drops this cache and builds one at the new
  // size. Returning rather than resizing keeps that decision with the owner,
  // which is the only place that knows no reader holds an entry.
  stat_add(vcache_limit_changes, 1);
  vcache_limit_slots = static_cast<long long>(max_bytes / m_entry_bytes);
  return true;
}

} // namespace svector::hnsw
