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

#include "neighbour_cache.h"

#include <algorithm>

#include "stats.h"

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

NeighbourCache::NeighbourCache(size_t max_bytes, uint32_t max_neighbours,
                               const std::atomic<uint64_t> &epoch)
    : m_epoch(epoch), m_max_bytes(max_bytes), m_max_neighbours(max_neighbours),
      m_slot_words(kHeaderWords + 2 * size_t{max_neighbours}) {
  // A slot hint is stored plus one in 32 bits, so the largest slot index
  // must stay below UINT32_MAX.
  m_capacity = static_cast<uint32_t>(
      std::min<size_t>(m_max_bytes / (m_slot_words * sizeof(uint64_t)),
                       size_t{kNoSlot} - 1));
  if (m_capacity == 0) return;  // budget below one slot: every fill refused

  m_words.resize(size_t{m_capacity} * m_slot_words);
  const uint64_t buckets = round_up_pow2(
      static_cast<uint64_t>(static_cast<double>(m_capacity) / kMaxLoad) + 1);
  // Bucket holds atomics, so it is not copy-assignable: size the vector and
  // let each element default-construct in place.
  m_index = std::vector<Bucket>(static_cast<size_t>(buckets));
  m_index_mask = buckets - 1;
  stat_add(ncache_bytes, static_cast<long long>(bytes()));
}

NeighbourCache::~NeighbourCache() {
  stat_add(ncache_bytes, -static_cast<long long>(bytes()));
}

bool NeighbourCache::open(uint32_t slot, uint64_t key, uint64_t epoch,
                          uint64_t &seq, uint64_t &count) {
  uint64_t *w = slot_words(slot);
  seq = word(w + kSeqWord).load(std::memory_order_acquire);
  if ((seq & 1) != 0) return false;
  count = word(w + kCountWord).load(std::memory_order_relaxed);
  return word(w + kKeyWord).load(std::memory_order_relaxed) == key &&
         word(w + kEpochWord).load(std::memory_order_relaxed) == epoch &&
         count <= m_max_neighbours;
}

bool NeighbourCache::find(uint64_t key, uint64_t epoch, const Hint &hint,
                          uint32_t &slot, uint64_t &seq, uint64_t &count) {
  if (m_capacity == 0) return false;
  if (hint.slot < m_capacity && open(hint.slot, key, epoch, seq, count)) {
    stat_add(ncache_direct_hits, 1);
    slot = hint.slot;
    return true;
  }
  for (uint64_t i = mix(key) & m_index_mask, n = 0; n <= m_index_mask;
       i = (i + 1) & m_index_mask, ++n) {
    Bucket &b = m_index[static_cast<size_t>(i)];
    const uint64_t k = b.key.load(std::memory_order_acquire);
    // A free bucket, or one of another epoch, ends the run: see the header.
    if (k == 0 || b.epoch.load(std::memory_order_relaxed) != epoch) break;
    if (k != key) continue;

    const uint32_t s = b.slot.load(std::memory_order_relaxed);
    if (!open(s, key, epoch, seq, count)) return false;
    if (hint.parent < m_capacity) record_hint(hint.parent, hint.pos, s);
    slot = s;
    return true;
  }
  return false;
}

void NeighbourCache::record_hint(uint32_t parent, uint32_t pos,
                                 uint32_t slot) {
  if (pos >= m_max_neighbours) return;
  uint64_t *d = slot_words(parent) + kHeaderWords + 2 * size_t{pos};
  const uint64_t v = uint64_t{slot} + 1;
  // One attempt per word: a failed exchange means the entry was just
  // rewritten, and whoever rewrote it set its hint.
  const auto store_high = [](uint64_t *p, uint64_t high) {
    auto r = word(p);
    uint64_t old = r.load(std::memory_order_relaxed);
    r.compare_exchange_strong(old, (old & kIdMask) | (high << 48),
                              std::memory_order_relaxed);
  };
  store_high(d, v >> 16);
  store_high(d + 1, v & 0xffff);
}

uint32_t NeighbourCache::resident_slot(uint64_t key, uint64_t epoch) {
  for (uint64_t i = mix(key) & m_index_mask, n = 0; n <= m_index_mask;
       i = (i + 1) & m_index_mask, ++n) {
    const Bucket &b = m_index[static_cast<size_t>(i)];
    const uint64_t k = b.key.load(std::memory_order_relaxed);
    if (k == 0 || b.epoch.load(std::memory_order_relaxed) != epoch) break;
    if (k == key) return b.slot.load(std::memory_order_relaxed);
  }
  return kNoSlot;
}

void NeighbourCache::insert(uint8_t level, NID nid, uint64_t epoch,
                            const std::vector<Node> &nodes) {
  if (m_capacity == 0 || nodes.size() > m_max_neighbours) {
    stat_add(ncache_refused, 1);
    return;
  }
  const uint64_t key = make_key(level, nid);
  std::lock_guard<std::mutex> guard(m_fill_mutex);
  // A write finished after the list was read, so it may be stale.
  if (m_epoch.load(std::memory_order_acquire) != epoch) {
    stat_add(ncache_refused, 1);
    return;
  }
  if (m_fill_epoch != epoch) {
    // First fill of this epoch: every slot and bucket of the last one is
    // stale, so hand the slots out again from the start.
    m_fill_epoch = epoch;
    m_used = 0;
  }

  for (uint64_t i = mix(key) & m_index_mask, n = 0; n <= m_index_mask;
       i = (i + 1) & m_index_mask, ++n) {
    Bucket &b = m_index[static_cast<size_t>(i)];
    const uint64_t k = b.key.load(std::memory_order_relaxed);
    const bool current = k != 0 && b.epoch.load(std::memory_order_relaxed) ==
                                       epoch;
    if (current && k == key) return;  // another search filled it first
    if (current) continue;

    if (m_used == m_capacity) {
      stat_add(ncache_refused, 1);
      return;
    }
    const uint32_t slot = m_used++;
    uint64_t *w = slot_words(slot);
    // The hints are looked up before the slot is opened, so the index is not
    // probed while the slot is odd.
    m_hint_buf.resize(nodes.size());
    for (size_t j = 0; j < nodes.size(); ++j) {
      const uint32_t s = resident_slot(make_key(level, nodes[j].nid), epoch);
      m_hint_buf[j] = s == kNoSlot ? 0 : uint64_t{s} + 1;
    }
    // Seqlock write: odd, fence, data, then even (release). A reader that
    // saw the old even value and copies across this notices the change.
    const uint64_t seq = word(w + kSeqWord).load(std::memory_order_relaxed);
    word(w + kSeqWord).store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    word(w + kKeyWord).store(key, std::memory_order_relaxed);
    word(w + kEpochWord).store(epoch, std::memory_order_relaxed);
    word(w + kCountWord).store(nodes.size(), std::memory_order_relaxed);
    uint64_t *d = w + kHeaderWords;
    for (size_t j = 0; j < nodes.size(); ++j) {
      const uint64_t h = m_hint_buf[j];
      word(d + 2 * j).store(nodes[j].nid.value | ((h >> 16) << 48),
                            std::memory_order_relaxed);
      word(d + 2 * j + 1).store(nodes[j].vid.value | ((h & 0xffff) << 48),
                                std::memory_order_relaxed);
    }
    word(w + kSeqWord).store(seq + 2, std::memory_order_release);

    b.slot.store(slot, std::memory_order_relaxed);
    b.epoch.store(epoch, std::memory_order_relaxed);
    b.key.store(key, std::memory_order_release);
    return;
  }
  stat_add(ncache_refused, 1);
}

}  // namespace svector::hnsw
