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

// NeighbourCache: a frozen copy of the graph's neighbour lists, for searches
// on an index nobody is writing to.
//
// A search reads a node's neighbour list from its NeighbourEntry record once
// per expanded node, through a page lookup, latch and mini-transaction. This
// cache holds each list a search has read, keyed by (level, NID), so the next
// search that expands the node reads it from memory instead, where it lies.
//
// FROZEN. Every graph write (insert, delete mark, purge) bumps the store's
// graph epoch when it finishes, and an entry is only served while the epoch
// it was filled in is still current. So the first write makes the whole cache
// stale at once, and searches refill it once writes stop. Nothing tracks which
// lists a write changed: the cache is for load-then-query workloads, and costs
// a refill after every write burst in anything else.
//
// Why the epoch is bumped AFTER the write: a list filled while a write is in
// flight may hold the old or the new state of that write, exactly as a page
// read at the same moment would. The bump that follows retires it, so no entry
// outlives the write it raced with. A search that reads the epoch before the
// bump and is served an entry afterwards sees the graph as it was a moment
// earlier, which is what a search that read the page a moment earlier sees.
//
// ONLY SEARCHES USE IT. Insert and purge read neighbour lists they are about
// to rewrite, and a write must see the writes before it, so a graph doing
// either never has the cache attached (see IndexGraph::set_neighbour_cache()).
//
// FILL ONCE PER EPOCH. Slots are handed out from a cursor, as in VectorCache,
// and never rewritten within an epoch. The first fill of a new epoch starts
// the cursor again and reuses the slots, which a search holding an older
// epoch may still be reading. So each slot is read under a sequence number: a
// filler makes it odd while it writes and even when it is done, and a reader
// that sees it odd, or sees it change while it walks the list, discards what
// it read and takes the page path. The reader takes no lock. Every word of a
// slot is read and written through std::atomic_ref, so a torn read is detected
// rather than undefined.
//
// SLOT HINTS. Each neighbour in a list carries the slot its own list was last
// found at, so a search that expands that neighbour next goes straight to the
// slot instead of probing the index. A hint is only ever a guess: a slot is
// trusted when its key and epoch match, exactly as after a probe. A fill hints
// the neighbours whose lists are already resident. A lookup that had to probe
// stores the slot it found into the entry that led to it, with a single
// compare-and-swap on the entry's spare high bits, so lists filled before
// their neighbours gain hints as searches run. That store is the one write a
// reader makes. It never changes the NID or VID bits of the word, so a reader
// of the entry sees the same neighbour either way, and does not need the
// sequence number to cover it.
//
// An index bucket is only a hint at a slot: it is rewritten in place when a
// new epoch reuses it, so a reader may see one bucket field from before the
// reuse and one from after. The slot repeats the key and the epoch, and a
// reader trusts an entry only when both match inside one sequence window.
//
// Buckets of an older epoch count as free, to fillers and readers alike, so a
// new epoch needs no clearing pass: an entry of the current epoch was placed
// at the first bucket on its probe run that was free or stale, and every
// bucket before it was then current and stays current until the next bump.
//
// Sized once from the budget, like VectorCache, and replaced rather than
// resized when the budget changes. The whole budget is allocated up front.

#ifndef VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_NEIGHBOUR_CACHE_H
#define VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_NEIGHBOUR_CACHE_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "hnsw.h"
#include "stats.h"

namespace svector::hnsw {

class NeighbourCache {
public:
  // `max_neighbours` is the longest list any level holds (level 0's), which
  // every slot is sized for. `epoch` is the store's graph epoch, which
  // outlives this cache.
  NeighbourCache(size_t max_bytes, uint32_t max_neighbours,
                 const std::atomic<uint64_t> &epoch);

  // Takes the slots off the nbr_cache_bytes gauge.
  ~NeighbourCache();

  // The epoch a lookup and the fill after it must both use. Read it BEFORE
  // reading the record whose list will be passed to insert().
  uint64_t epoch() const { return m_epoch.load(std::memory_order_acquire); }

  static constexpr uint32_t kNoSlot = UINT32_MAX;

  // Where a node's list may be: the slot it was last found at, and the list
  // entry that said so (that list's slot and the neighbour's position in it),
  // which a lookup that has to probe updates.
  struct Hint {
    uint32_t slot = kNoSlot;
    uint32_t parent = kNoSlot;
    uint32_t pos = 0;
  };

  // Call f(const Node &neighbour, const Hint &hint) for each neighbour in the
  // list for (level, nid) filled in `epoch`, reading the slot where it lies.
  // `level` is a LevelStore::LevelId's value. Returns true when every call saw
  // the list as filled. Returns false on a miss, or when the slot changed
  // while f ran: the caller then discards whatever f was given and reads the
  // record instead.
  template <typename F>
  bool visit(uint8_t level, NID nid, uint64_t epoch, const Hint &hint, F &&f);

  // Starts loading every cache line of the slot a hint names: the header and
  // a full-length list, since the count is not known until the header
  // arrives. A stale hint costs only the loads.
  void prefetch(const Hint &hint) const {
    if (hint.slot >= m_capacity) return;
    constexpr uintptr_t kLine = 64;
    const auto *w = m_words.data() + size_t{hint.slot} * m_slot_words;
    const auto begin = reinterpret_cast<uintptr_t>(w) & ~(kLine - 1);
    const auto end =
        reinterpret_cast<uintptr_t>(w) + m_slot_words * sizeof(uint64_t);
    for (uintptr_t p = begin; p < end; p += kLine) {
      __builtin_prefetch(reinterpret_cast<const void *>(p));
    }
  }

  // Make `nodes` resident for (level, nid), as read after epoch() returned
  // `epoch`. Refused when a write has finished since, or when the cache is
  // full. A refusal is not an error.
  void insert(uint8_t level, NID nid, uint64_t epoch,
              const std::vector<Node> &nodes);

  // Returns true when max_bytes differs from the budget this cache was built
  // for, which means it must be replaced.
  bool set_max_bytes(size_t max_bytes) const {
    return max_bytes != m_max_bytes;
  }

  size_t bytes() const { return m_words.size() * sizeof(uint64_t); }

private:
  // The level goes above the 47 bits a NID uses (its Column::Ref and the
  // incoming flag), so one word keys both. 0 stays free: a valid NID is never
  // 0.
  static uint64_t make_key(uint8_t level, NID nid) {
    return nid.value | (uint64_t{level} << 48);
  }

  static uint64_t mix(uint64_t x) {
    // splitmix64 finalizer, as in VectorCache: a NID is a {page, slot}
    // reference whose low bits repeat across pages.
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  // SLOT LAYOUT, in 64-bit words from the slot's first word:
  //   [0] sequence: odd while a filler writes the slot
  //   [1] key
  //   [2] epoch the entry was filled in
  //   [3] number of neighbours
  //   [4 ...] nid, vid for each neighbour
  // A NID or VID takes the low 48 bits of its word. The high 16 bits of the
  // pair hold the neighbour's slot hint plus one (0 for none): the nid word
  // its upper half, the vid word its lower half.
  static constexpr size_t kSeqWord = 0;
  static constexpr size_t kKeyWord = 1;
  static constexpr size_t kEpochWord = 2;
  static constexpr size_t kCountWord = 3;
  static constexpr size_t kHeaderWords = 4;
  static constexpr uint64_t kIdMask = (uint64_t{1} << 48) - 1;
  static_assert(NID::STORAGE_SIZE == 6 && VID::STORAGE_SIZE == 6,
                "a NID or VID must leave the high 16 bits of a word free");

  static uint32_t decode_hint(uint64_t nid_word, uint64_t vid_word) {
    const uint64_t v = ((nid_word >> 48) << 16) | (vid_word >> 48);
    return v == 0 ? kNoSlot : static_cast<uint32_t>(v - 1);
  }

  uint64_t *slot_words(uint32_t slot) {
    return m_words.data() + size_t{slot} * m_slot_words;
  }

  static std::atomic_ref<uint64_t> word(uint64_t *w) {
    return std::atomic_ref<uint64_t>(*w);
  }

  // Finds the current entry for key, at the hinted slot or by probing, and
  // reads its header. On success the caller reads `count` neighbours from
  // `slot` and then checks the sequence word against `seq`.
  bool find(uint64_t key, uint64_t epoch, const Hint &hint, uint32_t &slot,
            uint64_t &seq, uint64_t &count);

  // Reads the header of `slot` and checks it holds key in epoch.
  bool open(uint32_t slot, uint64_t key, uint64_t epoch, uint64_t &seq,
            uint64_t &count);

  // Stores `slot` as the hint of entry `pos` of list `parent`.
  void record_hint(uint32_t parent, uint32_t pos, uint32_t slot);

  // Under m_fill_mutex: the slot of key's current entry, or kNoSlot.
  uint32_t resident_slot(uint64_t key, uint64_t epoch);

  // Publication order for a bucket: slot and epoch, then key (release).
  struct Bucket {
    std::atomic<uint64_t> key{0};
    std::atomic<uint64_t> epoch{0};
    std::atomic<uint32_t> slot{0};
  };

  const std::atomic<uint64_t> &m_epoch;
  const size_t m_max_bytes;
  const uint32_t m_max_neighbours;
  const size_t m_slot_words;
  uint32_t m_capacity = 0;

  std::vector<uint64_t> m_words;
  std::vector<Bucket> m_index;
  uint64_t m_index_mask = 0;

  // Serializes fills; never taken by get().
  std::mutex m_fill_mutex;
  // Under m_fill_mutex: the epoch the slots handed out so far belong to, and
  // how many of them there are.
  uint64_t m_fill_epoch = 0;
  uint32_t m_used = 0;
  // Under m_fill_mutex: the encoded hints of the list being filled.
  std::vector<uint64_t> m_hint_buf;
};

template <typename F>
bool NeighbourCache::visit(uint8_t level, NID nid, uint64_t epoch,
                           const Hint &hint, F &&f) {
  uint32_t slot = 0;
  uint64_t seq = 0;
  uint64_t count = 0;
  if (!find(make_key(level, nid), epoch, hint, slot, seq, count)) {
    stat_add(ncache_misses, 1);
    return false;
  }
  uint64_t *w = slot_words(slot);
  uint64_t *d = w + kHeaderWords;
  for (uint32_t j = 0; j < count; ++j) {
    const uint64_t a = word(d + 2 * j).load(std::memory_order_relaxed);
    const uint64_t b = word(d + 2 * j + 1).load(std::memory_order_relaxed);
    f(Node{NID{a & kIdMask}, VID{b & kIdMask}},
      Hint{decode_hint(a, b), slot, j});
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  if (word(w + kSeqWord).load(std::memory_order_relaxed) != seq) {
    stat_add(ncache_misses, 1);
    return false;
  }
  stat_add(ncache_hits, 1);
  return true;
}

} // namespace svector::hnsw

#endif // VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_NEIGHBOUR_CACHE_H
