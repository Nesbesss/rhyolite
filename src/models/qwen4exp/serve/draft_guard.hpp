#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

// Stateless host-side detector. Slot state and sampling decisions stay with the caller.
// The generic detector needs only token equality. The outer wrapper recognizes the
// control ids and triple-backtick tokens in the pinned Qwen4 tokenizer.
namespace basalt::models::qwen4exp::draft_guard {

constexpr int32_t open = 248068, close = 248069, tool = 248058;
constexpr int32_t fence = 71093, space_fence = 52451;
constexpr size_t history = 1536, region = 192, width = 8;
constexpr size_t maximum = history + region - width;
constexpr size_t buckets = 512;
enum class Trigger { none, periodic, cycle, dense, recurring, landmark, length };

inline bool is_fence(int32_t id) { return id == fence || id == space_fence; }
inline bool stopped(int32_t id) { return id == close || id == tool; }

inline const char* name(Trigger t) {
    switch (t) {
    case Trigger::periodic: return "periodic";
    case Trigger::cycle: return "cycle";
    case Trigger::dense: return "dense";
    case Trigger::recurring: return "recurring";
    case Trigger::landmark: return "landmark";
    case Trigger::length: return "length";
    default: return nullptr;
    }
}

// Build an index only on the latest 1,720 ids. Indices are biased by 1 for the
// zero sentinel. Hash collisions cost another comparison and never count as a hit.
struct Recent {
    uint16_t heads[buckets]{};
    uint16_t previous[maximum];
    const int32_t* ids;

    Recent(const int32_t* p, size_t count) : ids(p) {
        for (size_t j = 0; j + width <= count; ++j) {
            uint32_t mix = uint32_t(ids[j]) * 0x9e3779b1u;
            mix ^= uint32_t(ids[j + 3]) * 0x85ebca77u;
            mix ^= uint32_t(ids[j + 7]) * 0xc2b2ae3du;
            uint16_t& head = heads[mix >> 23];
            previous[j] = head;
            head = static_cast<uint16_t>(j + 1);
        }
    }

    int matches(size_t end, size_t length, int needed) const {
        const size_t start = end - length;
        const size_t last = end - width;
        const size_t span = std::min(start, history - length);
        int hits = 0;
        for (uint16_t link = previous[last]; link; ) {
            const size_t earlier = size_t(link) - 1;
            const size_t distance = last - earlier;
            if (distance > span) break;
            if (!std::memcmp(ids + start, ids + start - distance, length * sizeof(*ids)) &&
                ++hits == needed) break;
            link = previous[earlier];
        }
        return hits;
    }
};

// A single repeated source fragment, a common introduction, or a long response
// alone is insufficient. Verify recurrence over several disjoint portions of text.
inline Trigger detect(const int32_t* ids, size_t count) {
    if (!ids || count < 65) return Trigger::none;
    const int32_t* tail = ids + count - 64;
    for (size_t lag = 1; lag <= 24 && lag <= count - 64; ++lag) {
        if (*tail == *(tail - lag) && !std::memcmp(tail, tail - lag, 64 * sizeof(*ids)))
            return Trigger::periodic;
    }
    if (count < region) return Trigger::none;
    const size_t n = std::min(count, maximum);
    const Recent index(ids + count - n, n);
    int once[3]{}, twice[3]{};
    for (size_t j = 0; j < 24; ++j) {
        const int hits = index.matches(n - region + (j + 1) * width, width, 2);
        once[j / 8] += hits > 0;
        twice[j / 8] += hits > 1;
    }
    const int broad = once[0] + once[1] + once[2];
    const int recurring = twice[0] + twice[1] + twice[2];
    if (broad >= 18 && *std::min_element(once, once + 3) >= 4 && recurring >= 4)
        return Trigger::dense;
    if (recurring >= 9 && *std::min_element(twice, twice + 3) >= 2 && broad >= 13)
        return Trigger::recurring;
    if (once[0] + once[1] >= 5 && once[2] >= 3 && twice[0] + twice[1] >= 2 &&
        (index.matches(n, 24, 3) == 3 || index.matches(n, 50, 2) == 2))
        return Trigger::landmark;
    return Trigger::none;
}

// The slot's last emitted token (anchor) has not yet been appended to ids. Only
// the prompt's final structural token is consulted. User/tool text, preceding
// conversations and cached prefixes are excluded from all repetition counts.
inline Trigger classify(const int32_t* ids, size_t total, int64_t produced,
                        int64_t limit, int32_t anchor = -1) {
    if (!ids || produced < 1 || uint64_t(produced) > total || stopped(anchor) || is_fence(anchor))
        return Trigger::none;
    const size_t n = size_t(produced - 1);
    const int32_t* generated = ids + total - n;
    if (generated[-1] != open) return Trigger::none;
    const bool cap = limit > 0 && produced >= limit;
    // Every threshold is monotone in available history. A negative decision on
    // the whole suffix is also negative after restricting to the last fence.
    // Avoid a full thought scan on ordinary windows, even for long answers.
    const Trigger candidate = cap ? Trigger::length : detect(generated, n);
    if (candidate == Trigger::none) return Trigger::none;
    size_t start = 0;
    bool fenced = false;
    for (size_t j = 0; j < n; ++j) {
        const int32_t id = generated[j];
        if (stopped(id)) return Trigger::none;
        if (is_fence(id)) {
            start = j + 1;
            fenced = !fenced;
        }
    }
    if (fenced) return Trigger::none;
    if (cap || !start) return candidate;
    return detect(generated + start, n - start);
}

// 502 can lock onto a whole paragraph. Look for an exact second copy of a long
// block or at least 64 matching tokens for a shorter period. Exclude the prompt,
// answer, tool arguments and the contents of a single code fence. A cycle that
// repeats whole fenced blocks is still a loop. A match changes only the draw
// policy for the rest of this slot's request, never its text or token budget.
inline Trigger classify_502(const int32_t* ids, size_t total, int64_t produced, int32_t anchor) {
    if (!ids || produced < 66 || uint64_t(produced) > total || stopped(anchor) || is_fence(anchor))
        return Trigger::none;
    const size_t n = size_t(produced - 1);
    const int32_t* generated = ids + total - n;
    if (generated[-1] != open) return Trigger::none;
    const int32_t* end = ids + total;
    for (size_t lag = 1; lag <= 512 && lag * 2 <= n; ++lag) {
        const size_t match = std::max<size_t>(64, lag);
        if (match + lag > n) break;
        if (end[-1] != *(end - lag - 1) ||
            std::memcmp(end - match, end - match - lag, match * sizeof(*ids))) continue;
        bool fenced = false;
        for (auto p = generated; p != end; ++p) {
            if (stopped(*p)) return Trigger::none;
            if (is_fence(*p)) fenced = !fenced;
        }
        if (!fenced) return Trigger::cycle;
        break;
    }
    // The existing detector also recognizes variations on a repeated plan.
    return classify(ids, total, produced, 0, anchor);
}

}  // namespace basalt::models::qwen4exp::draft_guard
