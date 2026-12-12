// Check the bounded history index against an independent full scan, including in Release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "models/qwen4exp/serve/draft_guard.hpp"

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

namespace guard = basalt::models::qwen4exp::draft_guard;

static bool repeated_window(const int32_t* ids, size_t count) {
    return guard::detect(ids, count) != guard::Trigger::none;
}

static bool return_to_target(const int32_t* ids, size_t count, int64_t produced, int64_t limit, int32_t anchor = -1) {
    return guard::name(guard::classify(ids, count, produced, limit, anchor)) != nullptr;
}

// Straight scan of the unbounded input. No hashed lists or token coalescing.
static bool oracle(const std::vector<int32_t>& v) {
    const size_t n = v.size();
    if (n <= 64) return false;
    auto copies = [&](size_t end, size_t length, size_t gap, int cap) {
        int total = 0;
        for (size_t lag = 1; lag <= gap && lag <= end - length; ++lag) {
            if (std::equal(v.begin() + end - length, v.begin() + end, v.begin() + end - length - lag))
                if (++total == cap) break;
        }
        return total;
    };
    if (copies(n, 64, 24, 1)) return true;
    if (n < 192) return false;
    int a[3]{}, b[3]{};
    for (int i = 0; i < 24; ++i) {
        const int z = copies(n - 8 * i, 8, 1528, 2);
        if (z > 0) ++a[i / 8];
        if (z > 1) ++b[i / 8];
    }
    const int first = a[0] + a[1] + a[2], second = b[0] + b[1] + b[2];
    return (first >= 18 && a[0] >= 4 && a[1] >= 4 && a[2] >= 4 && second >= 4) ||
           (first >= 13 && second >= 9 && b[0] >= 2 && b[1] >= 2 && b[2] >= 2) ||
           (a[0] >= 3 && a[1] + a[2] >= 5 && b[1] + b[2] >= 2 &&
               (copies(n, 24, 1512, 3) == 3 || copies(n, 50, 1486, 2) == 2));
}

int main() {
    assert(!return_to_target(nullptr, 0, 0, 0));
    assert(!return_to_target(nullptr, 0, INT64_MAX, 0));
    assert(!return_to_target(nullptr, 0, 1, 0));
    assert(!repeated_window(nullptr, 128));
    std::mt19937 rng{167432};
    auto draw = [&](int alphabet) { return static_cast<int32_t>(rng() % alphabet); };
    std::vector<int32_t> v;
    int hits = 0;
    for (int i = 0; i < 12000; ++i) {
        const size_t n = i < 2048 ? size_t(i) : size_t(draw(4500));
        v.resize(n);
        for (auto& x : v) x = draw(i % 7 == 0 ? 2 : 101);
        if (n > 2 && i % 3 != 0) {
            const size_t span = std::min(n, size_t(draw(850)));
            const size_t period = std::min(size_t(draw(190) + 1), n);
            for (size_t j = std::max(n - span, period); j < n; ++j) {
                if (i % 3 == 1 || draw(10) != 0) v[j] = v[j - period];
            }
        }
        if (i % 19 == 0) for (auto& x : v) x *= (1 << 10); // increased hash collisions
        const bool ref = oracle(v);
        assert(ref == repeated_window(v.data(), v.size()));
        std::vector<int32_t> context(1024, 42);
        context.push_back(guard::open);
        context.insert(context.end(), v.begin(), v.end());
        assert(return_to_target(context.data(), context.size(), n + 1, 0) == ref);
        assert(!return_to_target(context.data(), context.size(), n + 1, 0, guard::close));
        assert(!return_to_target(context.data(), context.size(), n + 1, 0, guard::tool));
        assert(!return_to_target(context.data(), context.size(), n + 1, 0, guard::fence));
        context[1024] = guard::close;
        assert(!return_to_target(context.data(), context.size(), n + 1, 0));
        assert(!return_to_target(context.data(), context.size(), n + 1, 1));
        assert(!return_to_target(context.data(), context.size(), -1, 0));
        assert(!return_to_target(context.data(), context.size(), INT64_MAX, 0));
        hits += ref;
    }
    assert(hits > 2000 && hits < 10000);
    std::printf("verified %d synthetic windows (%d triggers)\n", 12000, hits);
    v.assign(12000, 67);
    v.push_back(guard::open);
    const size_t base = v.size();
    auto active = [&](int64_t cap = 0) {
        return return_to_target(v.data(), v.size(), v.size() - base + 1, cap);
    };
    assert(!active() && active(1));
    v.insert(v.end(), 64, 67);
    assert(!active());
    v.push_back(67);
    assert(active());
    v.push_back(guard::fence);
    v.insert(v.end(), 900, 67);
    assert(!active() && !active(1));
    v.push_back(guard::space_fence);
    assert(!active());
    v.insert(v.end(), 128, 40);
    assert(active());
    v.push_back(guard::close);
    v.insert(v.end(), 512, 40);
    assert(!active() && !active(160));
    v.push_back(guard::open);  // a nested marker after an answer never reopens this slot
    v.insert(v.end(), 512, 40);
    assert(!active());
    std::printf("verified prompt boundary, close/tool anchors, code fences and optional cap\n");

    auto fast = [&](int32_t anchor = 7) {
        return guard::classify_502(v.data(), v.size(), v.size() - base + 1, anchor);
    };
    assert(guard::classify_502(nullptr, 1, 1, 0) == guard::Trigger::none);
    assert(guard::classify_502(v.data(), v.size(), INT64_MAX, 0) == guard::Trigger::none);
    for (size_t lag : {1u, 24u, 51u, 150u, 237u, 512u}) {
        v.resize(base);
        const size_t threshold = lag + std::max<size_t>(lag, 64);
        for (size_t i = 0; i < threshold; ++i) v.push_back(int32_t(i % lag));
        assert(fast() == guard::Trigger::cycle);
        for (auto id : {guard::close, guard::tool, guard::fence}) assert(fast(id) == guard::Trigger::none);
        v[base - 1] = guard::close;
        assert(fast() == guard::Trigger::none);
        v[base - 1] = guard::open;
        v.pop_back();
        assert(fast() != guard::Trigger::cycle);
    }
    for (auto marker : {guard::close, guard::tool, guard::space_fence}) {
        v.resize(base);
        v.push_back(marker);
        v.insert(v.end(), 600, 99);
        assert(fast() == guard::Trigger::none);
    }
    v.resize(base);
    for (int i = 0; i < 4; ++i) {
        v.push_back(guard::fence);
        v.insert(v.end(), 48, 23);
        v.push_back(guard::space_fence);
        v.push_back(17);
    }
    assert(fast() == guard::Trigger::cycle);
    std::printf("verified 502 cycle lengths, whole code blocks and slot boundaries\n");
}
