// src/models/qwen4exp/serve/tiers.cpp - tiers operations for the persistent engine.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"
#include <cstring>

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_event(cudaEvent_t ev, const char* what) {
    const cudaError_t e = cudaEventSynchronize(ev);
    if (e != cudaSuccess) {
        basalt::log::error("basalt serve", "%s: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
}  // namespace

// Seeds the adaptive tier's usage counts from the routing of the prompt just read, so the first adaptation rounds
// of a request already move the experts the new topic uses toward the GPUs.  The earlier usage decays to kSeedKeep and
// the prompt adds its routed-entry counts scaled to kSeedTokens tokens of usage.  Resident experts are always seeded;
// of the rest only the kSeedTop with the most prompt entries are (a peer-held one weighs kSeedPeerWeight, since it
// costs less to leave where it is than a CPU one).
bool seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res, int64_t n_expert, const basalt::core::PeerExperts& peer,
                            bool continuation, std::vector<float>* u_slow) {
    static const size_t fresh_top = (size_t) std::max(1, (int) basalt::core::exp_flag("seed_top", 64.0));
    static const size_t large_top = (size_t) std::max(1, (int) basalt::core::exp_flag("seed_large_top", 64.0));
    static const double large_tok = std::max(16.0, basalt::core::exp_flag("seed_large_tok", 64.0));
    static const double slow_tok = std::max(0.0, basalt::core::exp_flag("seed_slow_tok", 0.0));
    static const float cont_keep = (float) std::clamp(basalt::core::exp_flag("seed_cont_keep", 0.75), 0.0, 1.0);
    static const double shift_th = basalt::core::exp_flag("seed_shift_th", 1.0); // >=1.0 disables shift override
    if (tokens <= 0 || usage.empty() || hist.size() != usage.size() || host_res.size() != usage.size()) return false;
    bool shifted = false;
    if (continuation && tokens < 512 && shift_th < 1.0) {
        uint64_t tot_e = 0, miss_e = 0;
        for (size_t i = 0; i < hist.size(); ++i) {
            if (hist[i] == 0) continue;
            tot_e += hist[i];
            if (host_res[i] < 0) miss_e += hist[i];
        }
        if (tot_e > 0 && (double) miss_e / (double) tot_e >= shift_th) shifted = true;
    }
    const bool large_prompt = tokens >= 512;
    const bool short_cont = continuation && !large_prompt && !shifted;
    const double seed_tokens = large_prompt ? large_tok
                             : shifted      ? std::min(64.0, (double) tokens)
                             : short_cont   ? std::min(64.0, (double) tokens * 0.25)
                                            : 64.0;
    const float seed_keep = short_cont ? cont_keep : (shifted ? 0.50f : 0.30f);
    constexpr float kSeedPeerWeight = 0.35f;
    const size_t seed_top = large_prompt ? large_top : (short_cont ? 32u : fresh_top);
    std::vector<uint8_t> allow(hist.size(), 1);
    std::vector<std::pair<float, size_t>> rank;
    for (size_t i = 0; i < hist.size(); ++i) {
        if (hist[i] == 0 || host_res[i] >= 0) continue;
        allow[i] = 0;
        const bool on_peer = peer.valid() && peer.has((int64_t) i / n_expert, (int64_t) i % n_expert);
        rank.emplace_back((float) hist[i] * (on_peer ? kSeedPeerWeight : 1.0f), i);
    }
    const size_t k = std::min(rank.size(), seed_top);
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) k, rank.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t j = 0; j < k; ++j) allow[rank[j].second] = 1;
    const float scale = (float) (seed_tokens / (double) tokens);
    for (size_t i = 0; i < hist.size(); ++i) usage[i] = usage[i] * seed_keep + (allow[i] ? scale * (float) hist[i] : 0.0f);
    if (u_slow != nullptr && u_slow->size() == hist.size() && large_prompt && slow_tok > 0.0) {
        const float sscale = (float) (slow_tok / (double) tokens);
        for (size_t i = 0; i < hist.size(); ++i)
            if (hist[i] > 0) (*u_slow)[i] += sscale * (float) hist[i];
    }
    return shifted;
}

float QfnEngine::expert_prior(size_t i) const {
    if (prof_rank.empty() || i >= prof_rank.size()) return 0.0f;
    const float n = (float) std::max<size_t>(1, host_res.size());
    const float pr = std::clamp(1.0f - (float) prof_rank[i] / n, 0.0f, 1.0f);
    return pr * pr;
}

void QfnEngine::sync_slow_usage() {
    const size_t n = drive.d.usage.size();
    if (n == 0) return;
    if (u_slow.size() != n) u_slow.assign(n, 0.0f);
    if (u_prev.size() != n) u_prev.assign(n, 0.0f);
    static const float slow_decay = (float) std::clamp(basalt::core::exp_flag("slow_decay", 0.994), 0.5, 0.9999);
    for (size_t i = 0; i < n; ++i) {
        const float u = drive.d.usage[i];
        const float delta = u > u_prev[i] ? (u - u_prev[i]) : 0.0f;
        float s = u_slow[i] * slow_decay + delta;
        if (s < 1e-3f) s = 0.0f;
        u_slow[i] = s;
    }
}

void QfnEngine::sync_prev_after_seed() {
    u_prev = drive.d.usage;
}

float QfnEngine::expert_vict_score(size_t i) const {
    static const bool v2 = basalt::core::exp_flag("cache_v2", 0.0) != 0.0;
    const float uf = (i < drive.d.usage.size()) ? drive.d.usage[i] : 0.0f;
    if (!v2) return uf;
    static const float slow_decay = (float) std::clamp(basalt::core::exp_flag("slow_decay", 0.994), 0.5, 0.9999);
    static const float slow_w = (float) std::max(0.0, basalt::core::exp_flag("slow_w", 1.5));
    static const float prior_w = (float) std::max(0.0, basalt::core::exp_flag("prior_w", 1.5));
    const float norm = (1.0f - slow_decay) / std::max(1e-4f, 1.0f - fast_decay);
    const float us = (i < u_slow.size()) ? (u_slow[i] * norm) : 0.0f;
    return uf + slow_w * us + prior_w * expert_prior(i);
}

// The same with free places of the RAM copy instead of exchange buffers (see FileExpertSource::set_spares): each
// evicted expert's slot is copied into a free place, which becomes its home once the copies have landed.  A swap with
// no free place waits for a later round.  `released` gets the (layer, in) pairs whose places are free once the incoming
// experts are resident on the GPU.
template <class Swap, class CopyBack, class Wait>
bool resident_spare_swaps(basalt::core::FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert,
                          std::vector<Swap>& swaps, CopyBack&& copy_back, Wait&& wait,
                          std::vector<std::pair<int32_t, int32_t>>& released) {
    if (!src.complement_ready() || swaps.empty()) return true;
    const size_t rel0 = released.size();
    struct Home { int32_t layer, out; uint64_t off; };
    std::vector<Home> homes;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        uint64_t off = 0;
        uint8_t* dst = src.spare_take(s.layer, off);
        if (dst == nullptr) continue;
        if (!copy_back(s.layer, slot, dst)) {
            basalt::log::error("basalt serve", "adaptive spare copy failed at layer %d slot %d (%s)",
                               (int) s.layer, (int) slot, cudaGetErrorString(cudaPeekAtLastError()));
            (void) wait();
            src.spare_return(s.layer, off);
            for (const Home& h : homes) src.spare_return(h.layer, h.off);
            released.resize(rel0);
            return false;
        }
        homes.push_back({s.layer, s.out, off});
        released.emplace_back(s.layer, s.in);
        kept.push_back(s);
    }
    if (!homes.empty()) {
        if (!wait()) {
            basalt::log::error("basalt serve", "adaptive spare wait failed (%s)",
                               cudaGetErrorString(cudaPeekAtLastError()));
            for (const Home& h : homes) src.spare_return(h.layer, h.off);
            released.resize(rel0);
            return false;
        }
        for (size_t hi = 0; hi < homes.size(); ++hi) {
            const Home& h = homes[hi];
            if (!src.spare_land(h.layer, h.out, h.off)) {
                basalt::log::error("basalt serve", "adaptive spare land failed at layer %d expert %d",
                                   (int) h.layer, (int) h.out);
                for (size_t hj = hi; hj < homes.size(); ++hj) src.spare_return(homes[hj].layer, homes[hj].off);
                released.resize(rel0);
                return false;
            }
        }
    }
    swaps.swap(kept);
    return true;
}

// a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
void QfnEngine::res_upload(bool async_ok) {
    if (d_res != nullptr) {
        static const bool use_async = basalt::core::exp_flag("async_res_up", 1) != 0;
        const cudaStream_t vs = ver.stream();
        bool done = false;
        if (async_ok && use_async && stages.empty() && vs != nullptr && !host_res.empty()) {
            if (int32_t* pin = res_pin_ring.next(host_res.size())) {
                const size_t bytes = host_res.size() * sizeof(int32_t);
                std::memcpy(pin, host_res.data(), bytes);
                if (cudaMemcpyAsync(d_res, pin, bytes, cudaMemcpyHostToDevice, vs) == cudaSuccess)
                    done = true;
                else
                    (void) cudaGetLastError();
            }
        }
        if (!done) res_put(d_res);
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        res_put(st->d_res);
    }
}

// the peer tiers take the next most-routed CPU misses: each passes over what the primary (r0) or another tier
// holds or takes in this round; with one tier r0 is its whole view
bool QfnEngine::adapt_peers(const std::vector<int32_t>& r0, std::string& perr) {
    const int swaps_each = o.peer_adapt_swaps >= 0 ? o.peer_adapt_swaps : o.adapt_swaps;
    if (xpeers.empty()) return peer.adapt(drive.d.usage.data(), r0.data(), swaps_each, perr);
    const size_t nt = 1 + xpeers.size();
    auto tier = [&](size_t i) -> basalt::core::PeerExperts& { return i == 0 ? peer : *xpeers[i - 1]; };
    for (size_t t = 0; t < nt; ++t) {
        if (!tier(t).valid()) continue;
        std::vector<int32_t> seen = r0;
        for (size_t u = 0; u < nt; ++u) {
            if (u == t || !tier(u).valid()) continue;
            const std::vector<int32_t>& ru = tier(u).residency();
            for (size_t i = 0; i < seen.size() && i < ru.size(); ++i)
                if (ru[i] >= 0) seen[i] = 0;
            for (size_t i : tier(u).incoming())
                if (i < seen.size()) seen[i] = 0;
        }
        if (!tier(t).adapt(drive.d.usage.data(), seen.data(), swaps_each, perr)) return false;
    }
    return true;
}

void QfnEngine::apply_pending(bool wait, bool exchanges) {
    if (peer.valid()) {
        if (!wait) peer.apply_pending(wait);
        else if (peer_landing) { peer.apply_pending(true); peer_landing = false; }
        else if (peer.has_pending()) { peer.issue_pending(true); peer_landing = true; }
    }
    for (size_t q = 0; q < xpeers.size(); ++q) {
        basalt::core::PeerExperts& x = *xpeers[q];
        if (!x.valid()) continue;
        if (!wait) x.apply_pending(wait);
        else if (xlanding[q]) { x.apply_pending(true); xlanding[q] = 0; }
        else if (x.has_pending()) { x.issue_pending(true); xlanding[q] = 1; }
    }
    if (pending.empty()) return;
    if (wait) {
        if (!sync_event(adapt_ev, "adaptive tier sync")) return;
    } else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
    for (auto& st : stages)
        if (st->adapt_live) {
            if (wait) {
                if (!sync_event(st->adapt_ev, "adaptive stage sync")) return;
            } else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
        }
    for (auto& st : stages) st->adapt_live = false;
    if (exchanges) src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
    for (const auto& [i, slot] : pending) {
        host_res[(size_t) i] = slot;
        srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
    }
    for (const auto& [l, e] : pending_spare) src.spare_release(l, e);
    pending_spare.clear();
    pending.clear();
    res_upload();
    // a promoted expert is CUDA0's now: its peer slot takes the expert CUDA0 gave up (in RAM since the commit)
    for (const auto& p : promoted) {
        std::string perr;
        if (!peer.reassign(p[0], p[1], p[0], p[2], srcp->blob(p[0], p[2]), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    promoted.clear();
}

void QfnEngine::rank_swaps(std::vector<Swap>& swaps, bool across) {
    swaps.clear();
    if (across) {
        // one ranking over every layer: a layer that routes more experts than its slots hold takes the slots of
        // the least-routed experts of any layer, so the slots follow the request's layers; with every layer's
        // residents to choose from, a missing expert is a candidate at a lower count.  An expert the peer tier
        // holds ranks lower by the promotion margin, as in the per-layer rounds, and the resident it replaces
        // takes its peer slot.
        static const bool v2 = basalt::core::exp_flag("cache_v2", 0.0) != 0.0;
        static const float cand_min = (float) std::max(0.5, basalt::core::exp_flag("cand_min", 1.5));
        static const float swap_margin = (float) std::max(0.1, basalt::core::exp_flag("swap_margin", 1.5));
        static const float slow_decay = (float) std::clamp(basalt::core::exp_flag("slow_decay", 0.994), 0.5, 0.9999);
        static const float slow_w = (float) std::max(0.0, basalt::core::exp_flag("slow_w", 1.5));
        static const float cand_slow_w = (float) std::max(0.0, basalt::core::exp_flag("cand_slow_w", 0.5));
        static const float prior_w = (float) std::max(0.0, basalt::core::exp_flag("prior_w", 1.5));
        static const float cand_prior_w = (float) std::max(0.0, basalt::core::exp_flag("cand_prior_w", 0.0));
        static const float slow_admit = (float) std::max(0.0, basalt::core::exp_flag("slow_admit", 0.0));
        static const bool smart_admit = basalt::core::exp_flag("smart_admit", 0.0) != 0.0;
        const float snorm = (1.0f - slow_decay) / std::max(1e-4f, 1.0f - fast_decay);
        const float inv_n = 1.0f / (float) std::max<size_t>(1, host_res.size());
        const bool has_peer = peer.valid();
        const bool has_slow = u_slow.size() == host_res.size();
        struct Ent { float u; int32_t rank, layer, e; };
        thread_local std::vector<Ent> cand, vict;
        cand.clear();
        vict.clear();
        if (vict.capacity() < host_res.size()) vict.reserve(host_res.size());
        if (cand.capacity() < 4096) cand.reserve(4096);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const float* u = drive.d.usage.data() + l * g.n_expert;
            const int32_t* r = host_res.data() + l * g.n_expert;
            const size_t base_idx = (size_t) (l * g.n_expert);
            const int32_t* rks = prof_rank.data() + base_idx;
            const float* usl = has_slow ? (u_slow.data() + base_idx) : nullptr;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                const int32_t rk = rks[e];
                if (!v2) {
                    if (r[e] >= 0) vict.push_back({u[e], rk, (int32_t) l, e});
                    else if (u[e] >= cand_min)
                        cand.push_back({has_peer && peer.has(l, e) ? u[e] - promote_margin : u[e], rk, (int32_t) l, e});
                } else {
                    const float us_raw = usl ? usl[e] : 0.0f;
                    const float us = us_raw * snorm;
                    const float pr_lin = std::clamp(1.0f - (float) rk * inv_n, 0.0f, 1.0f);
                    const float pr = pr_lin * pr_lin;
                    if (r[e] >= 0) {
                        vict.push_back({u[e] + slow_w * us + prior_w * pr, rk, (int32_t) l, e});
                    } else {
                        const float cs_raw = u[e] + cand_slow_w * us + cand_prior_w * pr;
                        const bool ok_c = (u[e] >= cand_min) ||
                                          (slow_admit > 0.0f && us_raw >= slow_admit && u[e] >= 0.5f) ||
                                          (smart_admit && u[e] >= 0.8f && cs_raw >= cand_min);
                        if (ok_c) {
                            float cs = cs_raw;
                            if (has_peer && peer.has(l, e)) cs -= promote_margin;
                            cand.push_back({cs, rk, (int32_t) l, e});
                        }
                    }
                }
            }
        }
        if (cand.empty() || vict.empty()) return;
        auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
        const size_t nc_all = std::min(cand.size(), vict.size());
        static const int sb_lim = std::max(1, (int) basalt::core::exp_flag("sat_boost", (double) kSatBoost));
        const size_t want = (!has_peer && o.adapt_swaps > 0)
                            ? (size_t) o.adapt_swaps * (size_t) std::max(sb_lim, kSatRatio)
                            : nc_all;
        const size_t nc = std::min(nc_all, want);
        std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t) nc, cand.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u > b.u : key(a) < key(b);
        });
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [&](const Ent& a, const Ent& b) {
            return a.u != b.u ? a.u < b.u : key(a) > key(b);
        });
        swaps.reserve(nc);
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].u < vict[i].u + swap_margin) break;
            swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
        }
        return;
    }
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        float margin = promote_margin;
        if (promote_load > 0.0f && peer.valid()) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                all += u[e];
                if (r[e] < 0 && peer.has(l, e)) on += u[e];
            }
            if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            if (r[e] < 0) {
                const bool on_peer = peer.valid() && peer.has(l, e);
                if (u[e] >= 2.0f)
                    cand.emplace_back(on_peer ? u[e] - margin : u[e], e);
            }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

// Up to `room` more swaps over every layer: CPU-tier experts routed about once lately (a count from once_bar up to the
// main ranking's floor), each against a resident expert at least once_bar below it that no swap of the round takes
void QfnEngine::rank_once(std::vector<Swap>& swaps, size_t room) {
    struct Ent { float u; int32_t rank, layer, e; };
    std::vector<Ent> cand, vict;
    std::vector<uint8_t> taken(host_res.size(), 0);
    for (const Swap& s : swaps) taken[(size_t) s.lout * g.n_expert + s.out] = 1;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (r[e] >= 0) {
                if (!taken[i] && u[e] < 1.5f - once_bar) vict.push_back({u[e], prof_rank[i], (int32_t) l, e});
            } else if (u[e] >= once_bar && u[e] < 1.5f && !(peer.valid() && peer.has(l, e))) {
                cand.push_back({u[e], prof_rank[i], (int32_t) l, e});
            }
        }
    }
    const size_t nc = std::min(room, std::min(cand.size(), vict.size()));
    if (nc == 0) return;
    auto key = [](const Ent& x) { return std::make_tuple(x.rank, x.layer, x.e); };
    std::sort(cand.begin(), cand.end(), [&](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u > b.u : key(a) < key(b);
    });
    std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(), [&](const Ent& a, const Ent& b) {
        return a.u != b.u ? a.u < b.u : key(a) > key(b);
    });
    for (size_t i = 0; i < nc; ++i) {
        if (cand[i].u < vict[i].u + once_bar) break;
        swaps.push_back({cand[i].u - vict[i].u, cand[i].layer, cand[i].e, vict[i].e, vict[i].layer});
    }
}

bool QfnEngine::adapt() {
    if (!pending.empty()) return true;   // the previous swaps are still in flight
    std::vector<Swap> swaps;
    rank_swaps(swaps, false);
    if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
    std::vector<int> staged_on;   // the devices whose adapt streams hold copies back (-1: CUDA0)
    const auto copy_back = [&](int32_t layer, int32_t slot, uint8_t* dst) -> bool {
        const int stn = multi_gpu ? stage_of(layer) : 0;
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const basalt::core::OnDevice on(gs ? gs->dev : -1);
        staged_on.push_back(gs ? gs->dev : -1);
        return cudaMemcpyAsync(dst, gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot),
                               (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer),
                               cudaMemcpyDeviceToHost, gs ? gs->adapt_stream : adapt_stream) == cudaSuccess;
    };
    const auto wait_copies = [&]() -> bool {
        bool ok = true;
        for (const auto& st : stages)
            if (std::find(staged_on.begin(), staged_on.end(), st->dev) != staged_on.end()) {
                const basalt::core::OnDevice on(st->dev);
                ok = cudaStreamSynchronize(st->adapt_stream) == cudaSuccess && ok;
            }
        if (std::find(staged_on.begin(), staged_on.end(), -1) != staged_on.end())
            ok = cudaStreamSynchronize(adapt_stream) == cudaSuccess && ok;
        return ok;
    };
    if (!resident_spare_swaps(src, host_res, g.n_expert, swaps, copy_back, wait_copies, pending_spare)) return false;
    bool main_live = false;
    for (const Swap& s : swaps) {
        const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
        const int32_t slot = host_res[out];
        const uint8_t* b = srcp->blob(s.layer, s.in);
        const int stn = multi_gpu ? stage_of(s.layer) : 0;   // the swap stays in the layer's own cache
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const basalt::core::OnDevice on(gs ? gs->dev : -1);
        if (slot < 0 || b == nullptr ||
            cudaMemcpyAsync(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b,
                            (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(s.layer),
                            cudaMemcpyHostToDevice, gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) {
            basalt::log::error("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                         (int) s.layer, (int) slot, cudaGetErrorString(cudaGetLastError()));
            if (main_live || !pending.empty()) {
                const basalt::core::OnDevice on0(0);
                cudaEventRecord(adapt_ev, adapt_stream);
            }
            for (auto& st : stages)
                if (st->adapt_live) {
                    const basalt::core::OnDevice ons(st->dev);
                    cudaEventRecord(st->adapt_ev, st->adapt_stream);
                }
            return false;
        }
        if (gs) gs->adapt_live = true;
        else main_live = true;
        host_res[out] = basalt::core::kNotResident;   // evicted now: the CPU computes it meanwhile
        srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
        pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
        if (peer.valid() && peer.has(s.layer, s.in)) promoted.push_back({s.layer, s.in, s.out});
    }
    if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
    (void) main_live;
    for (auto& st : stages)
        if (st->adapt_live) {
            const basalt::core::OnDevice on(st->dev);
            cudaEventRecord(st->adapt_ev, st->adapt_stream);
        }
    // the routing counted since the start (each count adds up to 1 / (1 - --adapt-decay) over its decays: the
    // sum is proportional to the routing itself) - only with --expert-profile-save, else `heat` is empty
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    if (peer.valid()) {                   // multi-GPU: the peer tiers take the next most-routed CPU misses
        std::vector<int32_t> r0 = host_res;
        for (const auto& [i, slot] : pending) r0[(size_t) i] = slot;   // swapped into the primary already
        std::string perr;
        if (!adapt_peers(r0, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
    }
    for (float& v : drive.d.usage) v *= o.adapt_decay;
    return true;
}

void QfnEngine::xq_settle() {
    if (!xq_unsettled) return;
    (void) sync_event(adapt_ev, "adaptive settle sync");
    for (const auto& [l, e] : xq_spare_released) src.spare_release(l, e);
    xq_spare_released.clear();
    for (const auto& [l, e] : xq_released) srcp->release(l, e);
    xq_released.clear();
    res_upload();
    xq_unsettled = false;
}

// `ranked`: the round's ranking already made (rank_swaps reads nothing xq_settle changes)
bool QfnEngine::xq_round(std::vector<Swap>* ranked) {
    xq_settle();
    static const bool v2 = basalt::core::exp_flag("cache_v2", 0.0) != 0.0;
    if (v2) sync_slow_usage();
    std::vector<Swap> swaps;
    if (ranked != nullptr) swaps.swap(*ranked);
    else rank_swaps(swaps, xq_across);
    const size_t n_ranked = swaps.size();
    // the base share goes first, then the peer takes its own from the rest, then a saturated pipeline's extra
    // swaps take what the peer left: a large round never takes the peer's candidates
    const size_t base = (size_t) o.adapt_swaps;
    static const int sat_boost = std::max(1, (int) basalt::core::exp_flag("sat_boost", (double) kSatBoost));
    static const size_t once_cap = (size_t) std::max(0, (int) basalt::core::exp_flag("once_swaps", (double) kOnceSwaps));
    const size_t cap = xq_saturated ? base * (size_t) sat_boost : base;
    xq_saturated = n_ranked >= base * (size_t) kSatRatio;
    if (swaps.size() > cap) swaps.resize(cap);
    // a round with base share to spare spends it on experts routed about once lately
    if (xq_across && swaps.size() < base && once_cap > 0) rank_once(swaps, std::min(base - swaps.size(), once_cap));
    xq.clear();
    size_t n_noplace = 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    std::set<size_t> taken;   // the round's victims (only needed for exclusive P2P fallback)
    if (peer_excl)
        for (const Swap& s : swaps) taken.insert((size_t) s.lout * g.n_expert + s.out);
    auto plan = [&](Swap s) -> bool {
        // an expert only the peer holds is copied from its VRAM; it needs a RAM place for the one it replaces
        const bool p2p = peer_excl && peer.has(s.layer, s.in) && !src.has_resident(s.layer, s.in);
        if (p2p && src.has_resident(s.layer, s.out)) {
            // a lent slot's expert keeps its RAM place, which the incoming one would not have: the layer's
            // least-routed expert without one goes instead, if that is still a gain
            const float* u = drive.d.usage.data() + (size_t) s.layer * g.n_expert;
            int32_t best = -1;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                const size_t k = (size_t) s.layer * g.n_expert + e;
                if (host_res[k] < 0 || src.has_resident(s.layer, e) || taken.count(k)) continue;
                if (best < 0 || u[e] < u[best]) best = e;
            }
            if (best < 0 || u[s.in] - promote_margin < u[best] + 1.5f) return true;
            taken.insert((size_t) s.layer * g.n_expert + best);
            s.out = best;
        }
        const int32_t slot = host_res[(size_t) s.lout * g.n_expert + s.out];
        if (slot < 0) return true;
        const bool xchg = src.complement_ready() && (p2p || src.has_resident(s.layer, s.in)) &&
                          !src.has_resident(s.lout, s.out);
        uint64_t off = 0;
        if (xchg) {
            uint8_t* dst = src.spare_take(s.lout, off);
            if (dst == nullptr) { ++n_noplace; return true; }   // no free place: a later round
            if (cudaMemcpyAsync(dst, xcache.device_slot(slot), (size_t) lay.blob_bytes(s.lout),
                                cudaMemcpyDeviceToHost, adapt_stream) != cudaSuccess) {
                basalt::log::error("basalt serve", "an eviction copy failed (layer %d, slot %d): %s",
                             (int) s.lout, (int) slot, cudaGetErrorString(cudaGetLastError()));
                (void) cudaStreamSynchronize(adapt_stream);
                src.spare_return(s.lout, off);
                return false;
            }
        }
        if (p2p) peer.hold(s.layer, s.in);
        xq.push_back({s.layer, s.in, s.out, s.lout, slot, off, xchg,
                      peer.valid() && peer.has(s.layer, s.in), p2p});
        return true;
    };
    auto rollback_xq = [&]() {
        if (xq.empty()) return;
        (void) cudaStreamSynchronize(adapt_stream);
        for (const XSwap& x : xq)
            if (x.xchg) src.spare_return(x.lout, x.off);
        xq.clear();
    };
    const size_t n_base = std::min(swaps.size(), base);
    for (size_t i = 0; i < n_base; ++i)
        if (!plan(swaps[i])) { rollback_xq(); return false; }
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    std::vector<size_t> peer_takes;
    if (peer.valid()) {   // the peer tiers take the next most-routed CPU misses (not the ones moving to CUDA0)
        // r0 is CUDA0 after the round: its victims are gone, so a peer copy of one is no second copy to drop
        std::vector<int32_t> r0 = host_res;
        for (const XSwap& x : xq) {
            r0[(size_t) x.layer * g.n_expert + x.in] = x.slot;
            r0[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        std::string perr;
        if (!adapt_peers(r0, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            rollback_xq();
            return false;
        }
        if (swaps.size() > n_base) {
            peer_takes = peer.incoming();
            for (const auto& xpe : xpeers)
                if (xpe->valid())
                    for (size_t i : xpe->incoming()) peer_takes.push_back(i);
        }
        std::sort(peer_takes.begin(), peer_takes.end());
    }
    for (size_t i = n_base; i < swaps.size(); ++i) {
        if (std::binary_search(peer_takes.begin(), peer_takes.end(),
                               (size_t) swaps[i].layer * g.n_expert + swaps[i].in)) continue;
        if (!plan(swaps[i])) { rollback_xq(); return false; }
    }
    xq_swapped += (int64_t) xq.size();
    xq_noplace += (int64_t) n_noplace;
    if (!xq.empty()) {
        cudaEventRecord(adapt_ev, adapt_stream);
        xq_stage = 1;
    }
    for (float& v : drive.d.usage) {
        v *= fast_decay;
        if (v2 && v < 1e-3f) v = 0.0f;
    }
    if (v2) u_prev = drive.d.usage;
    return true;
}

// `wait`: step (3) waits for the copies even with the landed words (the batch windows, a drain)
bool QfnEngine::xq_advance(bool wait) {
    if (xq_stage == 0) return true;
    ba_join();   // the round's copies may still be queuing on the worker; this step reads and clears what they write
    if (xq_stage == 2) ver.flush_post_launch();
    const bool nowait = xq_stage == 2 && xq_words && !wait && !xq_word_failed;
    if (!nowait && !sync_event(adapt_ev, "adaptive advance sync")) return false;
    if (xq_stage == 1) {
        for (size_t i = 0; i < xq.size(); ++i) {
            const XSwap& x = xq[i];
            // a peer tier that dropped its own copy of the victim this round may have landed it in RAM first: the
            // victim is in RAM then, and the place taken for it goes back
            if (x.xchg && src.has_resident(x.lout, x.out)) src.spare_return(x.lout, x.off);
            else if (x.xchg && !src.spare_land(x.lout, x.out, x.off)) {
                basalt::log::error("basalt serve", "an evicted expert has no RAM place (layer %d, expert %d)",
                             (int) x.lout, (int) x.out);
                for (size_t j = i; j < xq.size(); ++j)
                    if (xq[j].xchg) src.spare_return(xq[j].lout, xq[j].off);
                res_upload();
                xq.clear();
                xq_stage = 0;
                return false;
            }
            host_res[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        {   // the residency uploads go ahead of the incoming copies in the copy queue
            std::string perr;
            if (!ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
            res_upload(true);
            ver.dm_fence(adapt_stream);
        }
        bool deferred = false, p2p = false;
        for (const XSwap& x : xq) {   // stream order keeps each behind its slot's eviction copy
            std::string perr;
            if (x.p2p) {
                if (!peer.copy_to(x.layer, x.in, xcache.device_slot(x.slot), adapt_stream, perr)) {
                    basalt::log::error("basalt serve", "%s", perr.c_str());
                    return false;
                }
                p2p = true;
                continue;
            }
            deferred = true;
        }
        if (p2p) cudaEventRecord(p2p_ev, adapt_stream);
        const uint32_t* pw = nullptr;   // this round's landed words and number
        // the landed words let a window use a swapped-in expert on the GPU the moment its own copy lands, which
        // rounds differently from the CPU's: off, a swap's experts are used only from the step that lands them
        constexpr bool kLandedWords = false;
        xq_words = kLandedWords && xq_pin != nullptr && ver.landed_ok();
        if (xq_words) {
            ++xq_no;
            uint32_t* w = xq_pin + (size_t) (xq_no % kXqPinRounds) * (size_t) (g.n_layers + 1);
            // a layer without an incoming RAM copy is in now (its copies out of the peer are ahead), the others
            // once their own copies are
            for (int64_t l = 0; l < g.n_layers; ++l) w[l] = xq_no;
            for (const XSwap& x : xq)
                if (!x.p2p) w[x.layer] = xq_no - 1;
            w[g.n_layers] = xq_no;
            if (cudaMemcpyAsync(ver.landed_words(), w, (size_t) g.n_layers * 4, cudaMemcpyHostToDevice, adapt_stream) !=
                cudaSuccess) {
                basalt::log::error("basalt serve", "the landed words' copy failed: %s", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            pw = w;
        }
        xq_copy_ok.assign(xq.size(), 1);
        xq_word_failed = false;
        if (deferred) {   // the RAM copies are queued once the next window is launched, and run beside it
            static const bool async_mmap = basalt::core::exp_flag("async_mmap_swap", 1) != 0;
            const bool all_pinned = std::all_of(xq.begin(), xq.end(),
                                                [&](const XSwap& x) { return x.p2p || srcp->pinned(x.layer, x.in); });
            bool use_stage = false;
            if (!all_pinned && async_mmap) {
                const auto& lay_s = basalt::kernels::cpu::expert_layout();
                size_t max_b = 0;
                for (const XSwap& x : xq)
                    if (!x.p2p && !srcp->pinned(x.layer, x.in))
                        max_b = std::max(max_b, (size_t) lay_s.blob_bytes(x.layer));
                const bool had_pin = xq_stage_buf.pin != nullptr;
                use_stage = max_b > 0 && xq_stage_buf.ensure(max_b);
                if (!had_pin && use_stage)
                    basalt::log::info("basalt serve", "adaptive swap staging: %d x %.2f MiB write-combined pinned (%.1f MiB)",
                                      MmapStage::kSlots, (double) xq_stage_buf.stride / (1u << 20),
                                      (double) (xq_stage_buf.stride * MmapStage::kSlots) / (1u << 20));
            }
            auto copies = [this, pw, use_stage] {
                if (use_stage) (void) cudaSetDevice(xq_stage_buf.dev);
                const auto& lay2 = basalt::kernels::cpu::expert_layout();
                std::vector<uint32_t> ord;   // layer order: a layer's word goes up right after its own copies
                for (uint32_t i = 0; i < (uint32_t) xq.size(); ++i)
                    if (!xq[i].p2p) ord.push_back(i);
                std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return xq[a].layer < xq[b].layer; });
                for (size_t k = 0; k < ord.size(); ++k) {
                    const uint32_t idx = ord[k];
                    const XSwap& x = xq[idx];
                    const uint8_t* b = srcp->blob(x.layer, x.in);
                    const size_t bytes = (size_t) lay2.blob_bytes(x.layer);
                    cudaError_t ce = cudaErrorInvalidValue;
                    if (b != nullptr) {
                        if (use_stage && !srcp->pinned(x.layer, x.in) && bytes <= xq_stage_buf.stride) {
                            static const bool swap_yield = basalt::core::exp_flag("swap_yield", 1) != 0;
                            const int s = (int) (xq_stage_buf.cur++ & (uint32_t) (MmapStage::kSlots - 1));
                            if (xq_stage_buf.used[s]) (void) cudaEventSynchronize(xq_stage_buf.ev[s]);
                            uint8_t* dst_pin = xq_stage_buf.pin + (size_t) s * xq_stage_buf.stride;
                            if (swap_yield) {
                                constexpr size_t kChunk = 65536;
                                for (size_t off = 0; off < bytes; off += kChunk) {
                                    while (pool.compute_busy()) basalt::platform::cpu_relax();
                                    std::memcpy(dst_pin + off, b + off, std::min(kChunk, bytes - off));
                                }
                            } else {
                                std::memcpy(dst_pin, b, bytes);
                            }
                            ce = cudaMemcpyAsync(xcache.device_slot(x.slot), dst_pin, bytes,
                                                 cudaMemcpyHostToDevice, adapt_stream);
                            if (ce == cudaSuccess) {
                                (void) cudaEventRecord(xq_stage_buf.ev[s], adapt_stream);
                                xq_stage_buf.used[s] = true;
                            }
                        } else {
                            ce = cudaMemcpyAsync(xcache.device_slot(x.slot), b, bytes,
                                                 cudaMemcpyHostToDevice, adapt_stream);
                        }
                    }
                    if (ce != cudaSuccess) {
                        xq_copy_ok[idx] = 0;
                        basalt::log::warn("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                                     (int) x.layer, (int) x.slot, cudaGetErrorString(cudaGetLastError()));
                    }
                    if (pw != nullptr && (k + 1 == ord.size() || xq[ord[k + 1]].layer != x.layer) &&
                        cudaMemcpyAsync(ver.landed_words() + x.layer, pw + g.n_layers, 4, cudaMemcpyHostToDevice,
                                        adapt_stream) != cudaSuccess) {
                        xq_word_failed = true;
                        basalt::log::warn("basalt serve", "the landed word's copy failed (layer %d): %s", (int) x.layer,
                                     cudaGetErrorString(cudaGetLastError()));
                    }
                }
                cudaEventRecord(adapt_ev, adapt_stream);
                (void) cudaStreamQuery(adapt_stream);
            };
            // Pinned copies (and write-combined staged mmap copies) run on ba_thr beside the next verify window.
            if (all_pinned || use_stage)
                ver.set_post_launch(std::move(copies));
            else
                copies();
        } else {
            cudaEventRecord(adapt_ev, adapt_stream);
            (void) cudaStreamQuery(adapt_stream);
        }
        xq_stage = 2;
        return true;
    }
    // with the landed words the incoming experts are resident from the next window on while their copies land:
    // its gate/up launches wait for them, and what needs them done waits in xq_settle
    if (nowait && std::any_of(xq.begin(), xq.end(), [](const XSwap& x) { return x.p2p; }))
        if (!sync_event(p2p_ev, "adaptive p2p sync")) return false;   // a promotion's peer slot is refilled below
    for (size_t i = 0; i < xq.size(); ++i) {
        const XSwap& x = xq[i];
        const bool ok = i >= xq_copy_ok.size() || xq_copy_ok[i] != 0;
        if (!ok) continue;
        host_res[(size_t) x.layer * g.n_expert + x.in] = x.slot;
        if (x.xchg && !x.p2p) {
            if (nowait) xq_spare_released.emplace_back(x.layer, x.in);
            else src.spare_release(x.layer, x.in);
        }
        if (nowait) xq_released.emplace_back(x.layer, x.in);
        else srcp->release(x.layer, x.in);
    }
    if (nowait) {
        std::string perr;
        if (!ver.landed_need(xq_no, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
        xq_unsettled = true;
    } else {
        res_upload(true);
    }
    for (size_t i = 0; i < xq.size(); ++i) {   // a promoted expert's peer slot takes the one CUDA0 gave up, from any layer
        const XSwap& x = xq[i];
        if (!x.promo || (i < xq_copy_ok.size() && xq_copy_ok[i] == 0)) continue;
        std::string perr;
        if (!peer.reassign(x.layer, x.in, x.lout, x.out, srcp->blob(x.lout, x.out), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    xq.clear();
    xq_copy_ok.clear();
    xq_word_failed = false;
    xq_stage = 0;
    return true;
}

bool QfnEngine::xq_drain() {
    const bool had = xq_stage != 0;
    while (xq_stage != 0)
        if (!xq_advance(true)) return false;
    xq_settle();
    if (had && stages.empty() && ver.stream() != nullptr)
        (void) cudaStreamSynchronize(ver.stream());
    return true;
}

int QfnEngine::init_tiers() {
    all_experts_resident = !host_res.empty() &&
        std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
    if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident) {
        drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        u_slow.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        u_prev.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
    }

    if (!o.expert_profile_save.empty() && !all_experts_resident) {
        if (drive.d.usage.empty() || host_res.empty())
            basalt::log::warn("basalt serve", "--expert-profile-save needs the adaptive tier (--adapt-every and "
                                 "--adapt-swaps above 0) and an expert profile: nothing will be saved");
        else
            heat.assign(drive.d.usage.size(), 0.0);
    }
    profile_saved_at = Clock::now();
    adapt_stream = nullptr;
    if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill stream");
        return 1;
    }

    adapt_ev = nullptr;
    if (cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill event");
        return 1;
    }

    // the peer's swaps land a window after their copies are queued, so no window waits for a copy
    peer_landing = false;
    xlanding = std::vector<uint8_t>(xpeers.size(), 0);

    // the profile's rank of each pair: of equally routed experts the better-ranked one comes in and the worse-ranked
    // one leaves first
    prof_rank = std::vector<int32_t>((size_t) (g.n_layers * g.n_expert), (int32_t) profile.size());
    for (size_t i = 0; i < profile.size(); ++i) {
        const int64_t pl = profile[i].first, pe = profile[i].second;
        if (pl >= 0 && pl < g.n_layers && pe >= 0 && pe < g.n_expert && prof_rank[(size_t) (pl * g.n_expert + pe)] == (int32_t) profile.size())
            prof_rank[(size_t) (pl * g.n_expert + pe)] = (int32_t) i;
    }

    // The resident RAM mode on one GPU, with or without the peer: a round's swaps move in three steps at window
    // boundaries, with no host copy and no blocking copy on the decode path.  (1) The evicted experts' slots are
    // copied by DMA into free places of the RAM copy (they stay resident meanwhile).  (2) Those places become
    // theirs, the CPU computes them, and the incoming experts are copied into the slots.  (3) The incoming experts
    // are resident and their RAM places free.  Step (2) waits for the eviction copies; at step (3) the next
    // window's gate/up launches wait for their own layer's incoming copies (the landed words below), so the loop
    // does not, and where an expert runs depends only on the window count, as with the plain rounds.
    adapt_fast = !multi_gpu;
    // Its rounds come every --adapt-every windows, so the counts decay less per round than the plain default
    // (--adapt-decay when given, else 0.85): the routing counts stay large enough for the thresholds and the peer
    // margin.
    fast_decay = o.adapt_decay_set ? o.adapt_decay : 0.85f;   // PROBE adapt sets it

    peer_excl = o.peer_exclusive && peer.valid() && src.complement_ready();
    // the rounds rank over all layers when at most one peer tier holds experts (not exclusively) and every layer's
    // blobs are one size (a slot then takes any layer's expert)
    xq_across = xpeers.empty() && !peer_excl;
    for (int64_t l = 1; xq_across && l < g.n_layers; ++l)
        xq_across = basalt::kernels::cpu::expert_layout().blob_bytes(l) == basalt::kernels::cpu::expert_layout().blob_bytes(0);

    xq_stage = 0;   // 0 idle, 1 evictions copying to RAM, 2 incoming experts copying to their slots
    xq_saturated = false;   // the last round had at least kSatRatio times --adapt-swaps misses to swap
    xq_swapped = 0;
    xq_noplace = 0;

    xq_no = 0;
    xq_words = false;   // the round in flight writes the landed words
    xq_pin = nullptr;
    if (ver.landed_words() != nullptr &&
        cudaHostAlloc((void**) &xq_pin, (size_t) kXqPinRounds * (size_t) (g.n_layers + 1) * 4, cudaHostAllocPortable) !=
            cudaSuccess) {
        cudaGetLastError();
        xq_pin = nullptr;
    }
    p2p_ev = nullptr;   // the copies out of the peer's slots, which a promotion's reassign refills
    if (cudaEventCreateWithFlags(&p2p_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the peer refill event");
        return 1;
    }
    // a round made resident before its copies were done: the bookkeeping that waits for them (the next round or
    // a drain), and the RAM pages of its experts
    xq_unsettled = false;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
