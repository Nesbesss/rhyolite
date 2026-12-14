// tests/models/qwen4exp/dense_i8_test.cpp - which card holds each int8 projection (meta.dense_i8) and where in its block:
// a layer's tensors go to the card that runs the layer, those outside every layer to CUDA0, and the cards' blocks
// partition the whole (host only, no pack file).
#include "models/qwen4exp/load/dense_i8.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

// --exp dense_nvfp4: which tensors plan_f4 places as 4-bit row-scaled super-blocks, and what the blocks then take
static void f4_plans() {
    check(DenseI8::f4_class("blk.0.attn_gate.weight") == 1 && DenseI8::f4_class("blk.7.attn_q.weight") == 1 &&
              DenseI8::f4_class("blk.1.attn_qkv.weight") == 2 && DenseI8::f4_class("blk.1.ffn_gate_shexp.weight") == 2 &&
              DenseI8::f4_class("blk.1.ffn_up_shexp.weight") == 2 && DenseI8::f4_class("blk.1.ssm_out.weight") == 3 &&
              DenseI8::f4_class("blk.1.attn_output.weight") == 3 && DenseI8::f4_class("blk.1.ffn_down_shexp.weight") == 3 &&
              DenseI8::f4_class("blk.12.attn_k.weight") == 4 && DenseI8::f4_class("blk.12.attn_v.weight") == 4,
          "f4: the four classes of projection");
    check(DenseI8::f4_class("blk.1.indexer.q_proj.weight") == 0 && DenseI8::f4_class("blk.1.indexer.k_proj.weight") == 0 &&
              DenseI8::f4_class("blk.1.hc_attn_down.weight") == 0 && DenseI8::f4_class("output_hc_down.weight") == 0 &&
              DenseI8::f4_class("mtp.attn_q.weight") == 0 && DenseI8::f4_class("blk.1.attn_q_norm.weight") == 0 &&
              DenseI8::f4_class("blk.1.ffn_gate_inp.weight") == 0 && DenseI8::f4_class("blk.1.attn_q.bias") == 0 &&
              DenseI8::f4_class("blk.3.weight") == 0 && DenseI8::f4_class("blk.1.ffn_gate.weight") == 0,
          "f4: never the indexer's, the hyper-connections', the drafter's or anything else");

    // six layers of one of each class's tensors (the shared expert's down 640 wide: no 4-bit form), and the rest
    struct Row { const char* name; uint64_t in, out; int cls; };
    const Row rows[] = {{"attn_gate", 512, 256, 1},       {"attn_q", 1024, 512, 1},         {"attn_qkv", 512, 768, 2},
                        {"ffn_gate_shexp", 512, 128, 2},  {"ffn_up_shexp", 512, 128, 2},    {"ssm_out", 1536, 512, 3},
                        {"attn_output", 1536, 512, 3},    {"ffn_down_shexp", 640, 512, 3},  {"attn_k", 512, 256, 4},
                        {"attn_v", 512, 256, 4},          {"indexer.q_proj", 512, 512, 0},  {"hc_attn_down", 512, 128, 0}};
    constexpr int64_t kLayers = 6;
    std::string text = R"({"section": "dense_i8", "tensors": {)";
    std::set<std::string> index;
    std::map<std::string, const Row*> row_of;
    uint64_t off = 0;
    for (int64_t l = 0; l < kLayers; ++l)
        for (const Row& r : rows) {
            const std::string name = "blk." + std::to_string(l) + "." + r.name + ".weight";
            row_of[name] = &r;
            text += (index.empty() ? "\"" : ", \"") + name + "\": {\"offset\": " + std::to_string(off) + ", \"scales_offset\": " +
                    std::to_string(off + r.in * r.out) + ", \"in\": " + std::to_string(r.in) + ", \"out\": " +
                    std::to_string(r.out) + "}";
            off += r.in * r.out + r.out * 4;
            index.insert(name);
        }
    text += ", \"output_hc_down.weight\": {\"offset\": 0, \"scales_offset\": 0, \"in\": 512, \"out\": 128}}}";
    index.insert("output_hc_down.weight");
    core::Json meta;
    std::string err;
    DenseI8 d;
    check(core::parse_json(text.c_str(), text.size(), meta, err) && d.open(&meta, index, err) &&
              d.tensors().size() == index.size(),
          "f4: the record opens");
    const auto i8_bytes = [](uint64_t in, uint64_t out) { return (in * out + 255) / 256 * 256 + (out * 4 + 255) / 256 * 256; };
    const auto f4_bytes = [](uint64_t in, uint64_t out) {
        return (uint64_t) basalt::kernels::f4row_codes_bytes((int64_t) in, (int64_t) out) + (out * 4 + 255) / 256 * 256;
    };
    const uint64_t all_i8 = d.bytes(0, kLayers, true);
    check(d.plan_f4(0, 2, kLayers, 1) == 0 && d.bytes(0, kLayers, true) == all_i8 && d.f4_plan().tensors == 0,
          "f4: tier 0 places every tensor as int8 rows");

    for (int tier = 1; tier <= 3; ++tier)
        for (const int skip : {0, 1, 2})
            for (const int cb : {0, 1}) {
                const size_t n = d.plan_f4(tier, skip, kLayers, cb, 5);
                size_t want_n = 0;
                uint64_t want_i8 = 0, want_f4 = 0, want_total = 0, max_codes = 0;
                bool fmts = true;
                for (const DenseI8::Tensor& t : d.tensors()) {
                    const auto at = row_of.find(t.name);
                    const Row* r = at == row_of.end() ? nullptr : at->second;
                    const bool conv = r != nullptr && r->cls >= 1 && r->cls <= tier + 1 && t.layer >= skip &&
                                      t.layer < kLayers - skip && r->in % 512 == 0;
                    fmts = fmts && t.fmt == (conv ? (cb == 0 ? basalt::kernels::kNativeF4Row : basalt::kernels::kNativeF4RowNL)
                                                  : basalt::kernels::kNativeI8Row);
                    if (conv) {
                        ++want_n;
                        want_i8 += i8_bytes(t.in, t.out);
                        want_f4 += f4_bytes(t.in, t.out);
                        max_codes = std::max(max_codes, t.in * t.out);
                    }
                    want_total += conv ? f4_bytes(t.in, t.out) : i8_bytes(t.in, t.out);
                    fmts = fmts && t.bytes() == (conv ? f4_bytes(t.in, t.out) : i8_bytes(t.in, t.out));
                }
                const DenseI8::F4Plan& p = d.f4_plan();
                char what[128];
                std::snprintf(what, sizeof what, "f4: tier %d, %d edge layers, codebook %d: its tensors, formats and bytes", tier,
                              skip, cb);
                check(n == want_n && p.tensors == want_n && fmts && p.i8_bytes == want_i8 && p.f4_bytes == want_f4 &&
                          p.max_codes == max_codes && p.tier == tier && p.skip_edges == skip && p.cb == cb && p.search == 5 &&
                          d.bytes(0, kLayers, true) == want_total && all_i8 - want_total == want_i8 - want_f4,
                      what);
            }
    // the exact counts: per layer 2 (A) + 3 (B) at tier 1, + 2 more (C; the 640-wide down is not) at 2, + 2 (D) at 3
    check(d.plan_f4(1, 2, kLayers, 1) == 2 * 5 && d.plan_f4(2, 2, kLayers, 1) == 2 * 7 && d.plan_f4(3, 2, kLayers, 1) == 2 * 9 &&
              d.plan_f4(3, 0, kLayers, 1) == 6 * 9 && d.plan_f4(3, 3, kLayers, 1) == 0,
          "f4: 5, 7 and 9 tensors a layer; the first and last skip_edges layers keep their rows");
    {   // tier 3 over layers 2-3, in MiB: what the block saves
        d.plan_f4(3, 2, kLayers, 1);
        uint64_t saved = 0;
        for (const Row& r : rows)
            if (r.cls >= 1 && r.in % 512 == 0) saved += 2 * (i8_bytes(r.in, r.out) - f4_bytes(r.in, r.out));
        check(all_i8 - d.bytes(0, kLayers, true) == saved && d.f4_plan().i8_bytes - d.f4_plan().f4_bytes == saved &&
                  d.f4_plan().max_codes == 1536 * 512 && d.f4_plan().max_in == 1536,
              "f4: the block shrinks by exactly what the 4-bit form saves");
    }
    {   // the blocks still lie back to back, 256-aligned, and partition the whole
        bool packed = true;
        uint64_t at = 0;
        for (const DenseI8::Placed& x : d.place_plan(0, kLayers, true)) {
            packed = packed && x.at == at && x.at % DenseI8::kAlign == 0 && x.t->codes_bytes() % DenseI8::kAlign == 0;
            at += x.t->bytes();
        }
        check(packed && at == d.bytes(0, kLayers, true) && d.bytes(0, 3, true) + d.bytes(3, kLayers, false) == at,
              "f4: the blocks stay packed and 256-aligned");
    }
    check(d.plan_f4(0, 2, kLayers, 1) == 0 && d.bytes(0, kLayers, true) == all_i8, "f4: planning again from tier 0 undoes it");

    // the --exp gates
    auto& exp = core::diagnostics().exp;
    DenseI8::F4Flags f;
    exp.clear();
    check(DenseI8::f4_flags(f).empty() && f.tier == 0 && f.skip_edges == 2 && f.cb == 1 && f.search == 3,
          "f4 gates: off by default, 2 edge layers, IQ4_NL, radius 3");
    exp["dense_nvfp4"] = 2;
    exp["dense_nvfp4_cb"] = 0;
    exp["dense_nvfp4_skip_edges"] = 0;
    exp["dense_nvfp4_search"] = 6;
    check(DenseI8::f4_flags(f).empty() && f.tier == 2 && f.skip_edges == 0 && f.cb == 0 && f.search == 6, "f4 gates: as given");
    bool refused = true;
    for (const auto& [k, v] : std::vector<std::pair<const char*, double>>{
             {"dense_nvfp4", 4}, {"dense_nvfp4", 1.5}, {"dense_nvfp4", -1}, {"dense_nvfp4_cb", 2}, {"dense_nvfp4_search", 17},
             {"dense_nvfp4_skip_edges", -1}}) {
        exp.clear();
        exp[k] = v;
        refused = refused && DenseI8::f4_flags(f).find(k) != std::string::npos;
    }
    exp.clear();
    check(refused, "f4 gates: a value out of range is refused by name");
}

int main() {
    // four layers' tensors (one 256 x 384 with its 384 scales, one 128 x 128), one outside every layer, one the draft
    // layer's (not in the dense index)
    const char* text = R"({"section": "dense_i8", "tensors": {
        "blk.0.attn_qkv.weight": {"offset": 0, "scales_offset": 98304, "in": 256, "out": 384},
        "blk.0.ssm_out.weight": {"offset": 99840, "scales_offset": 116224, "in": 128, "out": 128},
        "blk.1.attn_qkv.weight": {"offset": 116736, "scales_offset": 215040, "in": 256, "out": 384},
        "blk.2.attn_qkv.weight": {"offset": 216576, "scales_offset": 314880, "in": 256, "out": 384},
        "blk.3.attn_qkv.weight": {"offset": 316416, "scales_offset": 414720, "in": 256, "out": 384},
        "blk.12.ffn_up_shexp.weight": {"offset": 416256, "scales_offset": 432640, "in": 128, "out": 128},
        "output_hc_down.weight": {"offset": 433152, "scales_offset": 449536, "in": 128, "out": 128},
        "mtp.fc_hidden.weight": {"offset": 450048, "scales_offset": 466432, "in": 128, "out": 128}}})";
    core::Json meta;
    std::string err;
    check(core::parse_json(text, std::strlen(text), meta, err), "the record parses");
    const std::set<std::string> index = {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.1.attn_qkv.weight",
                                         "blk.2.attn_qkv.weight", "blk.3.attn_qkv.weight", "blk.12.ffn_up_shexp.weight",
                                         "output_hc_down.weight"};
    DenseI8 d;
    check(d.open(&meta, index, err), "opens");
    check(d.tensors().size() == 7, "the draft layer's tensor is left to the drafter");
    check(d.section() == "dense_i8", "names its section");

    check(DenseI8::layer_of("blk.12.ffn_up_shexp.weight") == 12 && DenseI8::layer_of("blk.0.attn_qkv.weight") == 0,
          "a tensor's layer is its blk.N");
    check(DenseI8::layer_of("output_hc_down.weight") == -1 && DenseI8::layer_of("blk.x.weight") == -1 &&
              DenseI8::layer_of("blk.3") == -1,
          "anything else is outside every layer");

    const uint64_t big = 256 * 384 + 1536, small = 128 * 128 + 512;   // codes then scales, each to 256 bytes
    std::vector<uint64_t> per;
    uint64_t outside = 0;
    d.bytes_by_layer(16, per, outside);
    check(per.size() == 16 && per[0] == big + small && per[1] == big && per[3] == big && per[12] == small &&
              per[4] == 0 && outside == small,
          "bytes by layer and outside every layer");

    // a split at layer 2: CUDA0 runs [0, 2) and holds what is outside, the stage runs [2, 16)
    const uint64_t b0 = d.bytes(0, 2, true), b1 = d.bytes(2, 16, false);
    check(b0 == big + small + big + small, "CUDA0's block: its layers and the tensor outside them");
    check(b1 == big + big + small, "the stage's block: its layers only");
    check(b0 + b1 == d.bytes(0, 16, true), "the two blocks partition the whole");
    check(d.bytes(2, 2, false) == 0 && d.place_plan(2, 2, false).empty(), "an empty range holds nothing");

    const auto p0 = d.place_plan(0, 2, true), p1 = d.place_plan(2, 16, false);
    std::set<std::string> seen;
    bool packed = true, aligned = true, owned = true;
    for (const auto* p : {&p0, &p1}) {
        uint64_t at = 0;
        for (const DenseI8::Placed& x : *p) {
            packed = packed && x.at == at;
            aligned = aligned && x.at % DenseI8::kAlign == 0 && x.t->codes_bytes() % DenseI8::kAlign == 0;
            at += x.t->bytes();
            seen.insert(x.t->name);
            owned = owned && (p == &p0 ? x.t->layer < 2 : x.t->layer >= 2);
        }
        packed = packed && at == (p == &p0 ? b0 : b1);
    }
    check(packed, "each block's tensors lie back to back and fill it");
    check(aligned, "codes and scales start at 256-byte offsets");
    check(owned, "each tensor sits on the card that runs its layer (CUDA0 the one outside)");
    check(seen == index, "every tensor of the index is placed once");
    check(p1.size() == 3 && p1[0].t->name == "blk.12.ffn_up_shexp.weight" && p1[1].t->name == "blk.2.attn_qkv.weight" &&
              p1[1].at == small && p1[2].at == small + big,
          "the stage's block in the record's name order");

    // three cards: [0, 1), [1, 3), [3, 16)
    check(d.bytes(0, 1, true) + d.bytes(1, 3, false) + d.bytes(3, 16, false) == d.bytes(0, 16, true),
          "three cards' blocks partition the whole");

    DenseI8 e;
    check(e.open(nullptr, index, err) && e.empty() && e.bytes(0, 16, true) == 0, "a pack without dense_i8: nothing");
    const char* bad = R"({"section": "dense_i8", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384}}})";
    core::Json bm;
    check(core::parse_json(bad, std::strlen(bad), bm, err), "the bad record parses");
    err.clear();
    check(!e.open(&bm, index, err) && err.find("scales_offset") != std::string::npos, "a tensor without its scales is refused");

    f4_plans();

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
