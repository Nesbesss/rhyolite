# Rhyolite

**100% bit-exact Qwen4-35B-A3B inference engine & tuning kit for NVIDIA RTX 50-series (Blackwell, `sm_120`).**

Rhyolite is a specialized fork of [Basalt](https://github.com/jesdga95/basalt) (MIT License, Copyright © 2026 Jesús Gulfo) engineered specifically to maximize **single-card `Qwen4-35B-A3B` NVFP4** throughput on 16 GB+ Blackwell desktop GPUs — while preserving **100% lossless target verification** (zero lossy routing or drafting flags), a **~5.0–5.4 GiB** non-reclaimable process RAM footprint, `>= 1 GiB` free VRAM for desktop/Wayland compositors, and **256K context (`--kv int8`)**.

> **Zero weight changes:** Rhyolite uses unmodified `.basalt` packs (such as the official [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) NVFP4 pack or compatible compact abliterated builds). Every layout and drafter optimization happens automatically in VRAM at load time (`~4.6 ms`).

---

## Measured Speeds (RTX 5060 Ti 16 GB, 100% Exact)

Test rig: **RTX 5060 Ti 16 GB** (PCIe 4.0 x8, `+350 MHz` core / `+6000` NVML GDDR7 [`16,801 MHz` / `33.6 Gbps`], `198 W`), **Ryzen 5 5600** (6c/12t), **32 GB DDR4-3200**, **Lexar NQ790 1 TB** NVMe, `262,144` max context, `--kv int8`, `--mmap-experts`, `~5.0–5.4 GiB` process RSS (`RssAnon + RssShmem`), `1,068–1,364 MiB` free VRAM.

| Workload | Stock Basalt `v0.7.0` | Rhyolite (stock clocks) | **Rhyolite + Tuning Kit** |
|---|---:|---:|---:|
| **Peak repetitive / counting** (`dl = 7.8`, 400 tok) | — | — | **`584.9` eng / `564.0` wall t/s** (`564.8` sampled `K=20`) |
| **Reasoning (`think`, greedy)** | — | `325.7` med / `337.9` pk | **`375.7` med / `400.8` pk t/s** |
| **Cold warmup coding** | — | — | **`345.0` t/s** (`15 s` load) |
| **Coding (`code`, greedy)** | — | `225.8` med / `237.1` pk | **`277.9` med / `283.1` pk t/s** |
| **Prose (`write_g`, greedy)** | — | `140.8` med / `153.7` pk | **`180.0` med / `180.5` pk t/s** |
| **Prose (`write_s`, sampled `K=20`)** | — | `136.5` med / `139.0` pk | **`164.9` med / `170.7` pk t/s** |
| **Multi-domain 12-turn (`cache_bench`)** | — | — | **`264.4` norm@dl3.5** (`12.79 ms/win`, **`95.40%` exact hit**) |
| **Real multi-turn agentic (`pi`, 27 calls / 15.7K tok)** | `164` med | `221` ov / `231` med | **`257.8` ov / `245.9` med** (peak **`335.9` t/s** over 5.7K tok, **`+57%`** vs stock) |
| **64K–65.5K long session (6 turns)** | — | `169–176` t/s (`8.4 s` pp) | **`211.0` ov / `306.2` pk t/s**, **`8,576–9,200` t/s** 64K prefill (`7.0–7.5 s`) |

### Verified 100% Exact Quality
- **Output head parity (`tests/rhyolite/test_i8_vhead.cpp`, full `248,320 × 2,048` vocab):** **0 ULP bitwise identical** across `T = 1..8` and `keep ∈ {0, 1, 20, 64}`, `0` unsound bounds (`-24%` to `-28%` head latency).
- **Official BF16 smoke quality gate (82 convs / 44,413 positions, `+350/+6000` OC):** **`94.38%` top-1**, **`KLD 0.0606`** vs stock `v0.7.0` `94.31%` / `0.0617` (`0` rows outside top-K, `0` Xid, `0` ECC/NVMe errors).
- **Published `NVFP4` pack vs unquantized BF16 (417 convs / 205K rows):** `97.8%` reasoning, `97.6%` code, `96.6%` tools, `94.5%` long context, `93.7%` overall.

Full progression and micro-benchmarks: see [BENCHMARKS.md](BENCHMARKS.md).

---

## Key Engine Optimizations

All target-model changes are **100% exact** (all draft-only optimizations are verified by the exact target model):

1. **Bit-exact two-stage `hi6+lo2` split-plane output head (`i8_vhead=1`)** — [`i8_vhead.hpp`](include/basalt/models/qwen4exp/kernels/i8_vhead.hpp), [`dense_w8a8.cu`](src/models/qwen4exp/kernels/dense_w8a8.cu)
   - Repacks `head_i8` in VRAM at startup (`4.6 ms`, `+0.95 MiB` total) into contiguous `hi6` (`363.8 MiB`) and `low` (`121.2 MiB`) planes plus per-row exact residual L2 norms (`0.95 MiB`), preventing L2 hardware prefetcher leaks into `low`.
   - Stage 1 screens via pure integer `__dp4a` with a provable `min(res_l2 * x_l2, 1.5 * x_l1)` Cauchy-Schwarz/L1 interval bound and per-warp histogram thresholds (`864+` distinct rows). Stage 2 rescores only surviving candidates (`~0.004%` at `K=1`, `~0.24%` at `K=20`) using the exact `i8_gemm` epilogue (`__fmul_rn`).
   - Cuts verify head latency **`1.019 → 0.740 ms`** (`-27.4%` at `T=1`, `-25.8%` at `T=4, K=20`, `-24.6%` at `T=8`).
2. **Faster draft-only `head_topk::run_i8p` (`dflash_head_hi6=1`)** — [`head_topk.cu`](src/kernels/cuda/head_topk.cu)
   - Pure `__dp4a` warp-per-row kernel reading the contiguous `hi6` plane (`-25%` bytes on the `40,282 + 1,024` draft vocabulary), cutting `head_topk` **`0.211 → 0.152 ms` (`-28.1%`)**.
3. **DFlash 2 drafter overhaul** — [`dflash2.cpp`](src/models/qwen4exp/decode/dflash2.cpp), [`dense_ops.cu`](src/kernels/cuda/dense_ops.cu), [`gqa_attn.cu`](src/kernels/cuda/gqa_attn.cu)
   - Solo **CUDA graph capture** (`dflash_graph=1`, 87 nodes) + **NVFP4 compact load** (`dflash_nvfp4=1`, `-122.5 MiB` VRAM) + **fused SwiGLU** (`dflash_swiglu=1`, `92 → 87` nodes).
   - **Mapped host codebooks** (`dflash_cb_host=1`, `-242.5 MiB` VRAM -> `+~195` extra GPU expert slots!) paired with a **`40.3 MiB` hot VRAM cache** (`dflash_cb_hot=1`) for the `40,282` listed draft tokens, eliminating PCIe stalls in `cand_path` (`0.416 ms → ~0.02 ms`).
4. **`cache_v2` adaptive MoE tiering & zero-stall swap pipeline** — [`tiers.cpp`](src/models/qwen4exp/serve/tiers.cpp), [`kv.cpp`](src/models/qwen4exp/serve/kv.cpp), [`batch.cpp`](src/models/qwen4exp/serve/batch.cpp), [`qfn_engine.hpp`](src/models/qwen4exp/serve/qfn_engine.hpp)
   - Dual-timescale W-TinyLFU (`u_slow` + smooth quadratic `prof_rank` prior + `smart_admit` 2-hit filter for cold unknowns) + continuous pipelined micro-batch swaps (`--adapt-every 1 --adapt-swaps 20`, fits inside the 64-slot WC pinned staging ring with zero wraparound stall) + `pipe_swap=1` + `nonblock_swap=1` + zero-alloc `partial_sort`.
   - **Async WC pinned residency upload ring** (`async_res_up=1`) removing synchronous `cudaStreamSynchronize` stalls (`ba_adapt 0.21–0.41 ms → ~0.02 ms`).
   - **Elastic KV D2D tail-expert rescue** (`kv_rescue=1`): pure GPU D2D copy rescuing 360–500 hot experts out of tail slots in `~2.7–3.7 ms` before elastic KV growth at 64K context.
   - Controlled 12-turn hit rate rose **`92.88% → 95.40%`** (`-36.6%` fewer CPU misses), `safe_profile_min_win=2000` prevents short sessions from corrupting learned profiles.
5. **Verify pipeline & Zen 3 AVX2 CPU miss pool** — [`execution.cpp`](src/models/qwen4exp/decode/verify/execution.cpp), [`cpu_warm.cpp`](src/models/qwen4exp/decode/verify/cpu_warm.cpp), [`nvfp4_avx2_rows.inc`](src/kernels/cpu/nvfp4_avx2_rows.inc)
   - Async early PLE gather (`ple_async=1`) + draft PLE prefetch (`dflash_ple_pf=1`), `head_pf=24` L2 prefetch of the contiguous `hi6` plane, `mincore`-guarded L3 warming (`warm_mmap=3`), and cached unpacked `Q8_0` token blocks + parallel `abs` shuffle & prefetch in the AVX2 NVFP4 CPU kernel (`42.2 GB/s` on DDR4-3200).
6. **Upstream `hc_fp8_mix` backport** (`1a2f6c9`) — [`hc_fp8_mix.cu`](src/models/qwen4exp/kernels/hc_fp8_mix.cu).

---

## Requirements

- **GPU:** NVIDIA RTX 50-series (**Blackwell, `sm_120`**) — e.g. RTX 5060 Ti 16 GB, RTX 5070 / 5070 Ti, RTX 5080, RTX 5090. *(NVFP4 kernels require compute capability 12.0.)*
- **OS & Toolchain:** Linux x86-64 (AVX2), CUDA 13+, CMake 3.24+, Ninja, GCC 13+, Python 3.12+.
- **RAM:** 16–32 GB system RAM (`~5.0–5.4 GiB` non-reclaimable RSS in default `--mmap-experts` mode; spare RAM caches spilled experts automatically).
- **Storage:** Fast NVMe SSD (`~35 GB` per `.basalt` pack).

---

## Quick Start

### 1. Build
```bash
git clone https://github.com/Nesbesss/rhyolite.git
cd rhyolite
./kit/build.sh
```
*(Builds `bin/basalt` and links `bin/rhyolite -> basalt` for `sm_120` with `-mtune=native`.)*

### 2. Download `Qwen4-35B-A3B` NVFP4 pack
```bash
mkdir -p models
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

### 3. Serve with full validated Rhyolite flags
```bash
./kit/rhyolite-serve.sh --model models/Qwen4-35B-A3B-NVFP4.basalt
```
The OpenAI- and Anthropic-compatible API listens on `http://127.0.0.1:8080`.
- First run automatically seeds `profiles/learned.prof` from [`profiles/qwen4-35b-a3b-rtx5060ti.prof`](profiles/qwen4-35b-a3b-rtx5060ti.prof).
- Pass `--ram-mode max` to lock 9.5 GiB of off-card experts in RAM, or `--ple-in-ram` (`+11.2 GiB`, requires raising `memlock`) to eliminate SSD reads completely.

### 4. (Optional) Host & RTX 50-series Tuning Kit
To reach the full `+57%` tuned numbers (Blackwell NVML clock offsets, `sysctl`, `nice -10`, and read-only NVMe keepawake for DRAM-less Gen4 SSDs like Lexar NQ790 / MAP1602), see **[TUNING.md](TUNING.md)** and [`kit/install-tuning.sh`](kit/install-tuning.sh).

### 5. Reproduce Benchmarks & Parity Tests
```bash
python3 benchmarks/bench_suite.py --runs 3 --tests code,write_g,write_s,think,peak_count
python3 benchmarks/cache_bench.py
python3 benchmarks/long_bench.py
python3 benchmarks/d2d_bw.py --stress
```
See [BENCHMARKS.md](BENCHMARKS.md) for compiling and running the standalone `248,320 × 2,048` `0 ULP` parity test (`tests/rhyolite/test_i8_vhead.cpp`) and CPU NVFP4 thread-scaling test (`tests/rhyolite/bench_cpu_nvfp4.cpp`).

---

## Attribution & License

- Rhyolite is forked from [**Basalt**](https://github.com/jesdga95/basalt) at commit `361919ea`, preserving full upstream git history, [`LICENSE`](LICENSE) (MIT License, Copyright © 2026 Jesús Gulfo), [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES), and upstream documentation ([`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)).
- All Rhyolite additions are released under the same **MIT License**.
