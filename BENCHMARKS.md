# Rhyolite Benchmarks & Verification

The original 502 build peaked at **[823.75 tok/s on repeated text](docs/precision/rhyolite-samplers.md#repeated-word-burst)** and averaged **[466.4 tok/s over 68 Claude Code requests](docs/precision/rhyolite-samplers.md#live-claude-code-session)**.

For the newer saved, Protected and 502 trials, see [sampler measurements and quality checks](docs/precision/rhyolite-samplers.md). The original measurements below use the official model pack.

All measurements below were recorded on the same desktop machine with **100% lossless target verification** (no `--relaxed-drafting`, no `--route-prior`, no `--route-tail-skip`, `--kv int8`, `262,144` max context, `--vram-reserve-mib 1250`, `--mmap-experts`, `~5.0–5.4 GiB` `RssAnon + RssShmem`, `>= 1,068 MiB` free VRAM).

**Reference system:**
- **GPU:** NVIDIA GeForce RTX 5060 Ti 16 GB (`GB206`, `sm_120`, 36 SMs, 32 MiB L2, driver `620.73.04`, CUDA `13.5`, PCIe 4.0 x8)
- **CPU:** AMD Ryzen 5 5600 (6 cores / 12 threads, Zen 3, AVX2, `amd-pstate-epp = performance`)
- **RAM:** 2×16 GB DDR4-3200 (`F4-3200C16-16GIS`, ~42 GB/s measured on AVX2 NVFP4)
- **SSD:** Lexar NQ790 1 TB NVMe (`MAP1602`, PCIe 4.0 x4, `0.10–0.16 ms` 4K direct read with `nvme-keepawake.service`)
- **Model:** Official unmodified `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB)

---

## 1. End-to-End Progression

| Stage | Peak count (`dl=7.8`) | `think` med / pk | `code` med / pk | `write_g` med / pk | `write_s` med / pk | `cache_bench` norm@3.5 / hit | `agent-bench` ov / med | 64K session ov / pp | RAM (`Anon+Shmem`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock Basalt `v0.7.0`** | — | — | — | — | — | — | `— / 164` | — | `4.20 / ~5.0 GiB` |
| **Rhyolite engine (stock GPU clocks)** | — | `325.7 / 337.9` | `225.8 / 237.1` | `140.8 / 153.7` | `136.5 / 139.0` | — | `221 / 231` | `169–176 / 8.4 s` | `4.65 / 5.65 GiB` |
| **+ GPU OC (`+350/+6000`) + `dflash_swiglu`** | — | `369.4 / 373.3` | `273.8 / 287.9` | `167.3 / 176.9` | `157.7 / 162.0` | `235.3 / 92.88%` | `241 / 246` | `202.6 / 8.6 s` | `4.65 / 5.31 GiB` |
| **+ `cache_v2` + `kv_rescue` + clean profile** | — | `364.9 / 382.3` | `266.0 / 268.3` | `167.4 / 172.2` | `154.0 / 164.7` | `252.9 / 95.18%` | `212 / 213` *(short `dl=2.7`, `13.07 ms/win`, `96.8%` hit)* | `210.4 / 7.7 s` | `4.65 / 5.34 GiB` |
| **+ `dflash_cb_hot` + `async_res_up` + `i8_vhead` + `dflash_head_hi6` + `nice -10`** | **`584.9` eng / `564.0` wall** (`564.8` `K=20`) | **`375.7 / 400.8`** | **`277.9 / 283.1`** (`345.0` cold warmup) | **`180.0 / 180.5`** | **`164.9 / 170.7`** | **`264.4 / 95.40%`** (`12.79 ms/win`) | **`257.8 / 245.9`** (pk **`335.9`**, `96.58%` hit) | **`211.0` (pk `306.2`) / `7.0–7.5 s`** (`8.6–9.2K t/s`) | **`4.96 / 5.35 GiB`** |

**Controlled 12-turn multi-domain breakdown (`benchmarks/cache_bench.py`, final build):**
- `py_lru`: `249 t/s` (`90.4%` hit, `dl 3.8`) · `prose_pp`: `218` (`95.2%`, `dl 2.6`) · `math_cr`: **`365`** (`97.2%`, `dl 5.4`)
- `cpp_ring`: `207` (`94.5%`, `dl 2.5`) · `sql_agg`: `261` (`96.2%`, `dl 3.5`) · `json_api`: **`330`** (`94.2%`, `dl 5.4`)
- `bash_ops`: `241` (`97.1%`, `dl 2.9`) · `hist_tel`: `180` (`95.4%`, `dl 2.0`) · `py_cont`: **`307`** (`95.7%`, `dl 4.7`)
- `math_box`: `230` (`98.1%`, `dl 2.8`) · `rust_cli`: **`314`** (`95.7%`, `dl 4.7`) · `prose_vt`: `212` (`96.5%`, `dl 2.5`)
- **Total:** `3,787` tok, `254.3 t/s` overall, `264.4` norm@dl3.5, `12.79 ms/win`, **`95.40%` exact hit** (`71,239` misses vs `112,372` pre-`cache_v2` — **`-36.6%` fewer misses**).

---

## 1b. 512K Long-Context Scaling (`16K → 480K`, `--kv int8`, `--mmap-experts`, `--max-running 2`)

Measured with 512K native elastic KV (`--max-context 524288 --prefill auto:32768 --vram-reserve-mib 1250`), 2-level partitioned QSA top-k (`parts = 17..33`, `MAXW = 4160`), tightened `sel_stride = cols`, and 2-user batched QSA key reuse:

| Context | Before (`--prefill auto`, 1-CTA >262K) | After (`--prefill auto:32768`, 512K part top-k) | Gain |
|---|---:|---:|---|
| **128K** (`124,304` tok) | `8,148 t/s` pp | **`9,966 t/s` pp** / `194.5 t/s` tg (`14.1 s` wall) | **+22.3% prefill** |
| **256K** (`250,532` tok) | `6,577 t/s` pp / `159.8 t/s` tg | **`9,115 t/s` pp** / **`169.6 t/s` tg** (`29.4 s` wall) | **+38.6% prefill**, **+6.1% decode** |
| **420K** *(after idle 256K in other slot)* | `4,934 t/s` pp / `122.1 t/s` tg (`86.3 s`) | **`6,841 t/s` pp** / **`148.2 t/s` tg** (`62.5 s`) | **+38.7% prefill**, **+21.4% decode** |
| **420K** *(single active conversation)* | `6,097 t/s` pp / `145.9 t/s` tg (`67.7 s`) | **`8,603 t/s` pp** / **`163.6 t/s` tg** (`50.0 s`) | **+41.1% prefill**, **+12.1% decode** |
| **480K** (`471,646` tok) | *(1-CTA fallback >262K)* | **`8,140–8,352 t/s` pp** / **`141.9–147.9 t/s` tg** (`~57 s` read) | Full near-512K speed, `1,069 MiB` VRAM free |

---

## 2. Exact Two-Stage Output Head (`i8_vhead`) & Draft `head_topk` Micro-Benchmarks

Standalone full-vocabulary test (`tests/rhyolite/test_i8_vhead.cpp`, `V = 248,320`, `N = 2,048`):
- **Repack time at load:** `4.60 ms`, VRAM delta **`+0.95 MiB`** (`485.95 → 486.89 MiB`, `363.8 MiB hi6 + 121.2 MiB low + 0.95 MiB scales + 0.95 MiB res_l2`).
- **Bitwise parity (`T = 1..8`, `keep = 0, 1, 20, 64`, all-zeros, mapped rows):** **`0 ULP` mismatches, `0` unsound bounds.**
- **Surviving Stage-2 rows:** `0.004%` (`9 / 248,320`) at `K=1` sharp, `0.24%` (`590 / 248,320`) at `K=20` sharp, `5.41%` even on pure flat Gaussian noise at `K=20`.

| Window `T` | Stock flat `w8a8_head` | `i8p` `K=1` (greedy) | `i8p` `K=20` (default sampled) | `i8p` `K=0` (full exact) |
|---:|---:|---:|---:|---:|
| `T = 1` | `1.019 ms` | **`0.740 ms` (`-27.4%`)** | **`0.736 ms` (`-27.8%`)** | `0.989 ms` (`-2.9%`) |
| `T = 2` | `0.986 ms` | **`0.736 ms` (`-25.3%`)** | **`0.739 ms` (`-25.0%`)** | `0.988 ms` |
| `T = 4` | `0.997 ms` | **`0.744 ms` (`-25.4%`)** | **`0.740 ms` (`-25.8%`)** | `0.999 ms` |
| `T = 8` | `1.006 ms` | **`0.759 ms` (`-24.6%`)** | **`0.766 ms` (`-23.9%`)** | `1.007 ms` |

**DFlash 2 draft `head_topk` (`41,344 × 7`):**
- Stock BF16 MMA `head_topk::run`: `0.211 ms`
- Rhyolite `head_topk::run_i8p` (`full8`, `top1=7/7`, `top16=112/112`): **`0.190 ms` (`-10.1%`)**
- Rhyolite `head_topk::run_i8p` (`hi6`, `top1=7/7`, `top16=108/112`, draft-only): **`0.152 ms` (`-28.1%`)**

---

## 3. CPU AVX2 NVFP4 Thread Scaling (Ryzen 5 5600, 6c/12t, DDR4-3200)

Measured cold-DRAM (`128` distinct `1.77 MB` experts = `226 MB > 32 MB L3`) with `tests/rhyolite/bench_cpu_nvfp4.cpp`:

| Total Threads (`--pool-workers` + host) | `nt = 1` | `nt = 2` | `nt = 4` |
|---:|---:|---:|---:|
| 4 (`--pool-workers 3`) | `45.3 µs` (`39.0 GB/s`) | `58.4 µs` (`30.3 GB/s`) | `81.7 µs` (`21.7 GB/s`) |
| **6 (`--pool-workers 5`, default)** | **`41.9 µs` (`42.2 GB/s`)** | **`44.4–45.2 µs` (`~39.5 GB/s`)** | **`55.5 µs` (`31.9 GB/s`)** |
| 8 (`--pool-workers 7`) | `43.1 µs` (`41.0 GB/s`) | `49.5 µs` (`35.8 GB/s`) | `73.9 µs` (`23.9 GB/s`) |
| 10 (`--pool-workers 9`) | `43.6 µs` (`40.6 GB/s`) | `43.7 µs` (`40.5 GB/s`) | `59.9 µs` (`29.5 GB/s`) |
| 12 (`--pool-workers 11`, full SMT) | `44.4 µs` (`39.8 GB/s`) | `42.6 µs` (`41.6 GB/s`) | `51.6 µs` (`34.3 GB/s`) |

Matching physical core count (`--pool-workers = physical_cores - 1`) minimizes latency on single-token misses (`nt = 1`, the majority of decode misses) while already saturating ~82% of dual-channel DDR4-3200 bandwidth.

---

## 4. Hardware Stability & Official BF16 Quality Gate

- **GDDR7 8-pattern integrity stress (`benchmarks/d2d_bw.py --stress`, 512 MiB / 245.8 GB moved at `+350/+6000`):** **`455.2–459.0 GB/s`** (exceeding stock `448 GB/s` spec), **`0` bad words**, **`0` Xid**.
- **BF16 smoke quality gate (82 convs, 44,413 positions, `227 s` at `+350/+6000`):**
  - Stock `v0.7.0`: mean KLD `0.061712 ± 0.006845`, top-1 **`94.31%`**
  - Rhyolite (`+350/+6000`): mean KLD **`0.060574 ± 0.006748`**, top-1 **`94.38%`** (`0` rows outside top-K, peak `61.9°C / 36%` fan)

---

## 5. Building the Standalone Micro-Tests

After running `./kit/build.sh` (producing static libs under `build/`):

```bash
# 1. Exact 248,320 x 2,048 i8_vhead parity + timing test (stop the server first on 16 GB cards so ~700 MiB VRAM is free)
g++ -O2 -std=c++20 -Iinclude -I/usr/local/cuda/include \
  tests/rhyolite/test_i8_vhead.cpp \
  -Wl,--start-group build/libmodel_qwen4exp_kernels.a build/libkernels_tile.a build/libkernels.a \
  build/libprefill_i8.a build/libcore.a build/libplatform.a build/libggml_quants.a -Wl,--end-group \
  -L/usr/local/cuda/lib64 -lcudart -lpthread -ldl -o build/test_i8_vhead
./build/test_i8_vhead 248320

# 2. CPU NVFP4 thread-scaling benchmark
g++ -O2 -std=c++20 -Iinclude tests/rhyolite/bench_cpu_nvfp4.cpp \
  build/libkernels_cpu.a build/libggml_quants.a build/libplatform.a -lpthread -o build/bench_cpu_nvfp4
./build/bench_cpu_nvfp4
```
