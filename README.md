<h1 align="center"><img src="assets/rhyolite-banner.png" alt="Rhyolite: local inference engine" width="100%"></h1>

<p align="center">
  <a href="#quick-start"><img alt="CUDA sm_120 Blackwell" src="https://img.shields.io/badge/CUDA-sm__120%20%C2%B7%20Blackwell-76B900?style=flat-square&logo=nvidia&logoColor=white"></a>
  <a href="#benchmarks"><img alt="Qwen4-35B-A3B NVFP4" src="https://img.shields.io/badge/model-Qwen4--35B--A3B%20NVFP4-ff8c42?style=flat-square"></a>
  <a href="#benchmarks"><img alt="MIXED 358 to 371 tok/s" src="https://img.shields.io/badge/MIXED-358%E2%80%93371%20tok%2Fs-ff8c42?style=flat-square"></a>
  <a href="#benchmarks"><img alt="Code 503 to 537 tok/s" src="https://img.shields.io/badge/code-503%E2%80%93537%20tok%2Fs-ff8c42?style=flat-square"></a>
  <a href="#benchmarks"><img alt="0 loops verified" src="https://img.shields.io/badge/loops-0%20verified-3fb950?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue?style=flat-square"></a>
</p>

**Rhyolite runs Qwen4-35B-A3B at 358 tok/s on one 16 GB RTX 5060 Ti.** It is a CUDA inference engine for NVIDIA Blackwell (`sm_120`) and serves OpenAI- and Anthropic-compatible APIs with up to 512K context. Every speed preset passed loop checks with zero loops, and every number below was measured on the card.

[Benchmarks](#benchmarks) · [Engineering](#key-engineering-breakthroughs) · [Showcase](#visual-coding-showcase) · [Quick start](#quick-start) · [Samplers](docs/precision/rhyolite-samplers.md) · [Tuning](TUNING.md)

## Benchmarks

All runs use one RTX 5060 Ti 16 GB with the Qwen4-35B-A3B NVFP4 pack and int8 KV. **MIXED** is the mean decode rate over chat, code, math and reasoning prompts, 512 tokens each. **Coding** covers all 542 HumanEval+ (164) and MBPP+ (378) problems, with thinking off and answers graded in a sandbox. **Code KLD** compares each run's next-token distribution against stock BF16 on 59,558 assistant positions from code conversations.

| Preset | Sampler | MIXED tok/s (peak) | Coding tok/s | pass@1 | Code KLD | VRAM freed | Loops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Day-1 baseline (stock NVFP4) | — | 294.0 sampled · 290.5 greedy | 488.0 | 442/542 (81.6%) | 0.01461 | — | 0 |
| **Pure Lossless** | saved | **328.0** (332.4) · +12.9% | — | 442/542 (81.6%) | ΔKLD **0.000** | — | 0 |
| **Daily Driver ★** | protected | **358.3** (366.6) · +21.9% | **503.1** · 497.1 at t = 0.7 | 436/542 (80.4%) | 0.01723 | 378 MiB | **0/542 · 0/24** |
| **Max Turbo** | protected | **371.2** (384.7) · +26.3% | **536.7** | 428/542 (79.0%) | 0.02990 | 586 MiB | 0 |
| NVFP4-FP8Code pack + Daily | protected | 304.1 · 308.5 at t = 0.7 | 447.9 | 434/542 (80.1%) | 0.01645 | — | 0 |

<p align="center"><img src="assets/chart_mixed_tps.svg" alt="MIXED decode tok/s on an RTX 5060 Ti 16 GB: Day-1 baseline 294.0, NVFP4-FP8Code with Daily flags 304.1, Pure Lossless 328.0, Daily Driver at t = 0.7 350.4, Daily Driver 358.3, Max Turbo 371.2 with a 384.7 peak. Zero loops in every configuration." width="100%"></p>

<p align="center"><img src="assets/chart_coding_bench.svg" alt="542-problem coding benchmark. Decode speed: Day-1 488.0, FP8Code 447.9, Daily greedy 503.1, Daily t = 0.7 497.1, Turbo 536.7 tok/s. pass@1: 81.6%, 80.1%, 80.4%, 80.3%, 79.0%. 0/542 loops for all." width="100%"></p>

How to read these results:

- **Pure Lossless matches the baseline exactly.** Its output is bit-exact with greedy linear decoding (SHA-256 identical, 4/4).
- **Daily Driver ties the baseline on pass@1.** The McNemar exact p is 0.34. It ran 24 multi-turn coding turns with no loops at t = 0.7 (365.7 tok/s) and at t = 1.0 (342.0 tok/s). Its overall ΔKLD across 44,413 paired positions is +0.0080. It reaches 350.4 MIXED tok/s at coding temperature (t = 0.7).
- **Max Turbo trades accuracy for speed.** It is the fastest preset without loops and wrote a TTL-LRU cache at 451.3 tok/s that passed all 57 of its generated unit tests. It scores lower on pass@1 (p = 0.024), with a code KLD of 0.0299, so it is not the default. An earlier session peaked at 389 tok/s.
- **NVFP4-FP8Code is an optional precision pack.** It splices six layers' routed experts to Q6_K, which raises SNR by 13.5 dB on those layers. Against the same preset on the stock pack, code KLD drops **4.5%** with Daily flags (0.01723 → 0.01645, 4σ paired) and **5.8%** on the Day-1 engine (0.01461 → 0.01376). The pack is 1,188 MiB larger, so 6.4% fewer experts fit in VRAM and it runs slower. Its pass@1 is a statistical tie, so it stays optional.

Speed percentages are relative to the Day-1 engine: 294.0 sampled, or 290.5 greedy for Pure Lossless. Each configuration got its own server and 3 passes, behind an NVMe latency gate (< 0.5 ms). Every reply was loop-checked.

## Key engineering breakthroughs

- **Load-time `F4Row` dense quantization with tensor-core kernels.** With `--exp dense_nvfp4=1|3`, the int8 dense projections are re-rounded at load into IQ4_NL rows (signed E4M3 scales and a per-16 MSE scale search). The freed VRAM goes to the expert cache: **378 MiB (+225 expert slots)** at Tier 1 and **586 MiB (+348 slots)** at Tier 3.
  - IQ4_NL beats E2M1 at the same speed: −0.0255 KLD and +0.85 pp top-1.
  - `f4_dtc_opt` runs whole-tile tensor-core kernels, 1.09–1.41× faster than the first F4 kernels. On the 4096×2048 output projection it beats int8 at every T = 1…8. On the `mid_chain` path, layer time drops from 58.0 to 40.1 µs (**1.45×**).
- **Exact block verification & sampling.** `block_verify` implements Sun et al.'s Algorithm 2 for drawn drafts — exact to **2.2e-16** across 720 cases and 12M trials, adding **+2.0%** at t = 1.0 under `Protected` and preserving exact probabilities under `saved`. `protected_any_temp` extends the Protected rule to coding temperatures (**+5.8%** at t = 0.7). `Protected` passed 0/542 coding problems and 0/24 16K-context turns; for 100K–250K+ long-context reasoning, use the exact `saved` build (`bin/rhyolite`) + `block_verify=1` for zero sampler-induced thinking loops.
- **Bit-exact branching speculative trees.** Greedy tree decoding is **SHA-256 identical to linear decoding (4/4)**. Getting there took four changes:
  - dense ancestor-indexed QSA tree attention
  - pinned GDN tree FMAs
  - full PLE history compaction
  - fixes for a tree-reset bug and a Philox RNG stream collision
- **Blackwell decode fusions.**
  - **Fusion B** (`a3b_fused_route`) fuses router, top-8 and plan.
  - **Fusion C** (`a3b_sh_unstarve`) adds shared-expert PDL and the combine gate.
  - The DFlash 2 drafter gains `head_s4` (4-bit screen, 6-bit refine), a bitwise `layer_fuse` and a commit graph.
  - Two CUDA driver deadlocks are fixed (gdb-diagnosed on the 5060 Ti): commit-graph instantiation is deferred out of verify windows, and the sampler stack is reserved up front.
- **A calibration-preserving layer splicer and a routing map.** `convert.py --splice --experts-hi` re-rounds only chosen layers' routed experts to `Q6_K` or `Q8_0`. Every other section is copied byte for byte, and only the checkpoint shards holding those layers are needed.
  - The layer choice comes from routing data. Layers **19 and 20** diverge most from chat (**0.754 and 0.702 bits** Jensen–Shannon), and **95% / 94%** of their code routing lands outside chat's top-64 experts: a dedicated coding-expert pool.

<p align="center"><img src="assets/chart_routing_layers.svg" alt="Code-vs-chat Jensen-Shannon routing divergence for all 40 MoE layers. Layer 19 is highest at 0.754 bits (95% of code routing off chat's top-64 experts), layer 20 next at 0.702 bits (94%)." width="100%"></p>

## Visual coding showcase

All three runs got the same SVG prompt at t = 0.7 with seed 7. Each reply ended on its own, with no loops, and each SVG is the model's output unedited.

| Day-1 baseline | Daily Driver ★ | NVFP4-FP8Code + Daily |
| :---: | :---: | :---: |
| <img src="assets/pelican_baseline.svg" alt="Pelican SVG from the Day-1 baseline" width="100%"> | <img src="assets/pelican_daily.svg" alt="Pelican SVG from the Daily Driver" width="100%"> | <img src="assets/pelican_fp8code.svg" alt="Pelican SVG from the NVFP4-FP8Code pack" width="100%"> |
| **409.9 tok/s** · 8,206 tokens | **419.3 tok/s** · 8,894 tokens | **389.8 tok/s** · 8,242 tokens |

## Quick start

**You need:** an NVIDIA RTX 50-series GPU with native NVFP4 (5060 Ti 16 GB through 5090), 64-bit Linux, CUDA 13+, CMake, Ninja, GCC 13+, Python 3.12+, 16–32 GB of RAM and a fast NVMe SSD (about 35 GB per pack).

### 1. Build

```bash
git clone https://github.com/Nesbesss/rhyolite.git
cd rhyolite
./kit/build.sh                      # bin/rhyolite: saved sampler, exact
./kit/build.sh --sampler protected  # bin/rhyolite-protected: Daily Driver and Max Turbo
```

### 2. Get the model pack

```bash
mkdir -p models
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

The engine reads `.rhyolite` and `.basalt` packs the same way. Both suffixes name one format, so you can keep the file as it is or rename it.

### 3. Serve a preset

Every preset shares the decode fusions:

```bash
FUSE=a3b_fused_route=1,a3b_sh_unstarve=1,dflash_head_s4=1,dflash_layer_fuse=1,dflash_commit_graph=1,head_screen6_nc=16
MODEL=models/Qwen4-35B-A3B-NVFP4.basalt   # or a .rhyolite pack
```

```bash
# Daily Driver ★: Protected + F4Row Tier 1 IQ4_NL + f4_dtc_opt + block_verify (best speed up to ~16K ctx)
./kit/rhyolite-serve.sh --sampler protected --model "$MODEL" -- --exp \
  "$FUSE,dense_nvfp4=1,dense_nvfp4_cb=1,dense_nvfp4_skip_edges=2,f4_dtc_opt=1,block_verify=1,protected_any_temp=1,dflash_tree=0"

# Exact Long-Context ★: saved (exact) + F4Row Tier 1 IQ4_NL + f4_dtc_opt + exact block_verify (recommended for 100K-250K+ reasoning)
./kit/rhyolite-serve.sh --model "$MODEL" -- --exp \
  "$FUSE,dense_nvfp4=1,dense_nvfp4_cb=1,dense_nvfp4_skip_edges=2,f4_dtc_opt=1,block_verify=1,dflash_tree=0"

# Max Turbo: Protected + F4Row Tier 3 (all 40 layers)
./kit/rhyolite-serve.sh --sampler protected --model "$MODEL" -- --exp \
  "$FUSE,dense_nvfp4=3,dense_nvfp4_cb=1,dense_nvfp4_skip_edges=0,f4_dtc_opt=1,block_verify=1,protected_any_temp=1,dflash_tree=0"

# Pure Lossless: saved sampler + bit-exact branching tree, no lossy weights
./kit/rhyolite-serve.sh --model "$MODEL" -- --exp \
  "$FUSE,dflash_tree=1,dflash_tree_bw=0.80,dflash_tree_th=0.10,dense_nvfp4=0"
```

Open **`http://127.0.0.1:8080`** for the live decode dashboard, or point any OpenAI- or Anthropic-compatible client at **`http://127.0.0.1:8080/v1`**.

The benchmarks used a headless card with `--ram-mode max` (experts locked in 9.5 GiB of RAM) and `--vram-reserve-mib 600`. The kit defaults are lighter, using mmap and a 1,250 MiB reserve, so a desktop can share the GPU. For GPU clocks, sysctl and NVMe keep-awake tuning, see [TUNING.md](TUNING.md).

### 4. Optional: splice a Q6_K precision pack

This rebuilds the NVFP4-FP8Code pack from the public BF16 checkpoint. Only the checkpoint shards that hold the chosen layers need to be on disk. Every other section of the pack is copied byte for byte and checked against the base pack's hashes.

```bash
python3 tools/convert/convert.py --splice models/Qwen4-35B-A3B-NVFP4.basalt \
  --experts-hi 0,1,19,20,38,39 --experts-hi-type q6_k \
  --checkpoint /path/to/Qwen4-35B-A3B-BF16 \
  --out models/Qwen4-35B-A3B-NVFP4-FP8Code.rhyolite --workers 8
```

On the benchmark PC the splice took 161 s with 8 workers and added 1,188 MiB. Use `--experts-hi-type q8_0` for 8-bit layers. Serve the result with any preset above.

## Documentation

- [Samplers: saved vs Protected](docs/precision/rhyolite-samplers.md): build, switch, decoding rules and quality checks
- [Diagnostics and `--exp` flags](docs/configuration/diagnostics.md): every experiment flag used by the presets
- [Configuration](docs/configuration/index.md) · [Sampling and reasoning history](docs/configuration/sampling.md)
- [Building](docs/building.md) · [Running](docs/running.md) · [Pack file format](docs/model-file.md)
- [TUNING.md](TUNING.md): RTX 50-series power and clocks, Linux sysctl, NVMe keep-awake for DRAM-less SSDs

## License & attribution

Rhyolite is released under the [MIT License](LICENSE). It builds on [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo, also MIT. The upstream notice is kept in [`LICENSE`](LICENSE), and bundled third-party notices are in [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES). The Qwen4-35B-A3B NVFP4 pack is published by the Basalt project, and the model weights keep their upstream license.
