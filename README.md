<h1 align="center"><img src="assets/rhyolite-banner.png" alt="Rhyolite" width="100%"></h1>

Run **Qwen4-35B-A3B** on one NVIDIA RTX 50-series GPU with up to 512K context. Rhyolite is a tuned fork of [Basalt](https://github.com/jesdga95/basalt) with OpenAI and Anthropic APIs and three sampler options for the same NVFP4 model pack.

[Quick start](#quick-start-3-steps) · [Choose a sampler](#choose-a-sampler) · [Speed and quality](docs/precision/rhyolite-samplers.md) · [Tuning](TUNING.md)

[![Rhyolite 502 repeated-word peak. Greedy reached 823.75 tok/s and temperature 1 sampling reached 800.63 tok/s on an RTX 5060 Ti.](assets/rhyolite-peak.png)](docs/precision/rhyolite-samplers.md#repeated-word-burst)

The original 502 build’s fastest **823.75 tok/s** run decoded 1,024 repetitions in 1.2431 seconds. Across seven warmed runs, greedy decoding averaged **822.76 tok/s** and sampling at temperature 1 averaged **799.13 tok/s**. [Reproduce the burst test](docs/precision/rhyolite-samplers.md#repeated-word-burst).

## Claude Code on the original 502 build

![One Claude Code session on an RTX 5060 Ti. Average decode was 466.4 tok/s over 68 requests, with a fastest full reply of 596.3 tok/s and an estimated two-second peak of 614 tok/s.](assets/rhyolite-claude-code.png)

This session averaged **466.4 tok/s** across 937,404 decoded tokens, including reasoning. Giving each request equal weight yields **391.5 tok/s**. The original 502 sampler sometimes repeated whole paragraphs. Those tokens count here and inflate the apparent speed of useful work. The largest prompt contained 447,019 tokens. See the [context breakdown and timing method](docs/precision/rhyolite-samplers.md#live-claude-code-session) for the full sample.

## Choose a sampler

| Build | How it samples | Original pilot checks |
| --- | --- | ---: |
| **Saved** (default) | Preserves the target distribution. | 16/16 |
| **Protected** | Keeps the top choice first on eligible rows and watches for repeated reasoning. | 16/16 |
| **502** | Favors the draft while allowing the verifier to reject an overconfident proposal. | 13/16 |

**The corrected 502 passed 16/16 checks** on a fresh replay. Across 171 requests, Claude Code averaged **321.2 tok/s** and Pi **310.9 tok/s**. Offline analysis found no long repeating blocks in this run. [See the replay and timing method](docs/precision/rhyolite-samplers.md#corrected-502-replay).

Both experiments change token probabilities. In the original 24-turn pilot, six repetitive turns accounted for 91.6% of the 502 build’s tokens. [Compare programming, math, agent checks and BF16 agreement](docs/precision/rhyolite-samplers.md#measured-pilot).

<details>
<summary>Earlier benchmarks with the official pack</summary>

The following measurements used the original tuned build and the official [Qwen4-35B-A3B NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) on an RTX 5060 Ti 16 GB with a Ryzen 5 5600 and 32 GB RAM. This table predates the sampler pilot.

| Everyday Task | Stock Basalt (`v0.7.0`) | **Rhyolite (Tuned)** | Speedup / Notes |
|---|---:|---:|---|
| **Coding Agents & Tool Use** *(earlier multi-turn run)* | 164 tok/s | **246–258 tok/s** *(peaks at 336)* | **+57% faster** than stock |
| **Reasoning & Math** *(step-by-step thinking)* | — | **376 tok/s** *(peaks at 401)* | Instant reasoning chains |
| **Writing Code** | — | **278 tok/s** *(peaks at 283)* | ~200+ words/sec |
| **Creative / General Writing** | — | **165–180 tok/s** | Smooth, natural prose |
| **Huge Conversations (64K context)** | — | **211 tok/s** *(reads 64K in ~7 sec)* | Fast even on massive prompts |
| **Ultra-Long Context (420K–480K)** | — | **148–164 tok/s** *(reads 412K in ~48 sec, up to 8.6K t/s)* | Full 512K partitioned top-k & 32K auto-chunk prefill |
| **Fastest Burst** *(lists / repetitive text)* | — | **564–585 tok/s** | Repetitive output |

The official pack's earlier raw top-token agreement with BF16 was 94.4% overall, 97.8% on reasoning and 97.6% on code. The pilot above uses different weights. See [the original benchmarks and kernel timings](BENCHMARKS.md) for the setup.

</details>

---

## How Rhyolite speeds up decoding

1. **Smarter GPU memory caching:** Qwen4-35B is too big to fit all at once in 16 GB VRAM. Rhyolite learns which parts of the model you use most and keeps them on your GPU, loading other experts on demand.
2. **Faster final word selection:** Cuts the time spent scoring all 248,320 possible next words by **~25–28%** by quickly filtering out impossible words while still computing the exact score for every contender.
3. **Faster multi-token drafting:** Predicts several words ahead at once using less GPU memory, freeing up room for ~195 extra model pieces directly on your graphics card.
4. **Smooth 512K long conversations:** When a chat grows to 64K–512K tokens and needs more memory, Rhyolite quickly moves important model pieces inside GPU memory (~3 ms), scales its partitioned QSA top-k selector across the full 512K window, and unlocks 32K-token prefill chunks even in lean `--mmap-experts` mode (**+39–41% faster long-context prompt reading**).
5. **PC & SSD tuning kit included:** Optional Linux setup scripts keep your GPU running smoothly and stop budget NVMe SSDs from throttling to a crawl mid-chat.

---

## What You Need

- **Graphics Card:** NVIDIA **RTX 50-series** (RTX 5060 Ti 16 GB, 5070, 5070 Ti, 5080, or 5090). *(Required for native NVFP4 support.)*
- **OS:** Linux (64-bit) with CUDA 13+, CMake, Ninja, GCC 13+, and Python 3.12+.
- **RAM:** 16–32 GB system RAM (~5 GB used by the server).
- **Storage:** Fast NVMe SSD (~35 GB per model file).

---

## Quick Start (3 Steps)

### 1. Download & Build

[GitHub releases](https://github.com/Nesbesss/rhyolite/releases) package all three Qwen4 samplers. On Linux, extract the archive, enter its directory and skip to step 2. To build from source, run

```bash
git clone https://github.com/Nesbesss/rhyolite.git
cd rhyolite
./kit/build.sh
```

To build an experiment alongside the default, run `./kit/build.sh --sampler protected` or `./kit/build.sh --sampler 502`. Each has its own output binary and learned expert profile.

### 2. Get the Qwen4-35B-A3B Model File
```bash
mkdir -p models
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

### 3. Start the Server
```bash
./kit/rhyolite-serve.sh --model models/Qwen4-35B-A3B-NVFP4.basalt
```
For an experimental binary, add the same `--sampler protected` or `--sampler 502` to the launch command. Omit it to use the saved build. See [the sampler guide](docs/precision/rhyolite-samplers.md) for native CMake builds and tests.

Open **`http://127.0.0.1:8080`** in your browser for the live decode dashboard, or point any OpenAI- or Anthropic-compatible app at **`http://127.0.0.1:8080/v1`**.

- **Have extra RAM?** Add `--ram-mode max` to keep more of the model in RAM (+9.5 GB RAM) for a few extra percent speed.
- **Want the full GPU & SSD speed tuning?** Follow **[TUNING.md](TUNING.md)** (includes [`kit/install-tuning.sh`](kit/install-tuning.sh)).

---

## Deep-Dive Docs (For Power Users)

- **[BENCHMARKS.md](BENCHMARKS.md)** — Full benchmark tables, optimization breakdown, memory measurements, and how to run the benchmark & exact-parity test suites.
- **[TUNING.md](TUNING.md)** — RTX 50-series overclocking/power limits, Linux sysctl tweaks, and the NVMe keepawake fix for DRAM-less SSDs.
- **[docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)** — Original Basalt documentation.

---

## Credits & License

Rhyolite is a fork of [**Basalt**](https://github.com/jesdga95/basalt) (MIT License, Copyright © 2026 Jesús Gulfo), keeping the full upstream git history, [`LICENSE`](LICENSE), and [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES). All Rhyolite changes are released under the **MIT License**.
