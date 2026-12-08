# Rhyolite

**Run Qwen4-35B-A3B locally at up to ~258–585 tokens/sec on a single RTX 50-series GPU — with 100% exact quality and ~5 GB RAM.**

Rhyolite is a tuned fork of [Basalt](https://github.com/jesdga95/basalt) focused on getting the maximum possible speed out of **Qwen4-35B-A3B** on **NVIDIA RTX 50-series** graphics cards (like the RTX 5060 Ti 16 GB, 5070, 5080, and 5090).

- **No quality loss:** Every answer is verified by the exact model — no shortcuts that make the model dumber.
- **No custom model weights needed:** Uses the standard `.basalt` files directly (works with the official [Qwen4-35B-A3B](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) pack as well as compatible abliterated packs).
- **Light on RAM & desktop-friendly:** Uses only **~5 GB of system RAM**, supports up to **512K context**, and leaves **~1+ GB of GPU memory free** so your desktop stays smooth.

---

## Speed Benchmarks (RTX 5060 Ti 16 GB)

Tested on a mid-range desktop (**RTX 5060 Ti 16 GB**, **Ryzen 5 5600**, **32 GB RAM**, **1 TB NVMe SSD**) with full elastic KV context enabled (up to **512K**). For context, **~250 tokens/sec is roughly 185 words per second** — faster than you can read.

| Everyday Task | Stock Basalt (`v0.7.0`) | **Rhyolite (Tuned)** | Speedup / Notes |
|---|---:|---:|---|
| **Coding Agents & Tool Use** *(multi-turn real work)* | 164 tok/s | **246–258 tok/s** *(peaks at 336)* | **+57% faster** than stock |
| **Reasoning & Math** *(step-by-step thinking)* | — | **376 tok/s** *(peaks at 401)* | Instant reasoning chains |
| **Writing Code** | — | **278 tok/s** *(peaks at 283)* | ~200+ words/sec |
| **Creative / General Writing** | — | **165–180 tok/s** | Smooth, natural prose |
| **Huge Conversations (64K context)** | — | **211 tok/s** *(reads 64K in ~7 sec)* | Fast even on massive prompts |
| **Ultra-Long Context (420K–480K)** | — | **148–164 tok/s** *(reads 412K in ~48 sec, up to 8.6K t/s)* | Full 512K partitioned top-k & 32K auto-chunk prefill |
| **Fastest Burst** *(lists / repetitive text)* | — | **564–585 tok/s** | Peak hardware speed |

- **100% exact accuracy:** Matches stock Basalt quality (**94.4% top-token match** vs. full-size unquantized BF16; **97.8%** on reasoning and **97.6%** on code).
- **Works with uncensored/abliterated builds too:** Compatible compact `.basalt` builds (such as OrcaRouter abliterated) run at virtually the exact same speed (**~256 tok/s** agentic, **585 tok/s** peak).

> Want all the detailed numbers, stock-clock comparisons, and kernel timings? See **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## Why Is It Faster? (Plain English)

Rhyolite speeds up the biggest bottlenecks of running a 35B model on a 16 GB card without changing the model's answers:

1. **Smarter GPU memory caching:** Qwen4-35B is too big to fit all at once in 16 GB VRAM. Rhyolite learns which parts of the model you use most and keeps them on your GPU (**95–97% hit rate**), swapping new parts in silently in the background with no stutters.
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
```bash
git clone https://github.com/Nesbesss/rhyolite.git
cd rhyolite
./kit/build.sh
```

### 2. Get the Qwen4-35B-A3B Model File
```bash
mkdir -p models
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

### 3. Start the Server
```bash
./kit/rhyolite-serve.sh --model models/Qwen4-35B-A3B-NVFP4.basalt
```
Open **`http://127.0.0.1:8080`** in your browser to chat, or point any OpenAI- or Anthropic-compatible app at **`http://127.0.0.1:8080/v1`**.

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
