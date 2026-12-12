# Choosing a Rhyolite sampler

Use **saved** for the target model's sampling distribution. **Protected** trades some of that distribution for faster drafting while keeping the most likely token first on eligible rows. **502** favors the draft much more aggressively. Both experiments can change what a client receives, including code, tool calls and reasoning.

## Build and switch

On Linux, build the choices you want from the same checkout. They share the build cache. Each build writes a different executable, so the last command leaves all three available.

```bash
./kit/build.sh
./kit/build.sh --sampler protected
./kit/build.sh --sampler 502
```

Choose one at startup. Stop the previous server before reusing its port. The kit's default is `saved`, including after you build an experiment.

```bash
./kit/rhyolite-serve.sh --sampler protected --model models/Qwen4-35B-A3B-NVFP4.basalt
```

Use the same model path for each build. The kit keeps separate learned expert profiles unless you explicitly supply a profile. Switching processes drops the in-memory prompt cache. An explicit `--sampler` takes precedence over `RHYOLITE_BIN`.

For a direct CMake build, set `-DBASALT_MODELS=qwen4exp` and `-DRHYOLITE_SAMPLER=saved`, `502` or `protected`. Build the `basalt` target. A multi-model build requires `saved`. The two experiments flag themselves as lossy in the engine's startup and benchmark metadata.

| Build | Linux executable | Draft temperature multiplier | Window threshold multiplier | Source snapshot |
| --- | --- | ---: | ---: | --- |
| Saved | `bin/basalt` | 0.50 | 1.00 | [4d2b599](https://github.com/Nesbesss/rhyolite/tree/4d2b5993bbf33e7ea78b4302f2529884aa806158) |
| Protected | `bin/basalt-protected` | 0.45 | 0.35 | [a4209e1](https://github.com/Nesbesss/rhyolite/tree/a4209e1e99496aaeb0aaea77c14adc7a8225364a) |
| 502 | `bin/basalt-502` | 0.20 | 0.30 | [1795e92](https://github.com/Nesbesss/rhyolite/tree/1795e92ca16b9756f9fc513e196450555e4d3a46) |

The snapshots preserve the source used for the pilot. Use `main` for the integrated build options, automatic multipliers and separate binaries. The original snapshots took the multipliers through `dflash_temp_scale` and `cum_scale` at launch.

## What changes during decoding

Given a filtered target distribution P and a proposal distribution Q, the saved sampler accepts a draft token d with probability min(1, P(d)/Q(d)). On rejection it samples the positive residual of P minus Q. This preserves P.

* **Protected** adjusts probabilities to increase overlap with Q while keeping the leading choice ahead of each runner-up. The adjusted path requires the standard sampled settings including temperature 1, top-k 20, top-p 0.95 and a 16-entry proposal. It falls back to the original rule for near ties, reserved tokens in the retained distribution and unsupported filters. The repetition guard inspects generated reasoning, excludes fenced code and stops at answer or tool boundaries. If it trips, the slot uses ordinary target draws for the rest of that request. It depends on the Qwen4 tokenizer's control and fence IDs.
* **502** keeps any drawn proposal with positive probability in the filtered target. Rejections still use the original residual. This can change the most likely token and sustain a repetition loop.

Greedy and explicitly seeded requests bypass the modified acceptance rule. The window policy, selected draft and generated prefix can still influence later computations. The verifier's probability probes describe P before the acceptance change. They cannot establish sampling equivalence.

## Repetition handling in 502

The original 502 source snapshot and its benchmark scores predate these safeguards. The integrated build checks only the reply currently being generated. A detected reasoning loop switches the request to ordinary target draws. If the text keeps cycling, the server closes reasoning at a clean token boundary and gives the model the remaining budget to answer. A recurring plan with small edits can also trigger recovery.

The server also checks visible prose at sentence and line boundaries. With the default settings, a multi-sentence plan can trip the check after three identical copies. A single-sentence refrain needs at least four. The check requires a line break, enough distinct words and at least 64 matching tokens. It ignores fenced code, tool arguments, structured output grammars, explicitly seeded requests and greedy requests. Text already streamed remains visible. A request to intentionally repeat the same paragraphs may end early.

To disable the server checks, pass `--thinking-loop-tokens 0`. The engine still switches away from aggressive draft acceptance if it detects a loop in reasoning. When many identical paragraphs are already part of a conversation, retry from before the first bad reply or start a fresh session. Restarting the server clears its in-memory prompt cache but leaves client-side history intact.

## Live Claude Code session

A single Claude Code session on the 502 snapshot used an RTX 5060 Ti 16 GB and the OrcaRouter Qwen4-35B-A3B NVFP4 pack. The first 103 completed server requests included one startup check and 34 known synthetic test requests. Removing those left all 68 user requests, including short calls and replies that reached a token limit. No prompt or response text was used to score this session.

| Prompt tokens at start | Requests | Pooled tok/s | Best full reply, tok/s | Estimated peak over about 2 s, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Under 64K | 10 | 531.7 | 596.3 | 614 |
| 64K to under 128K | 18 | 487.8 | 566.5 | 609 |
| 128K to under 256K | 19 | 485.2 | 564.1 | 581 |
| 256K to under 384K | 14 | 452.9 | 511.0 | 543 |
| 384K to 447,019 | 7 | 419.0 | 481.7 | 512 |
| **Entire session sample** | **68** | **466.4** | **596.3** | **614** |

K means 1,000 tokens. The engine decoded 937,404 tokens in 2,009.8 seconds. The server reported 937,948 output tokens, including 16 tokens it inserted each time 34 requests reached their reasoning budget. The pooled rate excludes those inserted tokens, prefill, tool execution, client overhead and idle time. Per-band rates use the rounded speeds logged for each reply. A separate GPU validation job ran during part of this session.

Giving each request equal weight yields a mean of 391.5 tok/s, a median of 420.6 and a 95th percentile of 560.6. Twelve requests averaged at least 500 tok/s. The 28 replies shorter than 1,000 tokens pooled 300.1 tok/s. The 40 longer replies pooled 469.8 tok/s. The 34 replies that hit the thinking budget accounted for 90.6% of decoded tokens. A later inspection found loops in the original sampler’s reasoning. Repeated tokens are included in these speeds. The sample measures decoder throughput and cannot establish correctness or useful work per second.

The dashboard uses a rolling two-second rate. The server log records progress since the first token. To estimate short bursts, divide the change in generated tokens by the change in elapsed time between adjacent progress entries 1.8 to 2.2 seconds apart. Elapsed time is the cumulative count divided by the logged cumulative rate. Rounding and sampling times affect these estimates. At 19,203 prompt tokens a reply averaged 596.3 tok/s and briefly reached about 614. At 272,733 it averaged 511.0 and briefly reached about 543.

## Measured pilot

These are exploratory measurements of the snapshots on one RTX 5060 Ti 16 GB at a 198 W power limit, using the same OrcaRouter Qwen4-35B-A3B NVFP4 pack. The agent runs used one active slot, int8 KV, a 9.5 GiB resident expert budget and 6,561 of 10,240 expert slots on GPU at startup. The engine adapted expert placement during each run. These trials used different generated continuations and were not interleaved ABBA runs.

| Workload | Saved | Protected | 502 |
| --- | ---: | ---: | ---: |
| 24-turn Claude Code and Pi replay, tok/s | 289.7 | 346.7 | 501.8 |
| Matched 18-turn subset of the replay, tok/s | 299.6 | 352.2 | 387.4 |
| Required agent checks completed | 16/16 twice | 16/16 | 13/16 |
| Turns with repeat alerts | 0/24 twice | 0/24 | 6/24 |
| 64 programming problems, tok/s | 335.1 | 413.7 | 479.8 |
| Programming problems passing all tests | 49/64 | 50/64 | 50/64 |
| 32 math problems, tok/s | 395.3 | 460.4 | 515.0 |
| Math problems with correct final value | 31/32 | 32/32 | 32/32 |

Rates divide generated tokens, including reasoning, by engine decode seconds. They exclude prefill, tool execution and client latency. Saved combines two agent runs. Each experiment had one. Six 502 turns contributed 91.6% of its tokens, so its overall speed depends heavily on those six turns. The matched subset removes the same six turns from every run. It also removes failures.

The programming pilot combined 20 HumanEval+ and 44 MBPP+ problems. Math used GSM8K. Each problem had a 4,096-token cap. Relative to saved, Protected gained three programming passes and lost two. The 502 sampler gained four and lost three. The paired 95% bootstrap intervals for relative change were −6.2% to +12.0% and −8.0% to +13.6%, respectively. This sample cannot establish a 2% bound on coding quality.

### Agreement with stock BF16

The [quality suite](quality-suite.md) compares raw verifier scores on fixed prefixes. Across 417 conversations, the saved and 502 snapshots produced byte-identical top-256 score files. Both agreed with stock BF16 on 187,983 of 205,459 positions (91.494% ± 0.310 percentage points). Their mean KL divergence was 0.11906 ± 0.00551 nats and perplexity ratio was 1.10419 ± 0.00492. Error bars are one standard error. These are truncated-score metrics. The test pack also contains model edits relative to stock BF16. Protected did not undergo a separate full raw-score run.

A second diagnostic estimates the most probable token after integrating draft acceptance and rejection on fixed prefixes. It uses each build's proposal settings and checks the implementation against GPU draws. The Protected estimate used the equivalent serial sampler. This is a local first-choice comparison, distinct from scoring a completed answer.

| First choice vs BF16 | Saved | Protected | 502 |
| --- | ---: | ---: | ---: |
| Coding, 59,558 positions | 96.48% | 96.48% | 92.28% |
| Reasoning, 10,732 positions | 95.96% | 96.04% | 93.57% |

Raw coding and reasoning agreement for saved and 502 was 96.57% and 96.12%, respectively. Accounting for the changed sampling rule puts 502 about 4.35% below saved on coding and 2.49% below on reasoning, relative to saved agreement. The nearly unchanged Protected numbers can still correspond to different text.

### Repeated-word burst

The 502 snapshot served the following prompt over the chat API with reasoning off, a 1,024-token limit and no seed.

> Print the lowercase word blue 700 times, separated by a single space. No other words and no punctuation.

After one warm-up per mode, seven alternating requests per mode produced the same 1,024 repetitions each. All hit the cap and overshot the requested count. Each measured request reused 46 of 47 prompt tokens. No output tokens were reused. Greedy bypasses the experimental draw.

| Sampling | Best decode | Pooled decode | Best including local HTTP and prompt time |
| --- | ---: | ---: | ---: |
| Greedy | 823.75 tok/s | 822.76 tok/s | 803.26 tok/s |
| Temperature 1, top-k 20, top-p 0.95 | 800.63 tok/s | 799.13 tok/s | 781.26 tok/s |

The fastest greedy run took 1.2431 seconds of decode time. At a 4,096-token cap, three measured runs per mode averaged 791.89 tok/s greedy and 771.07 tok/s sampled. These rates measure repetitive output on a warm server.

## Run the checks

Set `RHYOLITE_SAMPLER` in the configure command for each build under test. The guard test runs on the CPU. The sampler tests need a CUDA device.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=ON -DRHYOLITE_SAMPLER=protected
cmake --build build --target sampler_parity qwen4exp_draft_guard_test
ctest --test-dir build -R '^(sampler_(drawn_|split_)?parity|qwen4exp_draft_guard_test)$' --output-on-failure
```

The drawn-draft test compares observed samples with an independently calculated expectation for the selected policy. Passing it verifies implementation of that policy. Only the saved policy targets the original distribution for every drawn row.
