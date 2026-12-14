# Choosing a Rhyolite sampler

Rhyolite ships two draft samplers for the same Qwen4-35B-A3B pack:

- **Saved** (the default) keeps the target model's sampling distribution exactly.
- **Protected** gives up some of that distribution for faster drafting. It always keeps the most likely token first on eligible rows. Use it for the Daily Driver and Max Turbo presets.

Protected can change what a client receives, including code, tool calls and reasoning. The engine names it in the lossy warning it prints at startup.

## Build and switch

On Linux, build the samplers you want from the same checkout. The builds share a build cache, and each one writes its own executable, so both stay available.

```bash
./kit/build.sh                      # bin/rhyolite            (saved)
./kit/build.sh --sampler protected  # bin/rhyolite-protected  (protected)
```

Pick one at startup. Stop the previous server before you reuse its port. The kit starts `saved` unless you name another sampler, even after you build Protected.

```bash
./kit/rhyolite-serve.sh --sampler protected --model models/Qwen4-35B-A3B-NVFP4.basalt
```

Use the same model path for both builds. Unless you pass a profile yourself, the kit keeps a separate learned expert profile for each sampler. Switching processes drops the in-memory prompt cache. An explicit `--sampler` takes precedence over `RHYOLITE_BIN`.

For a direct CMake build, set `-DBASALT_MODELS=qwen4exp` and `-DRHYOLITE_SAMPLER=saved` or `protected`, then build the `basalt` target. A multi-model build requires `saved`. A Protected build marks itself as lossy in the engine's startup and benchmark metadata.

| Build | Linux executable | Draft temperature multiplier | Window threshold multiplier | Original pilot snapshot |
| --- | --- | ---: | ---: | --- |
| Saved | `bin/rhyolite` | 0.50 | 1.00 | [4d2b599](https://github.com/Nesbesss/rhyolite/tree/4d2b5993bbf33e7ea78b4302f2529884aa806158) |
| Protected | `bin/rhyolite-protected` | 0.45 | 0.35 | [a4209e1](https://github.com/Nesbesss/rhyolite/tree/a4209e1e99496aaeb0aaea77c14adc7a8225364a) |

These are the current defaults. The pilot figures below describe the linked snapshots, which took `dflash_temp_scale` and `cum_scale` at launch. When you upgrade, remove old manual overrides so the current build defaults apply.

## What changes during decoding

Take a filtered target distribution P and a proposal distribution Q. The saved sampler accepts a draft token d with probability min(1, P(d)/Q(d)). On rejection it samples from the positive residual of P minus Q. This keeps the output distributed exactly as P.

**Protected** adjusts probabilities so they overlap more with Q, while keeping the leading choice ahead of each runner-up.

- **Where it applies.** With `--exp protected_any_temp=1` (the default in Protected builds), the adjusted rule runs at any temperature above 0, with `top_p` in (0, 1] and `top_k` up to 20. Setting it to `0` restores the original gate: temperature 1, `top_k` 20 and `top_p` 0.95, with a 16-entry proposal.
- **Fallbacks.** It uses the original rule for near ties, for reserved tokens in the kept distribution and for filters it does not support.
- **Repetition guard.** The guard reads the generated reasoning, skips fenced code, and stops at answer or tool boundaries. If it trips, that request uses ordinary target draws for the rest of its reply. The guard relies on the Qwen4 tokenizer's control and fence IDs.

`--exp block_verify=1` verifies a whole linear block of drawn drafts at once instead of token by token (Sun et al. 2024, Algorithm 2). The result is exact: it never changes the output distribution, and on average it keeps at least as many drafts. It works with both samplers. On Protected it added +2.0% at temperature 1. `--exp protected_stats=1` prints the device-side counts of verify outcomes.

Greedy and explicitly seeded requests skip the changed acceptance rule. The window policy, the selected draft and the generated prefix can still affect later computations. The verifier's probability probes describe P before the acceptance change, so they cannot show that sampling is equivalent.

## Measured pilot

These exploratory measurements come from the linked snapshots on one RTX 5060 Ti 16 GB at a 198 W power limit, using the OrcaRouter Qwen4-35B-A3B NVFP4 pack.

- **Agent setup.** One active slot, int8 KV, a 9.5 GiB resident expert budget, and 6,561 of 10,240 expert slots on the GPU at startup. The engine adapted expert placement during each run.
- **Caveat.** The runs produced different continuations and were not interleaved ABBA runs.

| Workload | Saved | Protected |
| --- | ---: | ---: |
| 24-turn Claude Code and Pi replay, tok/s | 289.7 | 346.7 |
| Required agent checks completed | 16/16 twice | 16/16 |
| Turns with repeat alerts | 0/24 twice | 0/24 |
| 64 programming problems, tok/s | 335.1 | 413.7 |
| Programming problems passing all tests | 49/64 | 50/64 |
| 32 math problems, tok/s | 395.3 | 460.4 |
| Math problems with correct final value | 31/32 | 32/32 |

Rates are generated tokens, including reasoning, divided by engine decode seconds. They leave out prefill, tool execution and client latency. The Saved column combines two agent runs; Protected had one.

The programming set had 20 HumanEval+ and 44 MBPP+ problems, and math used GSM8K. Each problem had a 4,096-token cap. Against saved, Protected gained three programming passes and lost two. The paired 95% bootstrap interval for the relative change was −6.2% to +12.0%. This sample is too small to bound the coding-quality change at 2%.

For the current presets on the full 542-problem suite, see the [README benchmarks](../../README.md#benchmarks). There Daily Driver (Protected) scores 436/542 against 442/542 for the Day-1 baseline (McNemar p = 0.34), with 0/542 loops.

### Agreement with stock BF16

The [quality suite](quality-suite.md) compares raw verifier scores on fixed prefixes. On the saved snapshot, across 417 conversations, the top choice matched stock BF16 on 187,983 of 205,459 positions (91.494% ± 0.310 percentage points).

- **Mean KL divergence:** 0.11906 ± 0.00551 nats.
- **Perplexity ratio:** 1.10419 ± 0.00492.

The error bars are one standard error. These metrics use truncated scores, and the test pack also has model edits relative to stock BF16. Protected did not get a separate full raw-score run.

A second check estimates the most probable token after draft acceptance and rejection are taken into account, on fixed prefixes. It uses each build's proposal settings and checks the implementation against GPU draws. The Protected estimate used the equivalent serial sampler. It compares local first choices and does not score a finished answer.

| First choice vs BF16 | Saved | Protected |
| --- | ---: | ---: |
| Coding, 59,558 positions | 96.48% | 96.48% |
| Reasoning, 10,732 positions | 95.96% | 96.04% |

Raw coding and reasoning agreement for saved was 96.57% and 96.12%. Protected's numbers are almost unchanged, but it can still produce different text.

## Run the checks

Set `RHYOLITE_SAMPLER` in the configure command for each build you test. The guard test runs on the CPU, and the sampler tests need a CUDA device.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=ON -DRHYOLITE_SAMPLER=protected
cmake --build build --target sampler_parity qwen4exp_draft_guard_test
ctest --test-dir build -R '^(sampler_(drawn_|split_)?parity|qwen4exp_draft_guard_test)$' --output-on-failure
```

The drawn-draft test compares observed samples with an independently computed expectation for the selected rule. Passing it shows the rule is implemented correctly. Only the saved rule targets the original distribution on every drawn row.
