# Linux Desktop & RTX 50-Series (Blackwell) Tuning Guide

Rhyolite's engine optimizations work out of the box with zero root privileges. The optional host tuning kit in [`kit/`](kit/) squeezes out the remaining **+20–25%** bandwidth, cuts CPU preemption jitter, and prevents DRAM-less NVMe read-throttle lockups.

---

## 1. Quick Opt-In Install

```bash
# Safe OS tuning + read-only NVMe keepawake (recommended on any Linux desktop):
sudo ./kit/install-tuning.sh --user "$USER" --sysctl --limits \
  --keepawake /path/to/Qwen4-35B-A3B-NVFP4.basalt

# Optional GPU tuning service (starts at safe 0/0 offsets until you edit /etc/default/rtx-blackwell-tune):
sudo ./kit/install-tuning.sh --gpu-oc
```

---

## 2. NVIDIA Blackwell (RTX 50-Series) GPU Overclocking

Decode on `Qwen4-35B-A3B` is **heavily GDDR7 memory-bandwidth bound** (~85% of step time), while prompt prefill scales with SM core clock.

### Important Blackwell / GDDR7 Mechanics
1. **CUDA runs in `P1`, 3D games run in `P0`:** On RTX 5060 Ti 16 GB, CUDA runs at `13,801 MHz` base memory (`P1`) vs `14,001 MHz` (`P0`). `nvmlDeviceSetClockOffsets(pstate=0)` applies globally across `P0..P8`.
2. **2:1 NVML memory offset scaling:** NVML `MEM_OFFSET_MHZ=+6000` equals **`+3000 MHz`** reported (`13,801 → 16,801 MHz` = `33.6 Gbps` effective, `537.6 GB/s` theoretical peak).
3. **GDDR7 uses EDC/ECC retries:** Pushing memory too high does **not** immediately crash — silent retries lower effective bandwidth first! Always sweep incrementally and verify **linear bandwidth growth + 0 bad words** with:
   ```bash
   python3 benchmarks/d2d_bw.py --stress
   ```
4. **Idle power stays untouched:** On our RTX 5060 Ti at `+350 / +6000` (`198 W` PL), desktop idle stays **`3.3–4.7 W`, `30–42°C`, `0%` fan**.

### Validated RTX 5060 Ti 16 GB Sweep Reference
Edit `/etc/default/rtx-blackwell-tune` and reload with `sudo systemctl restart rtx-blackwell-tune.service`:

| Profile | `POWER_LIMIT_W` | `GFX_OFFSET_MHZ` | `MEM_OFFSET_MHZ` (NVML) | Measured D2D BW | Notes |
|---|---:|---:|---:|---:|---|
| Stock | `180` | `0` | `0` | `351.2 GB/s` | Baseline |
| Conservative | `190` | `250` | `4000` | `~420 GB/s` | Safe starting point |
| 3D gaming-safe (`P0`) | `198` | `300` | `5600` | `~449 GB/s` | Step down here if 3D games in `P0` (`17,001 MHz`) show artifacts |
| **Validated max (`P1` CUDA)** | **`198`** | **`350`** | **`6000`** | **`455–459 GB/s`** | `0` bit errors (245.8 GB), `0` Xid, BF16 KLD `0.0606` (note `+400` core slightly regressed prefill) |

Always verify zero GPU errors after heavy load:
```bash
sudo dmesg | grep -i "NVRM: Xid"
```

---

## 3. NVMe SSD Latency (PLE n-gram Table Streaming)

With `--mmap-experts` and default `--ple-io direct`, Rhyolite streams `IQ4_NL` per-layer n-gram rows (`4 KiB` random direct reads) from the NVMe SSD with an `8M`-row RAM cache (`--ple-row-cache 8388608`).

### Preventing Consumer NVMe Idle Read-Throttle Quirks
Some DRAM-less Gen4 drives (notably **Maxio MAP1602** controllers such as the Lexar NQ790) can drop into a degraded idle/power state (`~1,000 read-cmds/sec` = `~960 µs/read` = `~63 MB/s`, cutting prose decode in half) if left idle on Linux.

1. **Disable NVMe APST in GRUB** (`/etc/default/grub`):
   Add `nvme_core.default_ps_max_latency_us=0` to `GRUB_CMDLINE_LINUX_DEFAULT`, then run `sudo update-grub` and reboot.
2. **Run `nvme-keepawake.service`** (`kit/nvme-keepawake.py`):
   Issues one **read-only** `4 KiB` `O_DIRECT` read every `40 ms` (zero flash writes to your model). On our Lexar NQ790 (`SN28590`), starting this service dropped direct read latency from **`991 µs → 133.9 µs`** and held `0.10–0.22 ms/read` throughout full agentic + 64K sessions.
3. **Do NOT set `nomerges=2` on MAP1602 drives:** Keep kernel defaults (`nomerges=0`, `iostats=1`, `rq_affinity=1`). Forcing `nomerges=2` triggered `125–294 ms` garbage-collection read spikes under heavy reload workloads.
4. **Alternative — zero SSD reads (`--ple-in-ram`):** If you have 32 GB+ RAM and don't mind dedicating `+11.2 GiB` RAM, uncomment the `memlock unlimited` lines in `/etc/security/limits.d/99-rhyolite.conf`, re-login, and pass `--ple-in-ram` to `kit/rhyolite-serve.sh`.

---

## 4. CPU Scheduler, Memory Cache & BIOS

- **`sysctl` (`kit/99-rhyolite-sysctl.conf`):**
  - `vm.vfs_cache_pressure = 50` keeps Linux page cache warm for mmap'd spilled MoE experts.
  - `kernel.sched_autogroup_enabled = 0` prevents interactive desktop sessions from starving the AVX2 miss-pool threads.
- **CPU priority (`kit/99-rhyolite-limits.conf`):** Grants `nice -10` to the serving user so `kit/rhyolite-serve.sh` automatically launches at higher priority, cutting `waitCPU` latency spikes.
- **CPU governor:** Confirm `performance` governor (`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`).
- **BIOS Resizable BAR:** Enable **Above 4G Decoding** + **Resizable BAR** in your motherboard BIOS if available (avoids 256 MiB BAR1 window limits).
