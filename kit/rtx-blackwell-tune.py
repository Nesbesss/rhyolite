#!/usr/bin/env python3
"""Apply or reset NVIDIA Blackwell (RTX 50-series) NVML clock offsets, power limit, PCIe ASPM, and NVMe PM QoS.

Notes on NVIDIA driver clock offset scaling (RTX 50-series / driver 570+/620+):
- nvmlDeviceSetClockOffsets(pstate=0) sets offsets across P0..P8.
- On GDDR7 Blackwell cards, memory offset uses 2:1 NVML-to-reported-MHz scaling:
  e.g. NVML +6000 = +3000 MHz reported (13,801 -> 16,801 MHz in CUDA P1 = 33.6 Gbps).
- Always step memory/core offsets gradually and validate with benchmarks/d2d_bw.py --stress
  (GDDR7 uses EDC/ECC retries that silently lower bandwidth before crashing!).
- Leave NVMe queue parameters (nomerges, iostats, rq_affinity) at kernel defaults (0/1/1)
  on DRAM-less consumer SSDs (e.g. Maxio MAP1602).
"""
import argparse
import ctypes
import os
import subprocess
import sys


class NvmlClockOffsetV1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("type", ctypes.c_int),
        ("pstate", ctypes.c_int),
        ("clockOffsetMHz", ctypes.c_int32),
        ("minClockOffsetMHz", ctypes.c_int32),
        ("maxClockOffsetMHz", ctypes.c_int32),
    ]


VER = ctypes.sizeof(NvmlClockOffsetV1) | (1 << 24)


def write_sysfs(path: str, val: str) -> None:
    if os.path.exists(path):
        try:
            with open(path, "w") as f:
                f.write(str(val) + "\n")
        except OSError as e:
            print(f"warn: {path}: {e}", file=sys.stderr)


def set_nvml_offsets(gpu: int, gfx: int, mem: int) -> None:
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    rc = nvml.nvmlInit_v2()
    if rc != 0:
        sys.exit(f"nvmlInit_v2 failed: {rc}")
    try:
        dev = ctypes.c_void_p()
        rc = nvml.nvmlDeviceGetHandleByIndex_v2(gpu, ctypes.byref(dev))
        if rc != 0:
            sys.exit(f"nvmlDeviceGetHandleByIndex_v2({gpu}) failed: {rc}")
        for ctype, val in ((0, gfx), (2, mem)):
            s = NvmlClockOffsetV1(version=VER, type=ctype, pstate=0, clockOffsetMHz=val)
            rc = nvml.nvmlDeviceSetClockOffsets(dev, ctypes.byref(s))
            if rc != 0:
                sys.exit(f"nvmlDeviceSetClockOffsets(type={ctype}, val={val}) failed: {rc}")
    finally:
        nvml.nvmlShutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply or reset Blackwell GPU + PCIe/NVMe latency tuning.")
    ap.add_argument("--reset", action="store_true", help="Reset GPU offsets/power limit and ASPM to stock defaults.")
    ap.add_argument("--gpu", type=int, default=int(os.environ.get("GPU_INDEX", "0")))
    ap.add_argument("--pl", type=int, default=int(os.environ.get("POWER_LIMIT_W", "0")),
                    help="Power limit in Watts (0 = leave unchanged).")
    ap.add_argument("--default-pl", type=int, default=int(os.environ.get("DEFAULT_POWER_LIMIT_W", "180")),
                    help="Stock power limit in Watts used by --reset.")
    ap.add_argument("--gfx", type=int, default=int(os.environ.get("GFX_OFFSET_MHZ", "0")),
                    help="Core clock offset in MHz (e.g. 250 or 350).")
    ap.add_argument("--mem", type=int, default=int(os.environ.get("MEM_OFFSET_MHZ", "0")),
                    help="NVML memory clock offset (2:1 scaling on GDDR7; e.g. 4000 = +2000 MHz, 6000 = +3000 MHz).")
    ap.add_argument("--nvme", default=os.environ.get("NVME_DEV", "nvme0"),
                    help="NVMe controller under /sys/class/nvme (empty to skip).")
    ap.add_argument("--no-aspm", action="store_true", help="Do not set pcie_aspm policy to performance.")
    args = ap.parse_args()

    if args.reset:
        set_nvml_offsets(args.gpu, 0, 0)
        if args.default_pl > 0:
            subprocess.run(["nvidia-smi", "-i", str(args.gpu), "-pl", str(args.default_pl)], check=False)
        if not args.no_aspm:
            write_sysfs("/sys/module/pcie_aspm/parameters/policy", "default")
        print(f"rtx-blackwell-tune: GPU {args.gpu} reset to defaults")
        return

    subprocess.run(["nvidia-smi", "-i", str(args.gpu), "-pm", "1"], check=True)
    if args.pl > 0:
        subprocess.run(["nvidia-smi", "-i", str(args.gpu), "-pl", str(args.pl)], check=True)
    set_nvml_offsets(args.gpu, args.gfx, args.mem)
    if not args.no_aspm:
        write_sysfs("/sys/module/pcie_aspm/parameters/policy", "performance")
    if args.nvme:
        write_sysfs(f"/sys/class/nvme/{args.nvme}/power/pm_qos_latency_tolerance_us", "0")
    pl_msg = f"{args.pl}W" if args.pl > 0 else "unchanged"
    print(f"rtx-blackwell-tune: GPU {args.gpu} applied PL={pl_msg} GFX={args.gfx:+d}MHz MEM={args.mem:+d} (NVML)")


if __name__ == "__main__":
    main()
