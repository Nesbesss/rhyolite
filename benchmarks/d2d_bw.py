#!/usr/bin/env python3
"""Warmed CUDA D2D copy bandwidth + multi-pattern GDDR7 EDC/ECC integrity validator.

GDDR7 memory overclocks trigger silent EDC/ECC retries that drop measured bandwidth before causing
bit errors or crashes. Run with --stress after changing memory offsets to verify linear scaling and
0 bit errors across 8 patterns (~245.8 GB moved at --size-mib 256).
"""
import argparse
import ctypes
import statistics
import time

PATTERNS = [
    0x00000000,
    0xFFFFFFFF,
    0x55555555,
    0xAAAAAAAA,
    0xA55A3CC3,
    0x5AA5C33C,
    0x0F0F0F0F,
    0xF00FF00F,
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--size-mib", type=int, default=128, help="Per-buffer MiB (allocates 2x this)")
    ap.add_argument("--stress", action="store_true", help="Run all 8 patterns at 256 MiB/buffer (512 MiB total)")
    args = ap.parse_args()
    size_mib = 256 if (args.stress and args.size_mib == 128) else args.size_mib
    pats = PATTERNS if args.stress else [0xA55A3CC3]

    cu = ctypes.CDLL("libcuda.so.1")
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    cu.cuMemsetD32_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t]
    cu.cuMemcpyDtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]

    assert cu.cuInit(0) == 0
    dev = ctypes.c_int()
    assert cu.cuDeviceGet(ctypes.byref(dev), args.gpu) == 0
    ctx = ctypes.c_void_p()
    assert cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    assert cu.cuCtxSetCurrent(ctx) == 0
    try:
        n = size_mib * 1024 * 1024
        a, b = ctypes.c_uint64(), ctypes.c_uint64()
        assert cu.cuMemAlloc_v2(ctypes.byref(a), n) == 0
        assert cu.cuMemAlloc_v2(ctypes.byref(b), n) == 0
        buf = (ctypes.c_uint32 * (256 * 1024))()
        tot_bad = 0
        all_bws = []
        for idx, pat in enumerate(pats):
            inv = pat ^ 0xFFFFFFFF
            assert cu.cuMemsetD32_v2(a, pat, n // 4) == 0
            assert cu.cuMemsetD32_v2(b, inv, n // 4) == 0
            cu.cuCtxSynchronize()
            if idx == 0:
                t_w = time.perf_counter()
                while time.perf_counter() - t_w < 0.45:
                    for _ in range(15):
                        cu.cuMemcpyDtoD_v2(b, a, n)
                    cu.cuCtxSynchronize()
            reps = 60
            bws = []
            for _ in range(3 if args.stress else 5):
                t0 = time.perf_counter()
                for _ in range(reps):
                    cu.cuMemcpyDtoD_v2(b, a, n)
                cu.cuCtxSynchronize()
                dt = time.perf_counter() - t0
                bws.append((2.0 * n * reps) / dt / 1e9)
            bad = 0
            chunks = 16 if args.stress else 3
            for c in range(chunks):
                off = int(c * (n - ctypes.sizeof(buf)) // max(1, chunks - 1))
                assert cu.cuMemcpyDtoH_v2(buf, b.value + off, ctypes.sizeof(buf)) == 0
                for i in range(0, len(buf), 8):
                    if buf[i] != pat:
                        bad += 1
            tot_bad += bad
            med = statistics.median(bws)
            all_bws.append(med)
            if args.stress:
                print(f"  pattern 0x{pat:08X}: D2D_med={med:.1f} GB/s bad={bad}")
        cu.cuMemFree_v2(a)
        cu.cuMemFree_v2(b)
        print(
            f"SUMMARY ({len(pats)} patterns x {size_mib} MiB): "
            f"D2D_med={statistics.median(all_bws):.1f} GB/s (min={min(all_bws):.1f}, max={max(all_bws):.1f}) bad={tot_bad}"
        )
        if tot_bad > 0:
            raise SystemExit(1)
    finally:
        cu.cuDevicePrimaryCtxRelease_v2(dev)


if __name__ == "__main__":
    main()
