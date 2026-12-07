#!/usr/bin/env python3
"""Read-only NVMe keepawake helper (zero writes to the target model file).

Issues one random 4 KiB O_DIRECT read every 40 ms to keep DRAM-less consumer NVMe controllers
(e.g. Maxio MAP1602 / Lexar NQ790) out of idle power states / read-throttle quirks.
Every 10 s, times 50 back-to-back reads and appends latency to the optional log path.

Usage: nvme-keepawake.py /path/to/model.basalt [/path/to/keepawake.log]
"""
import mmap
import os
import random
import sys
import time


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: nvme-keepawake.py <large-file-on-nvme> [log-file]")
    path = sys.argv[1]
    log = sys.argv[2] if len(sys.argv) >= 3 else ""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    blocks = os.fstat(fd).st_size // 4096
    if blocks < 1:
        sys.exit(f"File too small: {path}")
    buf = mmap.mmap(-1, 4096)
    last = 0.0
    try:
        while True:
            os.preadv(fd, [buf], random.randrange(blocks) * 4096)
            if log:
                now = time.monotonic()
                if now - last >= 10.0:
                    t = time.perf_counter()
                    for _ in range(50):
                        os.preadv(fd, [buf], random.randrange(blocks) * 4096)
                    ms = (time.perf_counter() - t) / 50.0 * 1000.0
                    with open(log, "a") as f:
                        f.write(f"{time.strftime('%H:%M:%S')} {ms:.2f} ms/read\n")
                    last = now
            time.sleep(0.04)
    finally:
        buf.close()
        os.close(fd)


if __name__ == "__main__":
    main()
