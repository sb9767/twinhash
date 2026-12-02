#!/usr/bin/env python3
"""Task (a), storage part: FIEMAP ioctl on a file on the local disk.

Shows what IS visible from user space: the file's logical extents mapped to
byte offsets ("fe_physical") on the underlying block device (an LBA -- logical
block address -- on the NVMe namespace, ext4 per `df -T`). Explicitly does
NOT claim nothing is visible: LBAs are visible. What is invisible is the
flash translation layer (FTL) mapping from that LBA to a physical NAND
page/block, which is private device-controller state with no ioctl or
standard interface to read it from the host.

FS_IOC_FIEMAP = _IOWR('f', 11, struct fiemap) is derived here from
asm-generic/ioctl.h encoding rather than hardcoded, so the derivation is
checkable: dir=IOC_READ|IOC_WRITE(3)<<30 | size(32)<<16 | ord('f')<<8 | 11.
"""
from __future__ import annotations

import fcntl
import os
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import RAW  # noqa: E402

FIEMAP_HEADER_FMT = "<QQIIII"  # fm_start, fm_length, fm_flags, fm_mapped_extents, fm_extent_count, fm_reserved
FIEMAP_HEADER_SIZE = struct.calcsize(FIEMAP_HEADER_FMT)
FIEMAP_EXTENT_FMT = "<QQQQQIIII"  # fe_logical, fe_physical, fe_length, fe_reserved64[2], fe_flags, fe_reserved[3]
FIEMAP_EXTENT_SIZE = struct.calcsize(FIEMAP_EXTENT_FMT)
assert FIEMAP_HEADER_SIZE == 32, FIEMAP_HEADER_SIZE
assert FIEMAP_EXTENT_SIZE == 56, FIEMAP_EXTENT_SIZE

FIEMAP_FLAG_SYNC = 0x00000001
FS_IOC_FIEMAP = (3 << 30) | (FIEMAP_HEADER_SIZE << 16) | (ord("f") << 8) | 11

FIEMAP_EXTENT_LAST = 0x00000001


def fs_type(path: str) -> str:
    out = subprocess.run(["df", "-T", path], capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1].split()[1]


def fiemap(path: str, max_extents: int = 32) -> tuple[int, list[tuple[int, int, int, int]]]:
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = bytearray(FIEMAP_HEADER_SIZE + max_extents * FIEMAP_EXTENT_SIZE)
        struct.pack_into(
            FIEMAP_HEADER_FMT, buf, 0,
            0,                      # fm_start
            (1 << 64) - 1,          # fm_length: FIEMAP_MAX_OFFSET (whole file)
            FIEMAP_FLAG_SYNC,       # fm_flags: flush delayed allocation first
            0,                      # fm_mapped_extents (out)
            max_extents,            # fm_extent_count
            0,                      # fm_reserved
        )
        fcntl.ioctl(fd, FS_IOC_FIEMAP, buf, True)
        _, _, _, mapped, _, _ = struct.unpack_from(FIEMAP_HEADER_FMT, buf, 0)
        extents = []
        for i in range(mapped):
            off = FIEMAP_HEADER_SIZE + i * FIEMAP_EXTENT_SIZE
            fe_logical, fe_physical, fe_length, _r0, _r1, fe_flags, _r2, _r3, _r4 = struct.unpack_from(
                FIEMAP_EXTENT_FMT, buf, off
            )
            extents.append((fe_logical, fe_physical, fe_length, fe_flags))
        return mapped, extents
    finally:
        os.close(fd)


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else str(RAW / "rev1" / "g4_hw_opt" / "raw" / "fiemap_test_file.bin")
    size_mb = 8
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(os.urandom(size_mb * 1024 * 1024))
        f.flush()
        os.fsync(f.fileno())

    ftype = fs_type(path)
    print(f"file: {path}")
    print(f"size: {size_mb} MiB")
    print(f"filesystem (df -T): {ftype}")
    print(f"FS_IOC_FIEMAP request code: 0x{FS_IOC_FIEMAP:08X} (derived, not hardcoded)")

    mapped, extents = fiemap(path)
    print(f"fm_mapped_extents: {mapped}")
    for i, (logical, physical, length, flags) in enumerate(extents):
        last = bool(flags & FIEMAP_EXTENT_LAST)
        print(
            f"  extent[{i}]: logical_offset={logical} physical_lba_byte_offset={physical} "
            f"length={length} flags=0x{flags:x}{' LAST' if last else ''}"
        )

    print()
    print(
        "RESULT (visible): FIEMAP returns, per extent, the file's logical byte offset and the "
        "corresponding byte offset on the underlying block device /dev/nvme0n1p3 (an LBA on the "
        "NVMe namespace) plus length and flags. This is real, host-visible placement information "
        "-- FIEMAP does NOT hide everything."
    )
    print(
        "RESULT (invisible): what FIEMAP's fe_physical does NOT give is the physical NAND "
        "page/block inside the SSD. NVMe drives keep a private flash translation layer (FTL) "
        "that remaps each LBA to physical flash cells and moves data between them continuously "
        "for wear leveling and garbage collection, without updating anything the host can read; "
        "there is no standard ioctl/NVMe admin command that returns current physical NAND "
        "location for an LBA. So the precise claim is 'device-internal (flash) placement is "
        "invisible', not 'nothing is visible' -- logical extents/LBAs are visible via FIEMAP."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
