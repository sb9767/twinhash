#!/usr/bin/env python3
"""g4_fiemap_probe.py

Task (a) visibility audit, storage: run the FIEMAP ioctl on a file created on
the local disk and show exactly what it reveals (logical extents -> a
"physical" byte offset into the block device address space, i.e. an
LBA-equivalent) and state plainly what it does NOT reveal (where those LBAs
actually sit on the SSD's flash media -- that is owned by the drive's FTL
and is invisible to any ioctl from user space).

We implement the ioctl from scratch (matching linux/fiemap.h and
asm-generic/ioctl.h) rather than shelling out to `filefrag`, so the request
number and struct layout are auditable in this file; we also independently
cross-check against `filefrag -v` if present.
"""
from __future__ import annotations

import fcntl
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

# ---- asm-generic/ioctl.h request-number construction ----
_IOC_NRBITS, _IOC_TYPEBITS, _IOC_SIZEBITS, _IOC_DIRBITS = 8, 8, 14, 2
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_WRITE, _IOC_READ = 1, 2


def _IOC(direction: int, type_: int, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (type_ << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


# ---- linux/fiemap.h ----
# struct fiemap { __u64 fm_start; __u64 fm_length; __u32 fm_flags;
#                 __u32 fm_mapped_extents; __u32 fm_extent_count;
#                 __u32 fm_reserved; struct fiemap_extent fm_extents[0]; };
FIEMAP_FMT = "<QQIIII"
FIEMAP_SIZE = struct.calcsize(FIEMAP_FMT)  # 32 bytes

# struct fiemap_extent { __u64 fe_logical; __u64 fe_physical; __u64 fe_length;
#                        __u64 fe_reserved64[2]; __u32 fe_flags;
#                        __u32 fe_reserved[3]; };
EXTENT_FMT = "<QQQQQIIII"
EXTENT_SIZE = struct.calcsize(EXTENT_FMT)  # 56 bytes

FIEMAP_FLAG_SYNC = 0x00000001
FS_IOC_FIEMAP = _IOC(_IOC_READ | _IOC_WRITE, ord("f"), 11, FIEMAP_SIZE)

FIEMAP_EXTENT_FLAGS = {
    0x0001: "LAST",
    0x0002: "UNKNOWN",
    0x0004: "DELALLOC",
    0x0008: "ENCODED",
    0x0080: "DATA_ENCRYPTED",
    0x0100: "NOT_ALIGNED",
    0x0200: "DATA_INLINE",
    0x0400: "DATA_TAIL",
    0x0800: "UNWRITTEN",
    0x1000: "MERGED",
    0x2000: "SHARED",
}


def decode_flags(flags: int) -> list[str]:
    return [name for bit, name in FIEMAP_EXTENT_FLAGS.items() if flags & bit]


def fiemap(path: str, extent_count: int = 64) -> list[dict]:
    req = bytearray(
        struct.pack(FIEMAP_FMT, 0, (1 << 64) - 1, FIEMAP_FLAG_SYNC, 0, extent_count, 0)
        + b"\x00" * (EXTENT_SIZE * extent_count)
    )
    fd = os.open(path, os.O_RDONLY)
    try:
        # Passing a mutable bytearray makes fcntl.ioctl operate via the
        # buffer protocol in-place, avoiding the ~1024-byte fixed staging
        # buffer used for immutable bytes/str arguments.
        fcntl.ioctl(fd, FS_IOC_FIEMAP, req)
        buf = bytes(req)
    finally:
        os.close(fd)
    _fm_start, _fm_length, _fm_flags, mapped_extents, _fm_extent_count, _fm_reserved = (
        struct.unpack_from(FIEMAP_FMT, buf, 0)
    )
    extents = []
    for i in range(mapped_extents):
        off = FIEMAP_SIZE + i * EXTENT_SIZE
        logical, physical, length, _r0, _r1, flags, _r2, _r3, _r4 = struct.unpack_from(
            EXTENT_FMT, buf, off
        )
        extents.append(
            {
                "fe_logical": logical,
                "fe_physical": physical,
                "fe_length": length,
                "fe_flags_raw": flags,
                "fe_flags": decode_flags(flags),
            }
        )
    return extents


def main() -> int:
    out_dir = Path(__file__).resolve().parents[2] / "results" / "rev1" / "g4_hw_opt" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = out_dir / "fiemap_test_file.bin"

    # Write in several fsync'd chunks so the extent list has a chance to show
    # real (possibly non-contiguous) allocator behavior rather than one
    # guaranteed single extent.
    chunk = os.urandom(1024 * 1024)  # 1 MiB
    with open(test_path, "wb") as f:
        for _ in range(8):  # 8 MiB total
            f.write(chunk)
            f.flush()
            os.fsync(f.fileno())

    df_t = subprocess.run(["df", "-T", str(out_dir)], capture_output=True, text=True).stdout
    mount_line = subprocess.run(
        ["findmnt", "-no", "SOURCE,FSTYPE,TARGET", "-T", str(out_dir)],
        capture_output=True, text=True,
    ).stdout.strip()
    lsblk = subprocess.run(
        ["lsblk", "-o", "NAME,ROTA,PHY-SEC,LOG-SEC,TYPE,MOUNTPOINT"],
        capture_output=True, text=True,
    ).stdout

    extents = fiemap(str(test_path))

    filefrag_cross_check = None
    filefrag_bin = subprocess.run(["which", "filefrag"], capture_output=True, text=True).stdout.strip()
    if filefrag_bin:
        filefrag_cross_check = subprocess.run(
            ["filefrag", "-v", str(test_path)], capture_output=True, text=True
        ).stdout

    result = {
        "test_file": str(test_path),
        "test_file_bytes": os.path.getsize(test_path),
        "filesystem": {
            "df_T": df_t,
            "findmnt": mount_line,
            "lsblk": lsblk,
        },
        "ioctl": {
            "name": "FS_IOC_FIEMAP",
            "request_number_hex": f"0x{FS_IOC_FIEMAP:08x}",
            "fiemap_struct_bytes": FIEMAP_SIZE,
            "fiemap_extent_struct_bytes": EXTENT_SIZE,
            "flags_requested": ["FIEMAP_FLAG_SYNC"],
        },
        "mapped_extents": extents,
        "filefrag_cross_check": filefrag_cross_check,
        "what_is_visible": (
            "fe_logical/fe_physical/fe_length: the file's logical byte range and the "
            "'physical' byte offset FIEMAP reports is an offset into the underlying "
            "BLOCK DEVICE's address space (i.e. an LBA-equivalent seen by the kernel "
            "block layer on /dev/nvme0n1p3), not a claim about flash geometry."
        ),
        "what_is_not_visible": (
            "Where that LBA actually lives on the NAND flash media (which physical "
            "flash block/page, which plane/die, current wear-leveling remap) is owned "
            "entirely by the NVMe drive's internal Flash Translation Layer (FTL) and is "
            "not exposed by FIEMAP, by any other standard Linux ioctl, or to the kernel "
            "itself -- the drive can silently relocate the data behind the same LBA "
            "(garbage collection, wear leveling) without any host-visible event. "
            "Claim precision: 'device-internal placement is invisible', NOT 'nothing is visible' "
            "-- LBAs ARE visible via FIEMAP."
        ),
    }

    out_path = out_dir / "fiemap_probe.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "filefrag_cross_check"}, indent=2))
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
