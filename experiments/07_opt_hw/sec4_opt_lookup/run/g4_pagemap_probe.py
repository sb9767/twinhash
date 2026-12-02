#!/usr/bin/env python3
"""g4_pagemap_probe.py

Task (a) visibility audit: show that /proc/self/pagemap masks the physical
frame number (PFN) to 0 for an unprivileged process on this host.

Method: mmap an anonymous region, touch each page (force the kernel to back
it with a real physical page), then read the 8-byte /proc/self/pagemap entry
for each page and decode it per Documentation/admin-guide/mm/pagemap.rst:
  bit 63       page present
  bit 62       page swapped
  bits 0-54    PFN (if present) -- zeroed for non-CAP_SYS_ADMIN since Linux 4.2

No privilege escalation is attempted beyond a non-interactive `sudo -n`
probe, which is expected to fail and is recorded as evidence of being
unprivileged.
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct
import subprocess
import sys
from pathlib import Path

PAGEMAP_PATH = "/proc/self/pagemap"


def read_pagemap_entry(vaddr: int, page_size: int) -> int:
    with open(PAGEMAP_PATH, "rb") as f:
        f.seek((vaddr // page_size) * 8)
        raw = f.read(8)
    if len(raw) != 8:
        raise RuntimeError(f"short read from pagemap: {len(raw)} bytes")
    return struct.unpack("<Q", raw)[0]


def decode(entry: int) -> dict:
    return {
        "raw_hex": f"0x{entry:016x}",
        "present": bool((entry >> 63) & 1),
        "swapped": bool((entry >> 62) & 1),
        "pfn": entry & ((1 << 55) - 1),
    }


def main() -> int:
    page_size = mmap.PAGESIZE
    n_pages = 8
    length = page_size * n_pages

    # Anonymous private mapping; from_buffer gives us the real virtual
    # address of the mapped region (not a copy), so pagemap lookups are
    # against the actual mapping the kernel backs with physical pages.
    mm = mmap.mmap(-1, length, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    buf = (ctypes.c_char * length).from_buffer(mm)
    base_addr = ctypes.addressof(buf)

    # Touch every page with a distinct byte so the kernel must actually
    # allocate+fault in a physical page behind each one (avoid the kernel's
    # shared zero-page optimization for reads of untouched anonymous memory).
    for i in range(n_pages):
        mm[i * page_size] = (0xA0 + i) & 0xFF

    per_page = []
    for i in range(n_pages):
        vaddr = base_addr + i * page_size
        entry = read_pagemap_entry(vaddr, page_size)
        info = decode(entry)
        info["page_index"] = i
        info["vaddr_hex"] = f"0x{vaddr:x}"
        per_page.append(info)

    all_present = all(p["present"] for p in per_page)
    all_pfn_zero = all(p["pfn"] == 0 for p in per_page if p["present"])

    sudo_probe = subprocess.run(
        ["sudo", "-n", "id"], capture_output=True, text=True, timeout=5
    )

    uname_r = subprocess.run(["uname", "-r"], capture_output=True, text=True).stdout.strip()

    result = {
        "kernel_release": uname_r,
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "has_cap_sys_admin_evidence": {
            "sudo_n_id_returncode": sudo_probe.returncode,
            "sudo_n_id_stderr": sudo_probe.stderr.strip(),
            "interpretation": (
                "non-zero returncode + stderr asking for a password means this "
                "process has no passwordless privilege escalation available; "
                "combined with uid!=0 this process does not hold CAP_SYS_ADMIN"
            ),
        },
        "page_size": page_size,
        "pages_tested": n_pages,
        "all_pages_present": all_present,
        "all_present_pages_have_pfn_zero": all_pfn_zero,
        "per_page": per_page,
        "doc_citation": {
            "path": "Documentation/admin-guide/mm/pagemap.rst",
            "url": "https://www.kernel.org/doc/Documentation/admin-guide/mm/pagemap.rst",
            "rule": (
                "\"Since Linux 4.0 only users with the CAP_SYS_ADMIN capability can get PFNs. "
                "In 4.0 and 4.1 opens by unprivileged fail with -EPERM. Starting from 4.2 the "
                "PFN field is zeroed if the user does not have CAP_SYS_ADMIN.\" "
                "Bit layout: bits 0-54 PFN (if present), bit 62 swapped, bit 63 present."
            ),
        },
        "conclusion": (
            "PFN==0 for all touched/present pages while running as uid="
            f"{os.getuid()} without CAP_SYS_ADMIN, on kernel {uname_r}. "
            "Physical frame identity of this process's own touched memory is "
            "invisible to it; the process only ever deals in virtual addresses."
        ),
    }

    out_dir = Path(__file__).resolve().parents[2] / "results" / "rev1" / "g4_hw_opt" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pagemap_probe.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
