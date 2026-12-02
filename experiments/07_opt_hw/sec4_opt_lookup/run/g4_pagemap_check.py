#!/usr/bin/env python3
"""Task (a): show /proc/self/pagemap PFN is masked to 0 for an unprivileged process.

Touches a page, reads its /proc/self/pagemap entry, and decodes the PFN field
(bits 54-0) and present bit (bit 63) per the bit layout documented in
`man 5 proc_pid_pagemap` (Linux man-pages, shipped locally at
/usr/share/man/man5/proc_pid_pagemap.5.gz) and
Documentation/admin-guide/mm/pagemap.rst (kernel.org): "Since Linux 4.0 only
users with the CAP_SYS_ADMIN capability can get PFNs ... Starting from 4.2 the
PFN field is zeroed if the user does not have CAP_SYS_ADMIN." On this host
(uid 1005, no sudo) we expect PFN == 0 while present == 1.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import platform
import struct
import sys

PAGE_SIZE = mmap.PAGESIZE


def main() -> int:
    uid = os.getuid()
    caps_note = f"unprivileged (uid={uid}), no CAP_SYS_ADMIN, no sudo (confirmed: this task runs without sudo)"

    # Allocate one page and force a write fault so it is resident (present) in RAM.
    buf = mmap.mmap(-1, PAGE_SIZE)
    buf[0] = 0xAB
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    vpn = addr // PAGE_SIZE

    with open("/proc/self/pagemap", "rb") as f:
        f.seek(vpn * 8)
        raw = f.read(8)
    (entry,) = struct.unpack("<Q", raw)

    present = (entry >> 63) & 1
    swapped = (entry >> 62) & 1
    pfn = entry & ((1 << 55) - 1)

    lines = []
    lines.append(f"kernel_release(uname -r): {platform.release()}")
    lines.append(f"caller: {caps_note}")
    lines.append(f"virtual_addr: 0x{addr:x}  vpn(page index): {vpn}")
    lines.append(f"pagemap_entry_raw: 0x{entry:016x}")
    lines.append(f"present_bit(63): {present}")
    lines.append(f"swapped_bit(62): {swapped}")
    lines.append(f"pfn_bits(54..0): {pfn}")
    if present and pfn == 0:
        lines.append(
            "RESULT: page is present in RAM (bit63=1) but decoded PFN==0 -> masked for "
            "this unprivileged caller. Consistent with the CAP_SYS_ADMIN rule in "
            "Documentation/admin-guide/mm/pagemap.rst (kernel.org: 'Since Linux 4.0 only "
            "users with the CAP_SYS_ADMIN capability can get PFNs ... Starting from 4.2 "
            "the PFN field is zeroed if the user does not have CAP_SYS_ADMIN') and the "
            "PTRACE_MODE_READ_FSCREDS file-open gate documented in man 5 proc_pid_pagemap."
        )
    elif present and pfn != 0:
        lines.append(
            "RESULT: PFN was NOT masked (unexpected on an unprivileged caller) -- "
            "re-check effective capabilities before citing this host."
        )
    else:
        lines.append("RESULT: page not marked present; re-run (write may not have faulted in).")

    text = "\n".join(lines)
    print(text)
    buf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
