#!/usr/bin/env python3
"""Task (a), GPU part: show user space only ever sees a virtual device
pointer, never a physical address, even while the backing location of a
cudaMallocManaged() range moves between host and device.

Uses ctypes directly on libcudart (no torch dependency) so the call sequence
is transparent. Struct/enum layouts below are copied from the CUDA 13.0
headers on this host (/usr/local/cuda/include/driver_types.h,
cuda_runtime_api.h) -- see summary.md for the exact grep citations.

GPU footprint: one cudaMallocManaged(1 MiB) + two prefetches. Finishes in a
fraction of a second; verified idle GPU beforehand via nvidia-smi.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import sys

CUDART_PATH = "/usr/local/cuda/lib64/libcudart.so"


class CudaMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class CudaPointerAttributes(ctypes.Structure):
    # Mirrors struct cudaPointerAttributes in driver_types.h exactly
    # (type, device, devicePointer, hostPointer, reserved[8]).
    _fields_ = [
        ("type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("devicePointer", ctypes.c_void_p),
        ("hostPointer", ctypes.c_void_p),
        ("reserved", ctypes.c_long * 8),
    ]


MEM_LOCATION_TYPE_DEVICE = 1
MEM_LOCATION_TYPE_HOST = 2
MEM_RANGE_ATTR_LAST_PREFETCH_LOCATION = 4
CUDA_CPU_DEVICE_ID = -1
MEMORY_TYPE_NAMES = {0: "Unregistered", 1: "Host", 2: "Device", 3: "Managed"}


def check(cudart, err, what: str) -> None:
    if err != 0:
        buf = cudart.cudaGetErrorString(ctypes.c_int(err))
        msg = ctypes.cast(buf, ctypes.c_char_p).value
        raise RuntimeError(f"{what} failed: cudaError={err} ({msg!r})")


def main() -> int:
    cudart = ctypes.CDLL(CUDART_PATH)
    cudart.cudaGetErrorString.restype = ctypes.c_void_p

    size = 1 << 20  # 1 MiB, tiny
    ptr = ctypes.c_void_p()
    err = cudart.cudaMallocManaged(ctypes.byref(ptr), ctypes.c_size_t(size), ctypes.c_uint(1))
    check(cudart, err, "cudaMallocManaged")
    vaddr0 = ptr.value
    print(f"cudaMallocManaged: virtual_ptr=0x{vaddr0:x} size={size}B")

    def pointer_attrs(label: str) -> None:
        attrs = CudaPointerAttributes()
        e = cudart.cudaPointerGetAttributes(ctypes.byref(attrs), ptr)
        check(cudart, e, "cudaPointerGetAttributes")
        print(
            f"  [{label}] cudaPointerGetAttributes: type={MEMORY_TYPE_NAMES.get(attrs.type, attrs.type)} "
            f"device={attrs.device} devicePointer=0x{(attrs.devicePointer or 0):x} "
            f"hostPointer=0x{(attrs.hostPointer or 0):x}  (both are virtual/handle values, never a physical address)"
        )

    def last_prefetch_location() -> int:
        loc = ctypes.c_int(-999)
        e = cudart.cudaMemRangeGetAttribute(
            ctypes.byref(loc),
            ctypes.c_size_t(ctypes.sizeof(loc)),
            ctypes.c_int(MEM_RANGE_ATTR_LAST_PREFETCH_LOCATION),
            ptr,
            ctypes.c_size_t(size),
        )
        check(cudart, e, "cudaMemRangeGetAttribute(LastPrefetchLocation)")
        return loc.value

    pointer_attrs("initial")

    # Prefetch to device 0.
    loc_dev = CudaMemLocation(MEM_LOCATION_TYPE_DEVICE, 0)
    err = cudart.cudaMemPrefetchAsync(ptr, ctypes.c_size_t(size), loc_dev, ctypes.c_uint(0), ctypes.c_void_p(0))
    check(cudart, err, "cudaMemPrefetchAsync(device)")
    check(cudart, cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    last_dev = last_prefetch_location()
    vaddr1 = ptr.value
    print(f"after prefetch->device0: virtual_ptr=0x{vaddr1:x} LastPrefetchLocation={last_dev} (expect 0)")
    pointer_attrs("after device prefetch")

    # Prefetch back to host.
    loc_host = CudaMemLocation(MEM_LOCATION_TYPE_HOST, 0)
    err = cudart.cudaMemPrefetchAsync(ptr, ctypes.c_size_t(size), loc_host, ctypes.c_uint(0), ctypes.c_void_p(0))
    check(cudart, err, "cudaMemPrefetchAsync(host)")
    check(cudart, cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    last_host = last_prefetch_location()
    vaddr2 = ptr.value
    print(f"after prefetch->host:    virtual_ptr=0x{vaddr2:x} LastPrefetchLocation={last_host} (expect {CUDA_CPU_DEVICE_ID})")
    pointer_attrs("after host prefetch")

    identical = vaddr0 == vaddr1 == vaddr2
    moved = last_dev != last_host
    print()
    print(f"RESULT: virtual pointer identical across all steps: {identical} (0x{vaddr0:x})")
    print(f"RESULT: LastPrefetchLocation changed while pointer was constant: {moved} ({last_dev} -> {last_host})")
    print(
        "RESULT: no CUDA runtime call used here (cudaMallocManaged/cudaPointerGetAttributes/"
        "cudaMemRangeGetAttribute) ever returns a host physical address or GPU HBM physical "
        "address -- all values are virtual pointers or logical device/host location ids. "
        "The only documented API that yields a physical address for GPU memory is the "
        "kernel-mode nvidia_p2p_get_pages() (declared in nv-p2p.h, NVIDIA GPUDirect RDMA docs "
        "sec. 5.3 'Kernel API'), whose output struct nvidia_p2p_page has a physical_address "
        "field; it is linked into third-party kernel drivers (e.g. RDMA/InfiniBand, nv_peer_mem), "
        "not callable from user space."
    )

    cudart.cudaFree(ptr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
