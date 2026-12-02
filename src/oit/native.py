#!/usr/bin/env python3
"""Thin loader for the sw_runtime_exact C++/CUDA extension.

Builds into TEMP/oit_native_build (TEMP = the repo's temp/ directory, computed
relative to this file so the build works from a fresh checkout at any
location) instead of inside this package -- so an editable/relocated src/
checkout never writes build artifacts next to its own sources.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# src/oit/native.py -> parents[0]=src/oit, parents[1]=src, parents[2]=repo root.
# Computed locally (not imported from experiments/common/paths.py) because
# src/ code must not import from experiments/.
ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent / "native_src"
BUILD_DIR = ROOT / "temp" / "oit_native_build"


def load_extension(verbose: bool = False):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build CUDA digest extension")
    path_entries = [Path(sys.executable).parent, Path(sys.executable).resolve().parent]
    try:
        import ninja

        ninja_bin = getattr(ninja, "BIN_DIR", "")
        if ninja_bin:
            path_entries.append(Path(ninja_bin))
    except Exception:
        pass

    cuda_home = Path(CUDA_HOME or "/usr/local/cuda")
    nvcc = cuda_home / "bin" / "nvcc"
    if nvcc.exists():
        path_entries.append(nvcc.parent)
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = ":".join(str(path) for path in path_entries) + f":{old_path}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    os.environ.setdefault("MAX_JOBS", "2")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    return load(
        name="sw_exact_runtime_ext",
        sources=[
            str(SRC_DIR / "sw_exact_runtime.cpp"),
            str(SRC_DIR / "sw_exact_runtime_cuda.cu"),
        ],
        build_directory=str(BUILD_DIR),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=verbose,
        with_cuda=True,
    )
