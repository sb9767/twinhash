#!/usr/bin/env python3
"""Minimal loader for the ORIGINAL (pre-revision) sw_runtime_exact
extension -- provides only load_extension(), the one thing
replay_equivalence.py's "original" --role needs from this module (via its
_preload_real_tools_package() trick, which makes `from
tools.run_sw_exact_runtime_extension_bench import load_extension` resolve
to this file). The original module also had a standalone CLI benchmark
(run()/write_doc()/main()); that part is omitted, since this directory exists only to make PObjectRuntime's own
sw_exact_runtime_ext import path resolve during the equivalence replay --
see sw_runtime_exact/README.md in this same directory.

Builds into TEMP/oit_native_build_original, kept separate from
src/oit/native.py's own TEMP/oit_native_build so the two extensions (same
pybind11 class name "ExactRuntimeState", loaded in separate --role
subprocesses -- see replay_equivalence.py's module docstring) never share
a build directory.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE / "sw_runtime_exact"
# experiments/02_reuse_e2e/runtime_checks/original_runtime/run_sw_exact_runtime_extension_bench.py
# -> parents[4] is the repo root. Computed locally, matching src/oit/native.py's own pattern.
ROOT = Path(__file__).resolve().parents[4]
BUILD_DIR = ROOT / "temp" / "oit_native_build_original"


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
