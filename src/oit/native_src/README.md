# OIT Native Extension Sources

C++/CUDA sources for the OIT runtime's native digest/directory extension,
loaded by `native.py` via `torch.utils.cpp_extension.load()` (built on first
use into `TEMP/oit_native_build`).

This is a minimal native software baseline for separating the OIT
(software object-identity) overhead from the OPT (hardware
placement/residency) claim: it models the part a runtime can plausibly do
without new hardware --

- build exact object keys from runtime-visible descriptors,
- look up or allocate an object-directory slot,
- update a logical handle map,
- keep allocator-visible placement handles,
- optionally compute a CUDA-side digest over segment bytes.

The extension is not a production runtime. It is a benchmarkable C++/CUDA
implementation used to separate software metadata overhead from the hardware
placement/residency claim.
