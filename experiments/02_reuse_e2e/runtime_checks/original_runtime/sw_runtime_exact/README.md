# SW Exact-Object Runtime Extension (original, pre-revision baseline)

Byte-for-byte copy of the ORIGINAL (pre-revision) native extension sources,
kept only as a frozen comparison baseline for replay_equivalence.py -- it
checks that the revised OIT runtime (src/oit/) makes the same hit/miss
decisions this original version did, replaying recorded tool-call
sequences. Not used for anything else; see run_sw_exact_runtime_extension_bench.py
in this same directory for the loader that builds it.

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
