# OIT and reuse guards

## Keys and fingerprints

Every eligible request becomes a descriptor, then a 128-bit BLAKE2b key.

| Object | Descriptor fields | Where |
|---|---|---|
| Tool output | Task scope, tool name and version, regularized input, epochs of the resources read | `OITRuntime.lookup`, `semantic_tool_input` |
| LLM response | Model, messages, sampling parameters. The seed and request id are excluded | `response_proxy.KEY_FIELDS`, `cache_key` |
| KV segment | Model configuration, exact token IDs, absolute position range | Serving stack |

On a first call the lookup misses. The runtime fingerprints the output and commits
key and fingerprint. A fingerprint names content, so keys that produce the same
output collapse into a single copy.

The evaluated response proxy hashes its key with SHA-256 rather than BLAKE2b, over an
allowlist of fields. A hit still requires the same full digest, so the choice of hash
does not change which requests match.

## Table capacity

- Per-task identities expire at `OITRuntime.end_task`.
- Shared identities use LRU with a 64K-entry (3 MB) bound. An eviction only forgoes
  a later reuse.
- The evaluated workloads need at most 1.4K entries (Fig. 9).

## Tool guards

`ToolSpec.scope` selects one of three validity rules.

| Scope | Meaning | Lifetime |
|---|---|---|
| `pure` | Output depends only on tool, version and input | Shared across tasks |
| `task` | External state with no change signal, such as web search | One task |
| `state` | External state with declared read and write scopes | Until an epoch changes |

Determinism profiling runs in observe mode. A tool that gives two fingerprints for
one key leaves SafeTools. In memoize mode, `OITRuntime.audit` re-executes 5% of hits
off the critical path, and one real mismatch excludes that tool version.

`hidden_inputs` covers tools whose output depends on values stored on the tool object
rather than in the call arguments, such as generated tests. If the value cannot be
read, the call becomes ineligible instead of risking an incomplete key.

### State epochs

`src/oit/state_epoch.py` names resources hierarchically (`kind:a/b/c`) under a global
root. `bump(scope)` is the only operation that advances an epoch. It is driven by
writes the runtime observes and by external change signals.

A read at scope `r` must be invalidated by a write at scope `w` whenever the two
overlap. The epoch combines the subtree counter of `r` with the own counters of `r`'s
ancestors, which covers both directions. Writes to disjoint subtrees leave it
unchanged. An unknown scope falls back to the global root, the safe default.

## Response guards

`src/oit/response_proxy.py` is a reverse proxy in front of the model server.

| Rule | Why | Implementation |
|---|---|---|
| Commit finalized responses only | A truncated generation is useless to replay | `resolve_cached` |
| Never coalesce identical in-flight calls | Search frameworks send identical prompts to get different samples | Each concurrent call runs its own `do_forward` |
| Limit serves per key | Reuse must not remove sampling diversity | `CacheStore.get_with_guard` |
| Stay within a serving session | Hits must not cross runs | `SESSION_HEADER` |

The serving limit is a count within a time window. The default is 25 hits per key per
minute. `K=2` means `T0_LIVELOCK_HIT_MAX=2` with `T0_LIVELOCK_WINDOW_S=3600`. When the
limit is reached, the next request decodes again and replaces the stored response.

## KV guards

KV reuse is exact-match on model configuration, token IDs and absolute position.
The remaining risk is during tier migration, so each promoted segment is verified
against its fingerprint.

## Coalescing

Allowlisted tools coalesce: the first caller runs and the others wait through
`OITRuntime.wait`. Nested tools skip the wait (`P_OBJECT_NO_SINGLEFLIGHT`), because
waiters could otherwise occupy every worker the owner needs.

## Native kernel

`src/oit/native_src/` holds the C++/CUDA digest and directory extension. `native.py`
builds it on first use into `temp/oit_native_build`. The directory probe costs
24-32 µs per eligible call in the paper's measurements.
