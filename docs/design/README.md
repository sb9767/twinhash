# Design guide

TwinHash manages reusable agent objects (tool outputs, LLM responses, KV segments)
with two tables and one set of safety rules. This guide maps each concept in the
paper to the code that implements it.

- [oit_and_guards.md](oit_and_guards.md): the software side (OIT, keys, fingerprints, reuse guards)
- [opt.md](opt.md): the hardware side (OPT entry format, operations, power, RTL flow)

## Request path (Algorithm 1)

```
request ──► admitted? ──no──► execute natively (a write also advances epochs)
              │yes
              ▼
        key = H(regularized descriptor)          input-side identity
              │
              ▼
        OIT holds a committed entry for key?
              │yes                       │no
              ▼                          ▼
        fp = OIT[key]              in flight and deterministic, non-nested?
        OPT[fp] resident and             │yes: wait for the owner's commit
        type check passes?               │no : register, then execute
              │yes       │no             ▼
              ▼          └──────►  fp = H(regularized output)  output-side identity
        fetch, promote             OIT[key] = fp; OPT.insert(fp, output)
```

## Concept to code

| Paper concept | Paper section | Code |
|---|---|---|
| Object identity table (OIT) | IV-A | `src/oit/runtime.py` (`OITRuntime`), `src/oit/native_src/` |
| Input-side key and output fingerprint (BLAKE2b-128) | IV-A | `OITRuntime.lookup`, `OITRuntime.commit`, `state_epoch.make_key`, `state_epoch.blake2b128` |
| SafeTools, tool versions, hidden inputs | IV-B | `src/oit/tool_registry.py` (`ToolSpec`, `safe_tools`) |
| Sampled audits (5% of hits) | IV-B | `OITRuntime.audit`, `OITRuntime.audit_stats` |
| Per-resource state epochs | IV-B | `src/oit/state_epoch.py` (`StateEpochs`), `OITRuntime.record_write`, `OITRuntime.signal_change` |
| Task scope and expiry | IV-A, IV-B | `ToolSpec` scopes (`pure`, `task`, `state`), `OITRuntime.end_task` |
| SafeResponses and serving cap K | IV-B, IV-D | `src/oit/response_proxy.py` (`KEY_FIELDS`, `CacheStore`) |
| KV-prefix identity | IV-A, IV-B | Served by the stack in `third_party/` (SGLang radix cache, LMCache), measured by `experiments/03_kv_fetch/` |
| Object placement table (OPT) | IV-C, IV-E | `src/opt/` |
| Tiered placement model | IV-C, V | `experiments/common/placement_sim.py` (`TieredStore`) |
| Framework integration | V | `src/integration/` and `third_party/fetch.sh` |
| Vanilla, observe, memoize modes | V | `--p-object-mode` in the probes, `T0_CACHE` in the proxy |

## Naming

Some names predate the final terminology and are kept because recorded results
store them. They mean the same thing as the paper's terms.

| Name in code and data | Paper term |
|---|---|
| `p_object_*` fields, `P_OBJECT_*` variables, `--p-object-mode` | TwinHash tool layer (OIT) |
| `T0_*` variables, `t0` in campaign names | LLM response reuse |
| `T0_LIVELOCK_HIT_MAX`, `T0_LIVELOCK_WINDOW_S` | Serving cap K and its time window |
| `joint` arm | Tool reuse and response reuse enabled together (memoize) |
| `baseline` arm | The paired run without reuse |
