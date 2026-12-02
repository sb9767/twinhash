# X1: drift injection: stale serves per reuse policy (tau-bench, CPU trace-driven)

Generated from the CSVs by `run_x1_drift_injection.py`; every number comes from the CSVs in the same folder. +/- is the sample standard deviation over 5 seeds (0-4). Domains are reported separately (airline / retail).

## Conclusions

- **S0 (the tau-bench assumption: a new DB per session)**: re-execution-based P1 hit = 74.94% (airline) / 80.96% (retail), stale 0 / 0. equal to the paper's 74.9 / 81.0, with read and hit counts exactly equal to replay() over the recorded outputs (pinned by a test).
- But nearly all of tau's verified hits are **shared across sessions**: hits from another trajectory = 99.5% / 99.98%. This sharing was safe because tau-bench resets the DB per task (a hidden assumption).
- **S1 (persistent shared DB, sessions in sequence)**: stale share of the hits P1 served = 29.9 ± 2.7% (airline) / 33.3 ± 1.1% (retail). The cause is always another session's write (primary cause other_session 52.6/52.6, 265.8/265.8).
- **Per-resource shared epoch (P2, record version)**: stale 0 on the same S1, hit 37.2 ± 0.6% / 54.5 ± 1.0% (P1's non-stale hit is 28.1 ± 1.1% / 41.4 ± 0.7%). Under the reset assumption (S0sub) too, P2 hit 46.7 ± 0.1% / 68.6 ± 0.0% is higher than P1 (40.1% / 62.0%) (all 1,980 of S0: 83.1% / 88.0% vs 74.9% / 81.0%) — because a read after a write can still share when its read-set did not change. With table versions (P2[table]) the S1 hit drops sharply to 12.6 ± 0.5% / 23.5 ± 1.8%.
- **S2 (concurrent sessions K=8)**: P1 stale share 28.1 ± 1.5% / 32.6 ± 1.0%, similar to S1. The core of the problem is that the DB is not reset between sessions, more than concurrency. P2/P4 have stale 0 at every K.
- **S3 (external writer outside TwinHash, targeted, lambda=0.2)**: stale per 1k reads: P1 112.5 ± 18.3 / 217.5 ± 10.0, P2[record] 118.5 ± 17.6 / 238.9 ± 9.9 (the shared epoch cannot see external writes), P3 p=0.2 97.9 ± 13.3 / 179.2 ± 5.2, **P4[record] validator 0 / 0** (hit 31.3 ± 1.0% / 43.8 ± 0.5%; at lambda=0 46.7 ± 0.1% / 68.6 ± 0.0%; P1's non-stale hit under the same condition 28.8 ± 1.8% / 40.2 ± 1.0%). At untargeted lambda=0.2, P1 has 1.8 ± 3.0 / 41.3 ± 10.3.
- **SafeTools re-profiling cannot prevent this**: tau read tools are deterministic (same DB state, same output), and across all runs and policies stale serves whose read-set versions stayed the same while the output changed number 0; every stale serve is explained by a data change. Re-profiling tool determinism any number of times does not catch these stale serves, so validity must rest on resource versions (P2) or a validator (P4).
- **Sampled audit (P3) is a measuring device, not a safety device**: on S1 even p=0.2 (re-executing 20% of served hits) only reduces stale from 52.6 to 47.4 / 265.8 to 196.6. Detection delay on caught keys is short (1.4 ± 0.1 / 2.0 ± 0.1 stale serves), but under P1 one stale key produces on average only 1.56 / 2.80 stale serves, so most of the damage is done before an audit fires. On the other hand the audit mismatch rate (detections/audits) is a uniform sample of served hits and so estimates the stale share (noisy when audits are few, Table 4). So the re-profiling-interval question can be answered with always-on audit + demotion above a mismatch-rate threshold instead of periodic re-profiling (S1 p=0.2 mismatch rate 34.9% / 27.5%, true stale share 27.6% / 25.5%).
- **Note on the '34.7%' wording**: 34.7 is not a hit share but (output bytes of verified hits from another task_id) / (all tool output bytes), the value pooled over both domains (34.73%). By hit count: other trajectory 99.9%, other task_id 49.6%.

## Method

- Input: tau-bench historical trajectories (GPT-4o, Sonnet-3.5; 1,980). Tool calls are paired by position with `common.tool_reuse_replay.pair_tau_calls`, `think` excluded. read = `TAU_READ_TOOLS` (= SafeTools, common to all policies), the rest are writes. No policy caches an Error output.
- Harness: every call is **really executed on the live DB** with the local tau tools (same invoke and exception rules as `Env.step`). Every read executes for ground truth; when a policy hits it is SERVED, and STALE if the cached output fingerprint (whitespace-normalized BLAKE2b-128, same as e1c2) differs from ground truth at that moment. Policies do not change the DB, so one replay evaluates 13 policy instances in parallel (open-loop).
- DB instrumentation: top-level tables are wrapped in access-tracking mappings to get the read-set (point accesses and missing-key lookups, the prefix of scans that stop early, the whole table for scans that run to the end) and the write-set (before/after JSON image diff of accessed records; catches nested mutations and re-sets that only change key order). Versions are globally unique ids.
- Session sets: S0 = all 1,980 (file order). S0sub/S1/S2/S3 = per (model file, task_id), the first trajectory in file order (trial 0) -> airline 95 / retail 230 sessions (sessions with tool calls). Each of the two models runs the same task once = 'a repeat of the same request'. Session order is shuffled per seed.
- Scenarios: **S0** a new DB per session. **S1** sessions in sequence on a persistent shared DB. **S2** persistent DB, K concurrent slots (at each step, the next call of one random active session). **S3** external writer: with probability lambda per call, mutates one record (outside TwinHash). The session's own writes are undone at session end (same as the tau reset) and only external changes accumulate; at lambda=0 it equals S0sub (pinned by a test). targeted = picks from records the session has read so far (flights prefer dates the session has seen; worst case), untargeted = random over the same table. **S3p** = S3 + persistent session writes (= S1 + external writer, supplementary).
- External mutations (valid field changes): retail: order status progress (pending->processed->delivered)/shipping address2, product variant stock on/off and price +/-2-10%, user gift card balance and address2. airline: flight seats down per date, price +/-5-15%, cancellation; reservation baggage+1, web cancellation; member tier and gift card amount.
- Policies: P0 arg-only; P1 per-agent key (same key as replay() 'global'); P2 shared resource epoch (only writes through TwinHash raise versions; record/table); P3 P1 + sampled audit (p in {0.01,0.05,0.1,0.2}; a mismatch invalidates that key); P4 validator (all writes, external included, raise versions; record/table; compared at serve time); P5 P1 + TTL (T in {10,50,250} calls).
- Metrics: hit rate = served/reads, stale rate = stale/served, stale per 1k reads, extra exec (P3 audit re-executions), validator check (P2/P4, one per candidate hit), detection delay (P3: stale serves of that key until invalidation, including the detecting serve), cross-session conflict exposure (reads whose candidate entry's read-set another session net-changed since its insertion), stale-cause attribution (the writer of the net change: external > other_session > reset > self). Unexplained stale (read-set versions unchanged but output differs) is 0 in every run, which validates that read-set tracking is complete.

## Table 1. S0 comparison: paper values vs. rerun

| Item | airline | retail | pooled |
|---|---|---|---|
| Paper text verified reuse % | 74.9 | 81.0 | - |
| replay() recorded-output verified % | 74.94 | 80.96 | 79.40 |
| S0 rerun P1 hit % | 74.94 | 80.96 | 79.40 |
| S0 rerun P1 stale (count) | 0 | 0 | 0 |
| verified hits from another trajectory % | 99.52 | 99.98 | 99.87 |
| verified hits from another task_id % | 27.03 | 56.93 | 49.63 |
| other-task_id hit bytes / all output bytes % (paper '34.7') | 17.03 | 40.59 | 34.73 |
| rerun read output = recorded output % | 82.91 | 84.71 | 84.24 |
| rerun write output = recorded output % | 99.35 | 100.00 | 99.80 |

- Differences: read outputs that differ from the record are all `get_user_details`: the local tau data has the address key `state`, the recording had `province` (a data version difference). Success/failure (Error or not) matches on every read, so hit decisions and numbers equal replay(). Write mismatches are only the airline `book_reservation` payment check and its knock-on effects. In S0 only P0 (arg-only) goes stale, always on 'a re-read after its own write' (self), the very case the epoch blocks.

## Table 2. Shared DB (S1 in sequence, S2 concurrent): hit and stale per policy

**airline** (439 reads/run)

| Policy | S0sub hit % | S1 hit % | S1 stale count | S1 stale/served % | S2 K=2 stale/served % | S2 K=4 | S2 K=8 | S1 cross-session conflict exposure (candidate/served) |
|---|---|---|---|---|---|---|---|---|
| P0 arg-only (no scope, no epoch) | 47.2 ± 0.0 | 47.2 ± 0.0 | 58.2 ± 4.0 | 28.1 ± 1.9 | 28.1 ± 1.9 | 27.4 ± 2.0 | 26.3 ± 1.5 | 57.4 / 57.4 |
| P1 per-agent key (session epoch + epoch-0 domain sharing) | 40.1 ± 0.0 | 40.1 ± 0.0 | 52.6 ± 4.8 | 29.9 ± 2.7 | 29.9 ± 2.7 | 29.1 ± 2.9 | 28.1 ± 1.5 | 52.6 / 52.6 |
| P2[record] shared resource epoch, record version (writes through TwinHash only) | 46.7 ± 0.1 | 37.2 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 42.6 / 0.0 |
| P2[table] shared resource epoch, table version | 45.1 ± 0.1 | 12.6 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 42.6 / 0.0 |
| P3[p=0.05] P1 + sampled audit p=0.05 | 40.1 ± 0.0 | 39.8 ± 0.3 | 51.0 ± 4.1 | 29.2 ± 2.4 | 29.2 ± 2.6 | 28.2 ± 2.4 | 27.2 ± 0.8 | 51.0 / 51.0 |
| P3[p=0.2] P1 + sampled audit p=0.2 | 40.1 ± 0.0 | 39.2 ± 0.3 | 47.4 ± 3.9 | 27.6 ± 2.3 | 27.9 ± 2.3 | 27.5 ± 2.9 | 26.3 ± 1.5 | 47.4 / 47.4 |
| P4[record] validator, record version (all writes, external writer included) | 46.7 ± 0.1 | 37.2 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 42.6 / 0.0 |
| P4[table] validator, table version | 45.1 ± 0.1 | 12.6 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 42.6 / 0.0 |
| P5[T=50] P1 + TTL 50 calls | 8.3 ± 1.1 | 8.3 ± 1.1 | 7.2 ± 2.3 | 20.3 ± 8.2 | 19.5 ± 5.5 | 15.1 ± 7.1 | 13.6 ± 7.3 | 7.2 / 7.2 |

**retail** (1289 reads/run)

| Policy | S0sub hit % | S1 hit % | S1 stale count | S1 stale/served % | S2 K=2 stale/served % | S2 K=4 | S2 K=8 | S1 cross-session conflict exposure (candidate/served) |
|---|---|---|---|---|---|---|---|---|
| P0 arg-only (no scope, no epoch) | 68.9 ± 0.0 | 68.9 ± 0.0 | 293.2 ± 9.7 | 33.0 ± 1.1 | 32.9 ± 0.9 | 32.6 ± 1.1 | 32.3 ± 1.0 | 427.6 / 427.6 |
| P1 per-agent key (session epoch + epoch-0 domain sharing) | 62.0 ± 0.0 | 62.0 ± 0.0 | 265.8 ± 9.0 | 33.3 ± 1.1 | 33.1 ± 0.9 | 32.8 ± 1.1 | 32.6 ± 1.0 | 400.4 / 400.4 |
| P2[record] shared resource epoch, record version (writes through TwinHash only) | 68.6 ± 0.0 | 54.5 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 184.0 / 0.0 |
| P2[table] shared resource epoch, table version | 65.9 ± 0.2 | 23.5 ± 1.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 184.0 / 0.0 |
| P3[p=0.05] P1 + sampled audit p=0.05 | 62.0 ± 0.0 | 61.3 ± 0.2 | 245.0 ± 6.4 | 31.0 ± 0.8 | 31.1 ± 0.4 | 30.7 ± 1.2 | 30.8 ± 0.9 | 379.6 / 379.6 |
| P3[p=0.2] P1 + sampled audit p=0.2 | 62.0 ± 0.0 | 59.9 ± 0.3 | 196.6 ± 2.8 | 25.5 ± 0.4 | 26.0 ± 0.8 | 25.3 ± 1.2 | 25.2 ± 1.4 | 331.2 / 331.2 |
| P4[record] validator, record version (all writes, external writer included) | 68.6 ± 0.0 | 54.5 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 184.0 / 0.0 |
| P4[table] validator, table version | 65.9 ± 0.2 | 23.5 ± 1.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 184.0 / 0.0 |
| P5[T=50] P1 + TTL 50 calls | 10.7 ± 1.3 | 10.7 ± 1.3 | 13.0 ± 2.9 | 9.4 ± 1.6 | 8.6 ± 1.6 | 6.9 ± 2.8 | 5.4 ± 1.0 | 17.2 / 17.2 |

- Policy-independent exposure (S1): among reads of a (tool, args) someone executed before, the share whose read-set another session changed since = 20.6% (airline) / 22.5% (retail), the share whose output also changed because of another session's change (same denominator) 20.6% / 11.4%.
- Validator cost: P2/P4 record do one check per candidate hit; average versions compared per check = 1.0 (airline) / 42.2 (retail) (including the prefix records of scans that stop early; a scan that runs to the end compares one table version. The large retail value is because `find_user_id_*` scans the user table linearly; an indexed lookup would need far fewer). Table granularity compares per check 0.99 / 1.00.

## Table 3. External writer (S3, single-session isolation): stale per 1k reads (in parentheses: hit %)

**airline, targeted**

| lambda | actual injection rate | P0 | P1 | P2[record] | P3[p=0.05] | P3[p=0.2] | P4[record] | P4[table] | P5[T=50] |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0 | 2.3 ± 0.0 (47.2) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (46.7) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (46.7) | 0.0 ± 0.0 (45.1) | 0.0 ± 0.0 (8.3) |
| 0.01 | 0.9% | 7.7 ± 5.7 (47.2) | 5.5 ± 5.7 (40.1) | 5.5 ± 5.7 (46.7) | 5.5 ± 5.7 (40.1) | 5.0 ± 4.9 (40.0) | 0.0 ± 0.0 (44.2) | 0.0 ± 0.0 (32.6) | 0.5 ± 1.0 (8.3) |
| 0.02 | 1.6% | 14.6 ± 3.8 (47.2) | 12.3 ± 3.8 (40.1) | 12.3 ± 3.8 (46.7) | 12.3 ± 3.8 (40.1) | 11.4 ± 2.8 (40.0) | 0.0 ± 0.0 (43.5) | 0.0 ± 0.0 (23.7) | 1.4 ± 2.0 (8.3) |
| 0.05 | 3.6% | 29.6 ± 5.8 (47.2) | 26.0 ± 5.5 (40.1) | 27.3 ± 5.8 (46.7) | 26.0 ± 5.5 (40.0) | 22.8 ± 3.6 (39.9) | 0.0 ± 0.0 (39.0) | 0.0 ± 0.0 (14.7) | 3.6 ± 2.6 (8.3) |
| 0.1 | 7.3% | 61.5 ± 8.1 (47.2) | 54.2 ± 7.3 (40.1) | 58.8 ± 7.3 (46.7) | 53.3 ± 8.1 (40.0) | 48.3 ± 5.2 (39.7) | 0.0 ± 0.0 (36.3) | 0.0 ± 0.0 (9.1) | 8.7 ± 4.1 (8.3) |
| 0.2 | 16.1% | 121.6 ± 18.5 (47.2) | 112.5 ± 18.3 (40.1) | 118.5 ± 17.6 (46.7) | 108.9 ± 19.7 (39.8) | 97.9 ± 13.3 (39.1) | 0.0 ± 0.0 (31.3) | 0.0 ± 0.0 (4.9) | 18.7 ± 4.9 (8.3) |

**airline, untargeted**

| lambda | actual injection rate | P0 | P1 | P2[record] | P3[p=0.05] | P3[p=0.2] | P4[record] | P4[table] | P5[T=50] |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0 | 2.3 ± 0.0 (47.2) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (46.7) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (46.7) | 0.0 ± 0.0 (45.1) | 0.0 ± 0.0 (8.3) |
| 0.01 | 0.9% | 2.3 ± 0.0 (47.2) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (46.7) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (40.1) | 0.0 ± 0.0 (44.6) | 0.0 ± 0.0 (30.9) | 0.0 ± 0.0 (8.3) |
| 0.02 | 1.6% | 2.7 ± 1.0 (47.2) | 0.5 ± 1.0 (40.1) | 0.5 ± 1.0 (46.7) | 0.5 ± 1.0 (40.1) | 0.5 ± 1.0 (40.1) | 0.0 ± 0.0 (43.8) | 0.0 ± 0.0 (23.2) | 0.0 ± 0.0 (8.3) |
| 0.05 | 3.6% | 4.6 ± 3.9 (47.2) | 2.3 ± 3.9 (40.1) | 2.3 ± 3.9 (46.7) | 2.3 ± 3.9 (40.1) | 1.8 ± 3.0 (40.0) | 0.0 ± 0.0 (41.2) | 0.0 ± 0.0 (14.6) | 0.0 ± 0.0 (8.3) |
| 0.1 | 7.3% | 3.6 ± 2.0 (47.2) | 1.4 ± 2.0 (40.1) | 1.4 ± 2.0 (46.7) | 1.4 ± 2.0 (40.1) | 0.9 ± 1.2 (40.0) | 0.0 ± 0.0 (39.8) | 0.0 ± 0.0 (9.0) | 0.0 ± 0.0 (8.3) |
| 0.2 | 16.1% | 5.0 ± 3.7 (47.2) | 1.8 ± 3.0 (40.1) | 2.7 ± 3.7 (46.7) | 1.8 ± 3.0 (40.1) | 0.9 ± 1.2 (40.0) | 0.0 ± 0.0 (38.3) | 0.0 ± 0.0 (4.9) | 0.0 ± 0.0 (8.3) |

**retail, targeted**

| lambda | actual injection rate | P0 | P1 | P2[record] | P3[p=0.05] | P3[p=0.2] | P4[record] | P4[table] | P5[T=50] |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0 | 1.6 ± 0.0 (68.9) | 0.0 ± 0.0 (62.0) | 0.0 ± 0.0 (68.6) | 0.0 ± 0.0 (62.0) | 0.0 ± 0.0 (62.0) | 0.0 ± 0.0 (68.6) | 0.0 ± 0.0 (65.9) | 0.0 ± 0.0 (10.7) |
| 0.01 | 0.8% | 21.6 ± 10.5 (68.9) | 18.3 ± 8.5 (62.0) | 20.0 ± 10.5 (68.6) | 17.1 ± 6.7 (62.0) | 14.6 ± 4.3 (61.8) | 0.0 ± 0.0 (63.5) | 0.0 ± 0.0 (37.1) | 0.5 ± 1.0 (10.7) |
| 0.02 | 1.6% | 36.3 ± 12.8 (68.9) | 32.3 ± 11.4 (62.0) | 34.8 ± 12.8 (68.6) | 30.3 ± 11.1 (61.9) | 25.3 ± 7.0 (61.6) | 0.0 ± 0.0 (61.8) | 0.0 ± 0.0 (28.6) | 1.1 ± 1.0 (10.7) |
| 0.05 | 3.8% | 79.8 ± 14.4 (68.9) | 72.9 ± 13.2 (62.0) | 77.6 ± 15.0 (68.6) | 68.4 ± 12.6 (61.7) | 57.9 ± 12.0 (61.2) | 0.0 ± 0.0 (56.6) | 0.0 ± 0.0 (17.9) | 3.6 ± 2.0 (10.7) |
| 0.1 | 7.7% | 153.0 ± 12.1 (68.9) | 135.1 ± 13.2 (62.0) | 151.1 ± 12.5 (68.7) | 125.5 ± 11.9 (61.5) | 106.9 ± 9.5 (60.7) | 0.0 ± 0.0 (51.3) | 0.0 ± 0.0 (10.7) | 8.2 ± 2.6 (10.7) |
| 0.2 | 16.1% | 242.0 ± 10.7 (68.9) | 217.5 ± 10.0 (62.0) | 238.9 ± 9.9 (68.6) | 203.4 ± 8.1 (61.4) | 179.2 ± 5.2 (59.9) | 0.0 ± 0.0 (43.8) | 0.0 ± 0.0 (5.6) | 15.8 ± 4.4 (10.7) |

**retail, untargeted**

| lambda | actual injection rate | P0 | P1 | P2[record] | P3[p=0.05] | P3[p=0.2] | P4[record] | P4[table] | P5[T=50] |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0 | 1.6 ± 0.0 (68.9) | 0.0 ± 0.0 (62.0) | 0.0 ± 0.0 (68.6) | 0.0 ± 0.0 (62.0) | 0.0 ± 0.0 (62.0) | 0.0 ± 0.0 (68.6) | 0.0 ± 0.0 (65.9) | 0.0 ± 0.0 (10.7) |
| 0.01 | 0.8% | 5.4 ± 2.3 (68.9) | 3.6 ± 2.0 (62.0) | 3.9 ± 2.3 (68.6) | 3.3 ± 1.6 (62.0) | 3.4 ± 1.9 (62.0) | 0.0 ± 0.0 (64.3) | 0.0 ± 0.0 (37.5) | 0.0 ± 0.0 (10.7) |
| 0.02 | 1.6% | 7.4 ± 2.8 (68.9) | 5.6 ± 3.0 (62.0) | 5.9 ± 2.8 (68.6) | 5.3 ± 2.9 (62.0) | 5.4 ± 2.7 (62.0) | 0.0 ± 0.0 (62.1) | 0.0 ± 0.0 (27.8) | 0.0 ± 0.0 (10.7) |
| 0.05 | 3.8% | 17.8 ± 7.9 (68.9) | 11.6 ± 3.5 (62.0) | 16.3 ± 7.9 (68.6) | 10.7 ± 4.9 (62.0) | 9.8 ± 2.8 (61.9) | 0.0 ± 0.0 (58.9) | 0.0 ± 0.0 (17.5) | 0.0 ± 0.0 (10.7) |
| 0.1 | 7.7% | 31.5 ± 13.5 (68.9) | 26.4 ± 11.7 (62.0) | 29.9 ± 13.5 (68.6) | 26.4 ± 11.7 (62.0) | 21.4 ± 6.2 (61.8) | 0.0 ± 0.0 (57.1) | 0.0 ± 0.0 (10.6) | 0.0 ± 0.0 (10.7) |
| 0.2 | 16.1% | 50.4 ± 12.1 (68.9) | 41.3 ± 10.3 (62.0) | 48.9 ± 12.1 (68.6) | 38.9 ± 7.8 (61.9) | 35.2 ± 6.6 (61.7) | 0.0 ± 0.0 (54.8) | 0.0 ± 0.0 (5.4) | 0.6 ± 0.8 (10.7) |

- The actual injection rate is below lambda because before a session's first call there is no working set of read records, so it is skipped (`drift_skip_empty_ws`).
- In S3, P1's stale serves are always attributed to external (primary external = stale: airline 49.4/49.4, retail 280.4/280.4; λ=0.2 targeted).
- Supplementary S3p (shared DB + external writer, targeted lambda=0.2): P1 187.7 ± 25.1 / 326.9 ± 16.4, P2[record] 87.0 ± 22.7 / 197.2 ± 14.6, P4[record] 0.0 ± 0.0 / 0.0 ± 0.0 (hit 24.5 ± 1.6% / 37.7 ± 0.3%). All per-lambda values are in `x1_summary.csv` (scenario=S3p).

## Table 4. Sampled audit (P3): cost and detection

| Domain | Scenario | p | extra exec/run | stale (vs. P1) | keys detected | detection delay (stale serves) | undetected stale serves | audit mismatch rate % | true stale/served % |
|---|---|---|---|---|---|---|---|---|---|
| airline | S1 | 0.01 | 1.4 ± 1.1 | 51.8 ± 4.5 (52.6) | 0.8 ± 0.8 | 1.00 ± 0.00 | 51.0 ± 5.2 | 57.1 | 29.5 |
| airline | S1 | 0.05 | 9.2 ± 1.8 | 51.0 ± 4.1 (52.6) | 2.8 ± 1.1 | 1.25 ± 0.43 | 47.4 ± 3.6 | 30.4 | 29.2 |
| airline | S1 | 0.1 | 18.2 ± 3.1 | 50.8 ± 4.4 (52.6) | 4.2 ± 1.1 | 1.43 ± 0.27 | 45.0 ± 4.3 | 23.1 | 29.1 |
| airline | S1 | 0.2 | 33.8 ± 4.8 | 47.4 ± 3.9 (52.6) | 11.8 ± 3.3 | 1.45 ± 0.13 | 30.4 ± 3.6 | 34.9 | 27.6 |
| airline | S3 targeted λ=0.2 | 0.01 | 1.4 ± 1.1 | 48.8 ± 7.0 (49.4) | 0.4 ± 0.9 | 1.50 ± 0.00 | 48.2 ± 6.1 | 28.6 | 27.8 |
| airline | S3 targeted λ=0.2 | 0.05 | 9.4 ± 2.1 | 47.8 ± 8.6 (49.4) | 2.8 ± 1.1 | 1.42 ± 0.38 | 43.6 ± 7.6 | 29.8 | 27.3 |
| airline | S3 targeted λ=0.2 | 0.1 | 18.2 ± 3.1 | 47.4 ± 7.4 (49.4) | 3.4 ± 1.1 | 1.20 ± 0.19 | 43.2 ± 7.7 | 18.7 | 27.1 |
| airline | S3 targeted λ=0.2 | 0.2 | 33.8 ± 4.4 | 43.0 ± 5.8 (49.4) | 8.8 ± 2.6 | 1.63 ± 0.43 | 28.6 ± 6.3 | 26.0 | 25.1 |
| retail | S1 | 0.01 | 7.6 ± 2.7 | 259.4 ± 8.6 (265.8) | 2.6 ± 1.1 | 2.08 ± 0.81 | 253.4 ± 8.0 | 34.2 | 32.5 |
| retail | S1 | 0.05 | 41.2 ± 4.1 | 245.0 ± 6.4 (265.8) | 13.6 ± 3.0 | 2.70 ± 0.43 | 208.8 ± 10.8 | 33.0 | 31.0 |
| retail | S1 | 0.1 | 76.2 ± 3.3 | 226.4 ± 10.6 (265.8) | 24.2 ± 2.9 | 2.16 ± 0.35 | 174.4 ± 6.3 | 31.8 | 28.9 |
| retail | S1 | 0.2 | 154.2 ± 7.6 | 196.6 ± 2.8 (265.8) | 42.4 ± 7.5 | 2.03 ± 0.12 | 109.8 ± 19.5 | 27.5 | 25.5 |
| retail | S3 targeted λ=0.2 | 0.01 | 7.6 ± 2.7 | 275.6 ± 7.8 (280.4) | 2.4 ± 2.1 | 2.38 ± 1.11 | 268.8 ± 10.2 | 31.6 | 34.6 |
| retail | S3 targeted λ=0.2 | 0.05 | 41.4 ± 4.2 | 262.2 ± 10.4 (280.4) | 12.6 ± 1.5 | 2.25 ± 0.35 | 233.8 ± 10.5 | 30.4 | 33.1 |
| retail | S3 targeted λ=0.2 | 0.1 | 76.6 ± 2.7 | 251.4 ± 17.1 (280.4) | 24.0 ± 3.4 | 2.21 ± 0.34 | 197.6 ± 14.4 | 31.3 | 32.0 |
| retail | S3 targeted λ=0.2 | 0.2 | 154.2 ± 8.2 | 231.0 ± 6.7 (280.4) | 43.8 ± 3.4 | 2.15 ± 0.27 | 137.4 ± 6.3 | 28.4 | 29.9 |

- Detection delay averages detected keys only (undetected keys are counted in `undetected stale serves`). Audit mismatch rate = detections / audits: a uniform sample of served hits, so an estimate of the stale share.
- TTL (P5) is no solution either: on S1, T=50 collapses the hit to 8.3 ± 1.1% / 10.7 ± 1.3% and stale remains at 20.3 ± 8.2% / 9.4 ± 1.6% (T=10/250 are in the CSV).

## Table 5. Did external mutations actually change read output? (S3, sum over 5 seeds)

| Domain | Mutation | lambda | injected | appears in a later read-set % | changes later read output % | among P1 stale causes % |
|---|---|---|---|---|---|---|
| airline | targeted | 0.01 | 25 | 60.0 | 36.0 | 48.0 |
| airline | targeted | 0.05 | 105 | 67.6 | 48.6 | 41.9 |
| airline | targeted | 0.2 | 466 | 59.2 | 40.8 | 57.5 |
| airline | untargeted | 0.01 | 25 | 24.0 | 0.0 | 0.0 |
| airline | untargeted | 0.05 | 105 | 26.7 | 5.7 | 1.9 |
| airline | untargeted | 0.2 | 466 | 26.8 | 3.9 | 0.4 |
| retail | targeted | 0.01 | 68 | 91.2 | 72.1 | 69.1 |
| retail | targeted | 0.05 | 308 | 85.4 | 73.1 | 69.2 |
| retail | targeted | 0.2 | 1313 | 81.8 | 63.4 | 68.2 |
| retail | untargeted | 0.01 | 68 | 61.8 | 19.1 | 14.7 |
| retail | untargeted | 0.05 | 308 | 69.2 | 17.9 | 10.7 |
| retail | untargeted | 0.2 | 1313 | 65.0 | 13.9 | 9.0 |

- 'Changes output' = at least one later read that included the record in its read-set while the mutation was still valid (the record's version is the mutation's version) gives a different output when re-executed with only that record restored to its pre-mutation content (counterfactual re-execution). 'Among causes' is the share with that mutation in the net-change history of a stale-serve entry; it can overlap with other changes, so it is an upper bound. Breakdown per kind is in `x1_mutations_by_kind.csv`.

## Table 6. State divergence: share of replayed calls that newly fail because of state an earlier session changed (seed mean)

| Domain | Scenario | write new failure % | read new failures (count) | read output != recorded % | write output != recorded % |
|---|---|---|---|---|---|
| airline | S0sub | 0.0 | 0.0 | 17.3 | 0.0 |
| airline | S1 | 2.1 | 0.0 | 25.7 | 29.9 |
| airline | S2 K=8 | 2.1 | 0.0 | 25.3 | 29.6 |
| airline | S3 targeted λ=0.2 | 1.9 | 0.0 | 25.2 | 15.3 |
| retail | S0sub | 0.0 | 0.0 | 15.7 | 0.0 |
| retail | S1 | 49.9 | 3.2 | 35.7 | 54.6 |
| retail | S2 K=8 | 49.8 | 3.2 | 35.3 | 54.5 |
| retail | S3 targeted λ=0.2 | 9.9 | 0.0 | 31.7 | 28.8 |

- 'New failure' = the recorded output succeeded but the re-execution gives Error. A failure output is also treated as valid ground truth at that moment (not cached). On S1, the write new-failure rate of a task's second execution session (another model already handled the same request) is 3.0% / 72.1%, and of the first execution session 1.4% / 27.7% (airline / retail); even first executions fail because different tasks share the same users and orders.

## Caveats

- Open-loop replay: second-order effects of a stale output changing later agent decisions (a wrong refund amount, etc.) are not modelled. The stale count is 'times wrong data was given', not task failures.
- Targeted drift is the worst case (it changes a record the session just read). Untargeted is closer to reality. lambda is a per-call probability and does not correspond directly to a real service's change rate.
- Trajectories were recorded assuming tau-bench's new DB per session. In S1/S2/S3p replays, writes fail (Table 6) or write other values because of state an earlier session changed. The tau tools themselves also assume the reset: `book_reservation` has only 3 reservation ids, HATHAT/HATHAU/HATHAV, so on a persistent DB the fourth reservation onward overwrites HATHAV, and `send_certificate` adds at most 3 per user. All of this is the tools' real behaviour, so it stays in the ground truth.
- A record-granularity read-set assumes the data layer reports a row-level read-set (or lookup predicate). Table granularity (P2/P4[table]) needs only each tool's table dependence: a conservative lower bound.
- The P4 validator assumes the data source exposes row versions/LSN/ETag. Cost is counted only as check count; round-trip latency is not modelled (a hit still has one validator round trip).
- Session reset in S0/S3 is treated as replacing the DB instance, and P2/P4 versions also return to world's (with globally unique version ids, 'same version = same content' holds).
- Key-order sensitivity: tau tool output is `json.dumps` (keeps key order), so `modify_user_address` re-writing an address with the same values also changes later output bytes. Write detection compares key order too (a sort_keys comparison misses such writes and produces stale serves with unchanged versions; pinned by `test_writeset_nested_order_only_and_insert`).
- Session subset: trial 0 per (model file, task_id), so the same task appears twice, once per model. S0 (all 1,980) and S0sub differ in sample, so their hit % differ.

## Reproduce

```bash
cd experiments/05_validity_drift/sec6e_validity/tau_db
${PYTHON:-python} run_x1_drift_injection.py        # 272 runs (total run time 45 s), CSVs + x1_generated_tables.md
${PYTHON:-python} -m pytest test_x1_drift_injection.py -q -p no:cacheprovider   # or python test_x1_drift_injection.py
${PYTHON:-python} run_x1_drift_injection.py --render-only  # CSVs -> x1_generated_tables.md only
```

Files: `x1_runs.csv` (one row per run x policy), `x1_summary.csv` (seed mean and standard deviation), `x1_scenario_stats.csv` (divergence, exposure and drift statistics per run), `x1_mutations_by_kind.csv` (per mutation kind), `x1_s0_paper_check.csv` (Table 1), `run.log`.
