# Results

| Directory | Contents | In git |
|---|---|---|
| `processed/` | The values the paper was drawn from, one directory per paper item | Yes |
| `raw/` | Per-run records of each campaign, about 2 GB | No, distributed as a separate archive |

## Raw records

Unpack the archive from the repository root:

```bash
tar xzf twinhash_raw_records.tar.gz    # creates results/raw/
```

Keep the file modification times that `tar` restores. `build_replay_tables.py` uses them to
skip energy logs left over from an earlier run. Set `TWINHASH_RAW` to read the records from
another location.

Campaign names are the ones used when the runs were collected. `processed/` values
cite them in their `source` columns.

Some campaigns collected more repetitions after the paper's values were fixed. Scripts
that depend on this state how many repetitions they count.

## Comparing a regeneration

Scripts write to `results/processed/` unless `TWINHASH_PROCESSED` points elsewhere.
`experiments/run_all.sh` sets it to `temp/regen/all`, which leaves these files untouched.

```bash
make regen
make compare
```

The comparison reports files as identical, different, or not regenerated. A file is
not regenerated when its source is a live run or has no offline script. See
[known differences](../docs/artifact/known_differences.md).
