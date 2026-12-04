# Results

| Directory | Contents | In git |
|---|---|---|
| `processed/` | The values the paper was drawn from, one directory per paper item | Yes |
| `raw/` | Per-run records of each campaign, about 2 GB | No, archived on [Zenodo](https://doi.org/10.5281/zenodo.24808839) |

## Raw records

The archive is on Zenodo: https://doi.org/10.5281/zenodo.24808839. Download it, check it,
and unpack it from the repository root:

```bash
curl -L -o twinhash_raw_records.tar.gz \
  "https://zenodo.org/records/24808839/files/twinhash_raw_records.tar.gz?download=1"
echo "d47191dc03728eb2d640b48c99fb97c380dd0f38cc12179b95daa24e5470f868  twinhash_raw_records.tar.gz" \
  | sha256sum -c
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
