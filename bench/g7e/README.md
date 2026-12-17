# G7e.8xlarge benchmarks

New Sirius runs must use **DuckDB external file cache OFF**; standalone DuckDB
runs keep it **ON**. See the [benchmark-wide policy](../README.md#external-file-cache-policy). Historical results retain their original cache settings.

Active **guide-derived presets** set GPU `usage_limit_fraction` to **0.95**
at every scale. The [November 23 configs](results/guide-ktls-20261123/configs/)
retain their measured limits. The runner selects one fixed preset per scale and profile.

| Scale | Guide preset | Session threads |
| --- | --- | ---: |
| SF100 / SF300 | CPU-budget | Engine default |
| SF1000 | CPU-budget | 24 |
| SF3000 / SF10000 | SF10000 balanced-large-scans | 24 |

Cold uses the updated guide YAML. Hot uses its corresponding LRU copy.
For SF3000/SF10000, eviction is the only YAML difference. Host-pinned uses the
hot YAML with explicit per-query host pinning. Exact files and detailed
instructions are in [guide-26b5caba](guide-26b5caba/README.md).

## Reproduce

Use a separate engine checkout built at
`13470d33b90ec4f23063854fa9dd5f47139c513c` with the original timing harness
from `26b5caba` and same-region S3 data.

```bash
bash bench/g7e/replay.sh 3000 cold \
  --source-dir /path/to/built/sirius-13470d33 \
  --harness-dir /path/to/sirius-26b5caba/test/tpch_performance \
  --input s3://YOUR_SAME_REGION_BUCKET/datasets/tpch_sf3000_regenerated/ \
  --iterations 1 --dry-run

bash bench/g7e/replay.sh 3000 hot \
  --source-dir /path/to/built/sirius-13470d33 \
  --harness-dir /path/to/sirius-26b5caba/test/tpch_performance \
  --input s3://YOUR_SAME_REGION_BUCKET/datasets/tpch_sf3000_regenerated/ \
  --iterations 2 --dry-run
```

Remove `--dry-run` to execute. Both this entry point and `bench/replay.sh g7e`
invoke the same reproducer. The wrapper's profile chooses cold/hot/host-pinned
behavior; it passes `--mode` to `performance_test.py`, not the harness's
`--profile` option. Source YAML is preserved; effective copies add only Quent.

Cold uses a fresh engine and cleared OS/Sirius caches for every measurement.
Hot and pinned use a fresh engine per query, retaining it and its cache between
the two measurements. There is no extra warmup. The reproducer verifies the
actual EC2 and bucket regions, dataset manifest, kTLS and local NVMe spill
storage. It never provisions, stops or terminates instances. Pinned additionally
requires an existing byte-verified local mirror; see the detailed instructions.

## Results

The [December 16 guide results](results/guide-ktls-20261216/README.md) cover
13 cold, hot and host-pinned configurations on `13470d33` at 95% GPU usage.
The snapshot includes all 550 validated timings, 25 complete Q1–Q22 sums,
the measured presets and a comparison with November. SF10000 cold and hot
had best complete sums of 1,532.735593 s and 1,620.053409 s.

The [November 23 guide results](results/guide-ktls-20261123/README.md) contain the
best complete CPU-validated sums from SF100 through SF10000, both contributing
iterations, exact config hashes and retained archive checksums. SF3000 cold is
362.445844 s; hot sums are 371.765623 / 273.535501 s.

The [SF1000 host-pin ablation](ablation/README.md) enables a 900 GiB local NVMe
spill tier for every stage, including `--compressed-pin-only`. Its
[dedicated preset](ablation/pinned.yaml) leaves the regular hot and pinned runs
unchanged. The [November 23 study](ablation/results/20261123/RESULTS.md)
follows the corrected GB300 study's stage-level process lifecycle. It saves
complete-stage sums, per-query results, exact configs and the earlier stages'
host-pin allocation failures; failed stages are not assigned suite sums.
The [type-narrowing-first order](ablation/results/20261123-type-first/RESULTS.md)
is saved separately with the same base configuration and process protocol.

The [December 16 SF10k spilling study](device-spill-ablation/results/20261216-main13470d33/RESULTS.md)
compares 32 GiB, 64 GiB and the 96 GB preset at 95% usage on `13470d33`.
The [reproducer](device-spill-ablation/README.md#december-16-study-on-13470d33)
plans two cold passes per case and stops only the affected case after a
terminal OOM. The earlier single-pass study on `26b5caba` has its own
feasibility gate and remains available in the same directory.

The older custom presets and historical custom-config snapshots are retained
locally outside this guide-only publication. The selected table and reproducer
refer to the same guide-derived configuration family and process protocol.
