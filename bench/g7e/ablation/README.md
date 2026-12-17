# G7e SF1000 host-pin cumulative ablation

Every new G7e host-pinned ablation uses the [NVMe preset](pinned.yaml).
It adds a 900 GiB disk tier to the active SF1000 LRU preset at 95% GPU usage.
All stages keep spill compression enabled, including stages with uncompressed
host pins. The [external file cache policy](../../README.md#external-file-cache-policy)
keeps DuckDB's external file cache off for Sirius.

## Historical runs

The November 23 [BUILD_PROBE-first results](results/20261123/RESULTS.md) and
[type-narrowing-first results](results/20261123-type-first/RESULTS.md) preserve
complete stages, partial sums and allocation failures separately.
The [all-on except compressed pinning case](results/20261123-all-on-uncompressed/RESULTS.md)
keeps the other four switches enabled and makes every pin explicitly uncompressed.
The [compressed-pinning-only case](results/20261123-compressed-pin-only/RESULTS.md)
enables compressed host pins while explicitly disabling the other four switches.
The [compressed-first cumulative results](results/20261123-compressed-first/RESULTS.md)
start with compressed pinning and then add the other four features in turn.

The November snapshots used `26b5caba` and the [original disk-disabled preset](../results/guide-ktls-20261123/configs/cpu-budget-pinned.yaml).
They retain their original settings and timings. The current run uses
`13470d33` with the same `26b5caba` timing harness and `SET threads=24`.

## Stage selection

The cumulative orders follow the
[GB300 study](../../gb300/ablation/RESULTS.md#corrected-build_probe-first-comparison).

The six stages start with all five features off, then cumulatively enable
BUILD_PROBE admission, dynamic filtering, type narrowing, compressed host
pinning, and fused filtering during decode. BUILD_PROBE is disabled with both
build/probe byte limits set to zero; enabling it restores the pinned engine's
defaults. Every other setting stays fixed.

Pass `--order type-first` for the corrected alternative GB300 order: all off,
type narrowing, BUILD_PROBE admission, dynamic filtering, compressed pinning,
then fused filtering. The default is `--order build-first`. All other settings,
pin controls and process boundaries are identical. A new output directory
preserves the earlier order's measurements.

Pass `--order compressed-first` for five cumulative stages: compressed host
pinning alone, then type narrowing, BUILD_PROBE, dynamic filtering and fused
scan/filter. Every stage compresses only `lineitem` and `orders` using the same
plans. The baseline is measured again in a fresh stage engine; no all-off stage
is rerun. Use a new output directory to preserve previous studies. Effects are
conditional on the enabled features, and a single pass cannot establish a
benefit from the order of enabling them.

Pass `--all-on-uncompressed` to run a single additional case: type narrowing,
BUILD_PROBE, dynamic filtering and fused scan/filter enabled, with every host
pin explicitly using `compression=false` (GB300 stage 7). Its effective YAML
matches the all-on compressed stage; only the per-call pin compression policy
differs. The fused switch remains enabled, but there is no compressed pinned
input for fused decode to operate on. Use a new output directory. Compare only
matching completed queries if raw pins exceed host capacity.

Pass `--compressed-pin-only` for a single stage with only compressed host
pinning enabled (GB300 stage 6). Type narrowing, BUILD_PROBE, dynamic filtering
and fused scan/filter are explicitly disabled. This uses the all-off stage's
YAML, with only `lineitem` and `orders` pinned using `compression=true` and the
same checked Simpatico plans; every other table pin is explicitly uncompressed.
The two standalone case flags are mutually exclusive.

As on GB300, each stage starts one fresh engine, clears caches at startup, and
runs Q1–Q22 once. Each query pins only its referenced host columns, executes,
then unpins. Pin/unpin time is excluded; no warmup runs. There are no resets
between queries within a stage. The adapter uses the harness's inert default
grouped ordering without `--profile` or `--mode` overrides, so YAML is not
rewritten. This stage-level lifecycle is specific to the ablation; the regular
G7e hot/pinned reproducer still starts a fresh engine for each query pair.

When compressed pinning is off, every pin call explicitly sets
`compression=false`. When it is on, only `lineitem` and `orders` use
`compression=true` with the checked Simpatico plans. The global pin-compression
setting stays false. The runner records SQL and native pin evidence.

## Run the compressed-pinning-only case

Stage a byte-identical SF1000 mirror from the instance's own S3 region on
local NVMe. Load kTLS and prepare a writable spill directory on the instance
store. Leave at least 900 GiB free **after** staging. The runner checks the
spill mount, backing device model and free space before timing. It rejects
EBS. It also verifies the bucket region, object inventory and every staged
file's SHA256, reading the S3 object when the manifest only lists file sizes.
Queries run against pinned host data.

Use a built `13470d33` engine and a complete `26b5caba` timing harness directory.
Run from the benchmark checkout with the engine's Pixi environment.

```bash
mkdir -p /mnt/datasets/spill/sf1k-pinned-ablation
ENGINE=/path/to/built-sirius-13470d33
pixi run --locked --manifest-path "$ENGINE/pixi.toml" python "$PWD/bench/g7e/ablation/run.py" \
  --source-dir "$ENGINE" \
  --harness-dir /path/to/sirius-26b5caba/test/tpch_performance \
  --compressed-pin-only \
  --input s3://same-region-bucket/datasets/tpch_sf1000_regenerated/ \
  --host-input /mnt/datasets/pinned-inputs/sf1000 \
  --references /path/to/independent-cpu-answers \
  --output /path/to/new-ablation-output
```

Replace `--compressed-pin-only` with `--order compressed-first` to run all
five cumulative stages. Omitting `--harness-dir` selects the older `26b5caba`
engine with its own harness and the same active NVMe preset.

`--dry-run` prints the selected protocol without AWS or GPU access. Real runs
belong in detached tmux. Each stage has the GB300 study's 600-second wall limit,
including pinning. Errors and partial timings are retained, and later stages
continue. A failed or incomplete stage never receives a full-suite sum.
Independent CPU checks follow all timed stages; Q3/Q18 permit legal LIMIT ties.
The output includes exact source/effective YAMLs, session SQL, pin audits,
events, answers, full native logs, Quent profiles, per-query CSV and stage sums.

After an interruption, `--resume` reuses every ended worker, including failed
ones. It checks the engine commit, preset hash, dataset manifest, inventory,
local input hashes and retained stage configs. Use a new output directory
when changing settings. For cumulative runs, `diagnose.py` runs separate
untimed checks of the join and decode paths.
