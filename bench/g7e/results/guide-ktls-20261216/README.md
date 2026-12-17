# London G7e TPC-H results, December 16, 2026

All 550 timings passed independent CPU answer checks across 13 configurations on a London `g7e.8xlarge`. Each pass sums Q1–Q22 in seconds. The selected time is the lowest complete pass sum for each scale and profile. SF3000 cold had one pass. All other cases had two.

| Scale | Profile | Pass 1 (s) | Pass 2 (s) | Best sum (s) | November 23 (s) | Time change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | cold | 47.279 | 40.773 | 40.773 | 37.474 | +8.80% |
| 100 | hot | 43.427 | 10.554 | 10.554 | 8.719 | +21.05% |
| 100 | pinned | 29.571 | 2.555 | 2.555 | 2.692 | -5.07% |
| 300 | cold | 62.041 | 58.229 | 58.229 | 53.731 | +8.37% |
| 300 | hot | 58.565 | 18.304 | 18.304 | 16.497 | +10.95% |
| 300 | pinned | 13.721 | 7.150 | 7.150 | 7.642 | -6.44% |
| 1000 | cold | 160.051 | 127.237 | 127.237 | 118.017 | +7.81% |
| 1000 | hot | 125.321 | 46.850 | 46.850 | 45.809 | +2.27% |
| 1000 | pinned | 36.322 | 24.799 | 24.799 | 26.244 | -5.51% |
| 3000 | cold | 359.513 | — | 359.513 | 362.446 | -0.81% |
| 3000 | hot | 368.359 | 276.126 | 276.126 | 273.536 | +0.95% |
| 10000 | cold | 1,553.560 | 1,532.736 | 1,532.736 | 1,906.310 | -19.60% |
| 10000 | hot | 1,658.721 | 1,620.053 | 1,620.053 | 2,048.194 | -20.90% |

Negative changes mean shorter execution times. The [November 23 snapshot](../guide-ktls-20261123/README.md) used a different engine revision and cache settings, so the comparison cannot isolate the effect of the GPU usage limit.

## Measurement protocol

The [measured runner](https://github.com/bwyogatama/sirius/tree/5df2bd8c7c2d4c561da3be03031e00d51f4154a9/bench/g7e) used Sirius `13470d33` with the `26b5caba` timing harness. All [five presets](configs/) used a 0.95 GPU usage limit. The [SF100 and SF300 session](sf100-300.sql) used the default thread count. The [larger scales](sf1000-10000.sql) used 24 threads. All workers disabled the DuckDB external file cache and CPU fallback. The query timeout was 1,800 seconds.

Cold runs cleared caches and started a fresh process for each query in each pass. Hot and host-pinned runs used a fresh process per query and executed that query twice before advancing. The two pass columns represent the first and second executions of each query. Pinning occurred once per query outside the timer. There were no warmup queries.

Cold and hot read from same-region S3 using kTLS. Host-pinned runs used verified local NVMe copies of the same S3 files through SF1000. SF100, SF300 and SF1000 had disk spilling disabled. SF3000 and SF10000 used a 1 TiB local NVMe spill tier. The separate host-pinning ablation uses its own preset.

## Saved evidence

[Selected sums](summary.csv) · [Every pass](iteration-sums.csv) · [Per-query timings](per-query.csv) · [Run manifest](manifest.json) · [Reproduction instructions](../../guide-26b5caba/README.md)

The manifest records the engine and harness revisions, selected pass, config and session hashes, dataset fingerprints and the checksum of the locally retained logs and Quent archive. All 13,378 archived files were checked before publication.
