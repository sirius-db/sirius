# GB300 TPC-H profiles on Sirius main `13470d33`

Measured on 2026-12-16 with Sirius main
`13470d33b90ec4f23063854fa9dd5f47139c513c`, extension SHA-256
`8da24f5aab2a5b7102e5db66a61eaf065d7e02b69744421211e42dd7de667e1f`,
the GB300 `performance` CPU governor, the saved GB300 configs, and the same
TPC-H Parquet datasets under `/mnt/datasets` as the spill sweeps. DuckDB's
external file cache and CPU fallback were off. Query time excludes pinning,
unpinning, cache reset, extension load, and other setup.

| Scale | Cold, iterations 1 / 2 (s) | Hot, iterations 1 / 2 (s) | Host-pinned (s) |
| ---: | ---: | ---: | ---: |
| 100 | 8.323 / 8.355 | 4.288 / 3.568 | 11.529 first; 1.294 repeat |
| 300 | 17.329 / 17.295 | 9.661 / 8.467 | 2.430 |
| 1000 | 48.644 / 48.601 | 28.083 / 23.819 | 7.702 |
| 3000 | 141.509 / 141.542 | 94.751 / 69.337 | 20.790 |
| 10000 | 501.222 / 502.377 | 481.814 / 442.736 | See host-pin attempt below |

All 14 standard profiles completed all 22 GPU queries per iteration: two
iterations each for cold and hot at all five scales, and one host-pinned
iteration at SF100 through SF3000. Cold uses a fresh Sirius process per query
iteration and asks the OS to discard cached local dataset pages before each
worker. Hot uses one process for each scale, with SF10000 Q10 in a separate
process using its saved 8 GiB build-hash-table config. Pinned uses per-query
host pinning and the explicit Simpatico plans for `lineitem` and `orders`;
other tables pin uncompressed. Its input pinning time is outside the query
timing. The SF10000 cold Q10 special config also completed both iterations.

The first SF100 host-pinned run was an outlier, totaling 11.529 s across 22
queries. A second, independent run with identical source, binary, config, and
benchmark hashes totaled 1.294 s. Both runs and their per-query timings are
preserved. The difference is concentrated in Q1, Q3, Q4, Q6, Q7, and Q12;
this record does not assign a cause or silently replace the first result.

Exact per-query timings, summaries, and provenance for every profile are under
[`main13470-cacheoff-20261216/`](main13470-cacheoff-20261216/). Full worker
logs and effective YAMLs remain in the measurement checkout at
`test_datasets/gb300-main13470-rerun-20261216/tpch/`. These results are new
snapshots; the [historical selected results](README.md) remain intact and used
a different Sirius revision and, for cold, a different process protocol.

## SF10000 host-pin attempt

The [standalone attempt](../retry_sf10k_host_pin_main13470.sh) used the saved
450 GiB pinned config, host-tier per-query pinning, and explicit Simpatico
plans for `lineitem` and `orders`. It failed during the first `lineitem` pin
for Q1, before any query timing. The host pool reported a 449.438 GiB peak;
the failing allocation asked for 48 blocks of 64 MiB when only one block was
free. Exit code was 1. The [run log](main13470-cacheoff-20261216/sf10000/pinned-attempt/run.log),
[Sirius log](main13470-cacheoff-20261216/sf10000/pinned-attempt/sirius.log),
and [exit status](main13470-cacheoff-20261216/sf10000/pinned-attempt/exit-code)
are saved in the PR. There is no complete SF10000 host-pinned timing with this
config. Physical RAM was available again after process exit; the failure was
the configured fixed-size host resource reaching its limit.
