# GB300 SF1000 host-pinned ablation on Sirius main `13470d33`

Run on December 17, 2026 with source `13470d33b90ec4f23063854fa9dd5f47139c513c`,
one GB300 GPU in CDMM driver mode, CPU performance governor, and the SF1000
Parquet dataset. Each stage ran Q1–Q22 once in a fresh process with per-query
host pinning and the saved GB300 pin config. The external DuckDB file cache and
CPU fallback were off. Timings exclude pin and unpin. Only `lineitem` and
`orders` used Simpatico compression after stage 21.

| Stage | Optimization added | 22-query time | Change from previous |
| ---: | :--- | ---: | ---: |
| 21 | All five off | 21.484 s | — |
| 22 | + Compression | 11.640 s | −45.8% |
| 23 | + Type narrowing | 10.800 s | −7.2% |
| 24 | + Adaptive Join (BUILD_PROBE admission) | 9.674 s | −10.4% |
| 25 | + Dynamic filter | 8.189 s | −15.3% |
| 26 | + Operating on compressed data (filtered decode) | 6.703 s | −18.1% |

The all-on total is 68.8% lower than the all-off total (3.21× throughput by
inverse summed query time). These are cumulative, order-dependent increments
from one pass per stage, not independent feature effects. The
[exact totals](results/main13470-compressed-first-20261217/summary.csv),
[per-query timings](results/main13470-compressed-first-20261217/per-query.csv),
and [run manifest](results/main13470-compressed-first-20261217/manifest.json)
are saved in this PR. Full logs remain on the GB300 machine at the path in
the manifest.

All six stages exited successfully and used Sirius GPU plans for all 22
queries. The all-off stage had no compressed pin calls; each later stage made
29 explicit `compression=true` calls. Every query returned the same rows as
the baseline; Q11 differed only in the order of tied rows. Separate untimed
diagnostics logged two BUILD_PROBE selections in Q3, two dynamic-filter
publications in Q3, and 32 applied filtered decodes in Q6.

Run the [reproduction wrapper](reproduce_main13470.sh) with `RUNTIME_ROOT`
pointing to the built checkout at the commit above. It checks the extension
checksum, governor, and dataset before running, then writes a new output
directory. Override `ABLATION_OUTPUT` to choose that directory. Its default
output path is the original run name, so set `ABLATION_OUTPUT` for repeats.
