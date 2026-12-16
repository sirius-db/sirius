# SF10k cold spilling study · London g7e.8xlarge

On December 15–16, 2026, only the configuration with both proactive spilling
and compression completed both passes at all three budgets. With proactive
spilling enabled, compression reduced the mean Q1–Q22 sum by **9.84%** at
64 GiB and **10.20%** at the 96 GB preset. At 32 GiB the uncompressed
case stopped at Q13, so there is no complete baseline for a percentage.

[Reproduce the study](../../README.md#december-16-study-on-13470d33) ·
[Full precision CSV](ablation.csv) · [Nine configurations](configs/) ·
[Session SQL](session.sql) · [Build and archive hashes](provenance.json)

| GPU budget | Proactive spilling | Spill compression | Pass 1 (s) | Pass 2 (s) | Mean (s) |
| --- | --- | --- | --- | --- | --- |
| 32 GiB | OFF | OFF | Q9 OOM (420.986 partial) | Skipped | — |
| 32 GiB | ON | OFF | Q13 OOM (860.994 partial) | Skipped | — |
| 32 GiB | ON | ON | 1,902.016 | 1,795.787 | 1,848.901 |
| 64 GiB | OFF | OFF | >3,418.067 | >3,339.278 | >3,378.672 |
| 64 GiB | ON | OFF | 1,784.300 | 1,974.791 | 1,879.545 |
| 64 GiB | ON | ON | 1,716.229 | 1,672.979 | 1,694.604 |
| 96 GB preset (0.95) | OFF | OFF | >3,299.227 | Q9 OOM (407.982 partial) | — |
| 96 GB preset (0.95) | ON | OFF | 1,789.361 | 1,764.945 | 1,777.153 |
| 96 GB preset (0.95) | ON | ON | 1,529.014 | 1,662.849 | 1,595.932 |

Each total sums Q1–Q22. A timeout contributes a lower bound of >1,800 seconds. The 64 GiB baseline mean is also a lower bound. A terminal OOM stopped the case, so partial sums include only validated queries and have no full-suite mean.

The **96 GB both-off** first pass combines the original Q1–Q8 (412.147457 s) with the resumed Q9 timeout and Q10–Q22 (1,087.079762 s). The 21 validated timings sum to 1,499.227219 s. Including Q9 puts the total above 3,299.227219 s. The original Q9 attempt and the second pass both ended in OOM. The [retry record](retry-96-off-off.csv) retains all attempts.

All nine cases use Sirius `13470d33`, same-region S3, kTLS, local NVMe spill, DuckDB external file cache off and a fresh engine with cleared caches for each query. The 96 GB preset uses a 0.95 GPU usage fraction and a 0.85 reservation fraction. Reactive spilling remains available in all cases.

The CSV contains 311 validated timings across 18 planned passes, three timeouts,
three terminal OOMs and 79 skipped measurements. The replaced Q9 failure
appears only in the retry record. The 96 GB Q9 logs showed pinned host
staging allocation failures in the S3 reader during both new attempts.
The resumed attempt timed out during retries. The second pass exhausted
100 retries at GPU_SCAN. Neither failure has a successful runtime.

The four source archive receipts identify the underlying runs. The December 15
no-proactive archive also contains an earlier 0.85 run that is excluded here.
The original raw logs, Quent traces and answer files remain in the archives.

A has both features off. B enables proactive spilling only. C enables both.

## 32 GiB in seconds

| Query | A pass 1 | A pass 2 | B pass 1 | B pass 2 | C pass 1 | C pass 2 |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | 53.177 | Skipped | 53.615 | Skipped | 52.470 | 53.067 |
| Q2 | 9.085 | Skipped | 8.897 | Skipped | 9.272 | 9.193 |
| Q3 | 56.021 | Skipped | 63.372 | Skipped | 58.186 | 57.962 |
| Q4 | 30.299 | Skipped | 31.682 | Skipped | 31.033 | 31.236 |
| Q5 | 67.102 | Skipped | 72.369 | Skipped | 68.901 | 68.801 |
| Q6 | 41.255 | Skipped | 41.965 | Skipped | 41.851 | 41.873 |
| Q7 | 77.314 | Skipped | 76.323 | Skipped | 99.385 | 76.873 |
| Q8 | 86.732 | Skipped | 93.135 | Skipped | 88.883 | 91.141 |
| Q9 | OOM | Skipped | 301.030 | Skipped | 244.260 | 164.671 |
| Q10 | Skipped | Skipped | 63.861 | Skipped | 63.729 | 62.845 |
| Q11 | Skipped | Skipped | 9.824 | Skipped | 8.227 | 8.231 |
| Q12 | Skipped | Skipped | 44.922 | Skipped | 45.454 | 45.462 |
| Q13 | Skipped | Skipped | OOM | Skipped | 267.850 | 270.678 |
| Q14 | Skipped | Skipped | Skipped | Skipped | 60.413 | 61.718 |
| Q15 | Skipped | Skipped | Skipped | Skipped | 59.608 | 59.013 |
| Q16 | Skipped | Skipped | Skipped | Skipped | 9.597 | 9.495 |
| Q17 | Skipped | Skipped | Skipped | Skipped | 50.296 | 49.789 |
| Q18 | Skipped | Skipped | Skipped | Skipped | 376.498 | 370.501 |
| Q19 | Skipped | Skipped | Skipped | Skipped | 70.052 | 70.197 |
| Q20 | Skipped | Skipped | Skipped | Skipped | 66.230 | 65.999 |
| Q21 | Skipped | Skipped | Skipped | Skipped | 112.713 | 110.404 |
| Q22 | Skipped | Skipped | Skipped | Skipped | 17.110 | 16.638 |
| Sum or outcome | Q9 OOM (420.986 partial) | Skipped | Q13 OOM (860.994 partial) | Skipped | 1,902.016 | 1,795.787 |

## 64 GiB in seconds

| Query | A pass 1 | A pass 2 | B pass 1 | B pass 2 | C pass 1 | C pass 2 |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | 52.943 | 52.143 | 53.064 | 52.750 | 52.974 | 53.064 |
| Q2 | 9.781 | 9.949 | 9.622 | 9.231 | 9.224 | 9.128 |
| Q3 | 54.093 | 53.657 | 56.903 | 56.328 | 54.686 | 55.000 |
| Q4 | 30.281 | 30.799 | 30.840 | 30.311 | 31.040 | 30.981 |
| Q5 | 79.196 | 65.666 | 66.856 | 66.634 | 64.865 | 64.136 |
| Q6 | 42.138 | 41.602 | 41.514 | 41.897 | 41.663 | 41.466 |
| Q7 | 72.673 | 81.486 | 86.155 | 102.549 | 75.092 | 73.525 |
| Q8 | 85.314 | 85.054 | 85.834 | 89.807 | 85.879 | 86.737 |
| Q9 | >1800 | >1800 | 190.678 | 187.842 | 254.295 | 222.535 |
| Q10 | 61.629 | 61.137 | 61.522 | 61.799 | 61.700 | 60.564 |
| Q11 | 8.199 | 8.070 | 8.368 | 8.193 | 8.321 | 8.235 |
| Q12 | 44.964 | 45.154 | 45.132 | 45.132 | 45.282 | 45.034 |
| Q13 | 134.025 | 62.433 | 66.120 | 236.038 | 162.951 | 160.188 |
| Q14 | 58.164 | 58.478 | 70.435 | 70.213 | 59.586 | 58.809 |
| Q15 | 55.378 | 55.248 | 54.955 | 56.112 | 55.977 | 55.061 |
| Q16 | 8.568 | 9.033 | 8.834 | 9.312 | 8.693 | 9.158 |
| Q17 | 51.407 | 50.269 | 50.254 | 49.450 | 50.199 | 50.189 |
| Q18 | 518.937 | 518.492 | 526.658 | 540.716 | 335.388 | 330.664 |
| Q19 | 69.375 | 69.762 | 70.339 | 69.453 | 69.399 | 69.698 |
| Q20 | 65.321 | 66.146 | 69.354 | 64.796 | 66.579 | 66.018 |
| Q21 | 98.266 | 98.010 | 112.284 | 110.118 | 104.727 | 103.872 |
| Q22 | 17.412 | 16.690 | 18.578 | 16.109 | 17.709 | 18.917 |
| Sum or outcome | >3,418.067 | >3,339.278 | 1,784.300 | 1,974.791 | 1,716.229 | 1,672.979 |

## 96 GB preset (0.95) in seconds

| Query | A pass 1 | A pass 2 | B pass 1 | B pass 2 | C pass 1 | C pass 2 |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | 53.972 | 54.020 | 53.072 | 53.350 | 52.814 | 52.611 |
| Q2 | 9.702 | 9.216 | 9.245 | 9.256 | 8.916 | 9.024 |
| Q3 | 53.890 | 54.368 | 56.042 | 54.426 | 54.049 | 54.036 |
| Q4 | 30.720 | 30.356 | 31.689 | 31.825 | 31.213 | 31.324 |
| Q5 | 63.524 | 62.929 | 66.183 | 67.131 | 64.536 | 64.632 |
| Q6 | 41.272 | 41.354 | 40.506 | 41.247 | 41.467 | 41.035 |
| Q7 | 72.798 | 70.197 | 71.079 | 71.569 | 70.354 | 71.763 |
| Q8 | 86.268 | 85.544 | 85.432 | 86.660 | 86.942 | 86.465 |
| Q9 | >1800 | OOM | 206.132 | 185.165 | 136.181 | 261.259 |
| Q10 | 62.207 | Skipped | 60.948 | 61.315 | 61.916 | 60.819 |
| Q11 | 8.353 | Skipped | 8.421 | 8.173 | 8.634 | 8.208 |
| Q12 | 45.416 | Skipped | 45.526 | 44.764 | 45.325 | 45.734 |
| Q13 | 66.706 | Skipped | 90.296 | 80.842 | 133.387 | 145.554 |
| Q14 | 58.027 | Skipped | 60.985 | 61.550 | 57.396 | 58.146 |
| Q15 | 55.303 | Skipped | 54.951 | 55.702 | 56.148 | 55.749 |
| Q16 | 8.733 | Skipped | 9.166 | 8.914 | 8.582 | 8.694 |
| Q17 | 52.142 | Skipped | 49.855 | 49.524 | 49.978 | 49.005 |
| Q18 | 482.485 | Skipped | 528.817 | 538.444 | 311.053 | 309.628 |
| Q19 | 70.518 | Skipped | 69.261 | 70.251 | 69.928 | 69.562 |
| Q20 | 65.086 | Skipped | 67.881 | 65.441 | 65.646 | 65.341 |
| Q21 | 96.967 | Skipped | 105.619 | 102.302 | 98.188 | 96.898 |
| Q22 | 15.137 | Skipped | 18.257 | 17.093 | 16.362 | 17.363 |
| Sum or outcome | >3,299.227 | Q9 OOM (407.982 partial) | 1,789.361 | 1,764.945 | 1,529.014 | 1,662.849 |
