# TPC-H dispatches with FE file splits

Captured from Doris FE 4.1.4 with sql/session.sql plus `file_split_size = 0`,
`file_split_size_on_be = 67108864` (the 4.1.4 defaults) and `file_split_size_on_fe = 33554432`
(32 MB, so SF1's 162 MB lineitem file arrives as five byte ranges), dataset /tmp/tpch-sf1
(SF1 parquet), translate-only. Same layout as `../tpch/`.

| query | lineitem reads | file ranges | ranges in the whole-file capture |
|---|---|---|---|
| q06 | 1 | 5 | 1 |
| q18 | 2 | 13 | 4 |
| q21 | 3 | 19 | 6 |

The FE sends each file's ranges out of order, every one with its `file_size` and a
`target_split_size` (64 MB) for the BE to cut further. A single backend receives every range of
a file, so `tests/corpus.rs` checks that each of these dispatches translates to the same
Substrait plan as its whole-file capture in `../tpch/`.
