# weather-4cn

Four of the 7 fragment instances a StarRocks 4.1.3 FE sent to 4 Sirius CNs for one `GROUP BY`
over Parquet files, recorded from one run: the ones the CN's exchange-mode tests replay.

## Query

```sql
SET parallel_exchange_instance_num = 2;
SELECT RainToday, count(*) FROM FILES("path" = "file:///tmp/aocsa-plans/big/part-*.parquet", "format" = "parquet") GROUP BY RainToday;
```

Every other session variable had the FE's default. `/tmp/aocsa-plans/big/part-*.parquet` matches 4 files.

## Instances

"FE instance" is the number before the dash in the scheduler's `INSTANCE(3-F00#0)`, which the
fragment carries as `backend_num`. Each CN is one `sirius-starrocks-cn` process on 127.0.0.1.

| fixture | FE instance | fragment instance id | CN | BE id | heartbeat port | brpc port |
|---|---|---|---|---|---|---|
| `gather.bin` | 0 | `01a233c9-b718-7221-87e0-a4f64225fd6a` | cn1 | 10002 | 9150 | 8160 |
| `merge-1.bin` | 2 | `01a233c9-b718-7221-87e0-a4f64225fd6c` | cn1 | 10002 | 9150 | 8160 |
| `leaf-0.bin` | 3 | `01a233c9-b718-7221-87e0-a4f64225fd6d` | cn3 | 10001 | 9350 | 8360 |
| `leaf-1.bin` | 4 | `01a233c9-b718-7221-87e0-a4f64225fd6e` | cn1 | 10002 | 9150 | 8160 |
