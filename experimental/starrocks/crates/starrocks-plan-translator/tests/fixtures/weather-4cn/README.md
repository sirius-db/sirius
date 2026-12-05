# weather-4cn

The 7 fragment instances a StarRocks 4.1.3 FE sent to 4 Sirius CNs for one `GROUP BY` over
Parquet files, recorded from one run. The CN's exchange-mode tests replay them.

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
| `merge-0.bin` | 1 | `01a233c9-b718-7221-87e0-a4f64225fd6b` | cn2 | 10004 | 9250 | 8260 |
| `merge-1.bin` | 2 | `01a233c9-b718-7221-87e0-a4f64225fd6c` | cn1 | 10002 | 9150 | 8160 |
| `leaf-0.bin` | 3 | `01a233c9-b718-7221-87e0-a4f64225fd6d` | cn3 | 10001 | 9350 | 8360 |
| `leaf-1.bin` | 4 | `01a233c9-b718-7221-87e0-a4f64225fd6e` | cn1 | 10002 | 9150 | 8160 |
| `leaf-2.bin` | 5 | `01a233c9-b718-7221-87e0-a4f64225fd6f` | cn0 | 10003 | 9050 | 8060 |
| `leaf-3.bin` | 6 | `01a233c9-b718-7221-87e0-a4f64225fd70` | cn2 | 10004 | 9250 | 8260 |

## EXPLAIN SCHEDULER

`EXPLAIN SCHEDULER` plans the query again. The BE it shows for a merge or gather instance can
differ from the BE that received the instance in the table above.

```
PLAN FRAGMENT 0(F02)
  DOP: 64
  INSTANCES
    INSTANCE(0-F02#0)
      BE: 10001

PLAN FRAGMENT 1(F01)
  DOP: 64
  INSTANCES
    INSTANCE(1-F01#0)
      DESTINATIONS: 0-F02#0
      BE: 10003
    INSTANCE(2-F01#1)
      DESTINATIONS: 0-F02#0
      BE: 10004

PLAN FRAGMENT 2(F00)
  DOP: 64
  INSTANCES
    INSTANCE(3-F00#0)
      DESTINATIONS: 1-F01#0,2-F01#1
      BE: 10001
      SCAN RANGES
        0:FileScanNode
          1. <PLACEHOLDER>
          2. <PLACEHOLDER>
          3. <PLACEHOLDER>
          4. <PLACEHOLDER>
          5. <PLACEHOLDER>
          6. <PLACEHOLDER>
          7. <PLACEHOLDER>
    INSTANCE(4-F00#1)
      DESTINATIONS: 1-F01#0,2-F01#1
      BE: 10002
      SCAN RANGES
        0:FileScanNode
          1. <PLACEHOLDER>
          2. <PLACEHOLDER>
          3. <PLACEHOLDER>
          4. <PLACEHOLDER>
          5. <PLACEHOLDER>
          6. <PLACEHOLDER>
          7. <PLACEHOLDER>
          8. <PLACEHOLDER>
    INSTANCE(5-F00#2)
      DESTINATIONS: 1-F01#0,2-F01#1
      BE: 10003
      SCAN RANGES
        0:FileScanNode
          1. <PLACEHOLDER>
          2. <PLACEHOLDER>
          3. <PLACEHOLDER>
          4. <PLACEHOLDER>
          5. <PLACEHOLDER>
          6. <PLACEHOLDER>
          7. <PLACEHOLDER>
          8. <PLACEHOLDER>
    INSTANCE(6-F00#3)
      DESTINATIONS: 1-F01#0,2-F01#1
      BE: 10004
      SCAN RANGES
        0:FileScanNode
          1. <PLACEHOLDER>
          2. <PLACEHOLDER>
          3. <PLACEHOLDER>
          4. <PLACEHOLDER>
          5. <PLACEHOLDER>
          6. <PLACEHOLDER>
          7. <PLACEHOLDER>
          8. <PLACEHOLDER>
```
