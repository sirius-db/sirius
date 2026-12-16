# Runner cancellation checks

In [PR #2864](https://github.com/sirius-db/sirius/pull/2864), **all 180 interrupted release
runs exited 130 with no live workers observed**. We sent five SIGINTs per run across 60 trials
each of C++ shards, single-file SQL and parallel SQL.

## 1. Test different queued-shard scenarios

Exit 130 alone missed log loss. We checked worker PIDs and compared queued directories
byte for byte. Each revision ran the eight scenarios three times on Linux with GNU `timeout`.

| Per eight-scenario set | Before (`09e26690b`) | Queue fix (`bc4620dd0`) | SIGINT fixes (`bb88bfcea`) |
| --- | ---: | ---: | ---: |
| Scenarios passed | 2/8 | 8/8 | 8/8 |
| Queued folders cleared or created | 93 | 0 | 0 |

Cases covered normal completion, no queue, existing logs, a fresh tree, 64 shards on two
slots, one completed shard, three interrupts and explicit `--log-dir`. All 60 C++ release
trials preserved both log and test report for each of six queued shards.

## 2. Verify cancellation at different execution points

`78e7fd0` guards against a second interrupt before setting the event. In `bb88bfcea`,
each worker drains output and stops its process group, allowing one second for SIGTERM.

| Interrupt timing | Observed at `bb88bfcea` |
| --- | --- |
| Before the launch decision | No launch. Previous logs stayed intact. |
| During log preparation or just after launch | The admitted process started once and was reaped. |
| Second SIGINT with the event lock held | Returned 3/3 times. All three attempts deadlocked at `bc4620dd0`. |
| GPU discovery or a test blocking SIGTERM | Both runners stopped the helper and returned 130. |
| During the final C++ summary | Exit 130, previously 0. |

Run the five [regression tests](gpu_runner_selection.py) without a GPU from the repository root.

```bash
pixi run python test/scripts/gpu_runner_selection.py -v -k sigint -k cancelled_run -k sigchld
```

Use `--log-dir` to preserve previous runs. Overlapping runs and failed launches after log
preparation can still overwrite default paths.
