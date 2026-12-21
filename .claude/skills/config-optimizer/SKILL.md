---
name: config-optimizer
description: >
  Use this skill to find the optimal Sirius configuration for TPC-H workloads at any scale factor.
  Trigger when the user wants to tune performance, optimize config parameters, find the best thread
  count, batch size, or cache mode, or benchmark different Sirius configurations against each other.
  Also use when the user mentions "config tuning", "parameter sweep", or "optimal settings".
disable-model-invocation: true
---

# Sirius Config Optimizer

Tune Sirius configuration parameters for optimal TPC-H performance at various scale factors. Systematically explore the configuration space, evaluate each configuration with profiling, and report the best settings.

**Reference:** See `.claude/skills/_shared/build-and-query.md` for shared infrastructure (build modes, query execution).

This tuning workflow and its profiling examples remain TPC-H-specific. For a
scale_bench comparison, use the [benchmark skill's scale_bench workflow](../benchmark/SKILL.md#workflow-s-a-scale_bench)
and its supported serial runner; do not apply TPC-H query numbers, scale factors,
pinning or profiling wrappers to the named workloads. Match result format and
prepared-table policy between configurations.

## Configuration Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `sirius.executor.pipeline.num_threads` | 1–10 | Number of threads (streams) for GPU pipeline tasks |
| `sirius.executor.duckdb_scan.num_threads` | 1–10 | Number of threads for DuckDB scan operator |
| `sirius.executor.duckdb_scan.cache` | `none`, `parquet`, `table_gpu`, `table_host` | Cache mode: none, parquet row groups in pinned memory, scanned table on GPU, scanned table in pinned memory |
| `sirius.operator_params.scan_task_batch_size` | 500MB–5GB | Batch size in bytes for scan tasks |
| `sirius.operator_params.concat_batch_bytes` | 500MB–5GB | Batch size in bytes for concatenation tasks, and the input a hash PARTITION takes per task (up to 2 GiB) |
| `sirius.operator_params.hash_partition_bytes` | 500MB–5GB | Batch size in bytes for hash partition tasks |

## Workflow

1. **Gather context:**
   - Use the supplied baseline config or a valid `$SIRIUS_CONFIG_FILE`, target scale factor, and dataset location. Search shared dataset locations when needed; ask only for inputs that remain unclear.
   - Dataset generation can take substantial time and disk. If no suitable data exists, use `/dataset-manager` only with explicit authorization, or ask before generating it.
   - Respect the requested configurations and query scope. If a broader sweep would be costly and its extent is unclear, agree on its bounds before running it.

2. **Establish baseline:**
   - Use the `/profile-analyzer` skill to evaluate baseline performance
   - Collect metrics: query latency, GPU utilization, memory usage

3. **Explore the configuration space** using a systematic approach (grid search, random search, or Bayesian optimization). For each configuration:
   - Update the config file using `scripts/patch_config.py`
   - Run the same TPC-H queries and collect performance metrics
   - Compare against baseline and previous configurations
   - Back up the configuration and results for each test

4. **Analyze results** to identify the optimal configuration.

5. **Report** the optimal configuration and its performance metrics, along with insights.

### Changing Configuration

Use `scripts/patch_config.py` to modify parameters:

```bash
cd scripts
pixi run python patch_config.py sirius.yaml \
    --opt sirius.executor.pipeline.num_threads=4 \
    --opt sirius.executor.duckdb_scan.cache=parquet \
    --opt sirius.operator_params.scan_task_batch_size=536870912
```

Arguments:
- `config_file_path` — Path to the Sirius configuration file
- `--opt` — Key-value pair for the config parameter

## Examples

```bash
# Example 1: Tune for SF10
# User: "Find the best config for TPC-H SF10"
# 1. Find an existing dataset or obtain authorization to generate one
# 2. Run baseline with current config
# 3. Sweep thread counts: 1, 2, 4, 6, 8
# 4. Sweep cache modes: none, parquet, table_gpu
# 5. Fine-tune batch sizes around best thread/cache combo

# Example 2: Compare two specific configs
# User: "Compare 4 threads vs 8 threads on SF100"
# 1. Run SF100 queries with num_threads=4, collect timings
# 2. Run SF100 queries with num_threads=8, collect timings
# 3. Present comparison table with speedup ratios
```

## Before Running

- Check whether the build is suitable for the requested comparison; rebuild when needed with `pixi run make` (installs Sirius and rebuilds the wrapper).
- Ensure `SIRIUS_CONFIG_FILE` is set and points to a valid config file

## Output

Create an optimization report with:
- Baseline configuration and performance metrics
- Each configuration tested, parameters changed, and resulting metrics
- Optimal configuration saved to `optimal_sirius.yaml`
- Performance report saved to `optimal_config_report.txt`
- Insights and recommendations for future tuning
