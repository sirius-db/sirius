# Engine settings for TPC-DS runs on Sirius (bench/sf1000-repro/run.sh's), sourced by
# run_tpcds.sh and run_tpcds_power.sh.
# enable_dictionary_carrier needs a Sirius build that has the option (main since #2603).
export SIRIUS_PRE_SQL="SET pin_table_compression = true; \
SET expression_evaluator_strategy = 'ast_jit'; \
SET parquet_metadata_cache = true; \
SET enable_dictionary_carrier = true"
