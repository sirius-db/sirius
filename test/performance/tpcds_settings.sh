# Engine settings for TPC-DS runs on Sirius, sourced by run_tpcds.sh and run_tpcds_power.sh.
# bench/sf1000-repro/run.sh's settings, except that expressions compile with nvrtc_jit
# instead of ast_jit.
# enable_dictionary_carrier needs a Sirius build that has the option (main since #2603).
export SIRIUS_PRE_SQL="SET pin_table_compression = true; \
SET expression_evaluator_strategy = 'nvrtc_jit'; \
SET parquet_metadata_cache = true; \
SET enable_dictionary_carrier = true"
