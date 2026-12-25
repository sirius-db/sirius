target_sources(
  sirius_objects
  PRIVATE aggregate/aggregate_op_util.cpp
          aggregate/stddev.cpp
          aggregate/carried_columns.cpp
          aggregate/gpu_aggregate_impl.cpp
          window/aggregate_plan.cpp
          window/aggregate_types.cpp
          window/cumulative.cpp
          window/float_extremum.cpp
          window/framed.cpp
          window/key_value.cpp
          window/range_index.cpp
          window/ranking.cpp
          window/whole_partition.cpp
          merge/gpu_merge_impl.cpp
          merge/bounded_kway_merge.cu
          merge/detail/kway_comparator.cu
          merge/detail/kway_corank.cu
          merge/detail/kway_tile_merge.cu
          merge/detail/kway_gather.cu
          discard_copy_function.cpp
          order/gpu_order_impl.cpp
          partition/gpu_partition_impl.cpp
          partition/partition_exchange.cpp
          partition/consumer_partition_policy.cpp
          dynamic_filter/hash_join_partition_observer.cpp
          result/host_table_chunk_reader.cpp
          scan/cached_ranges.cpp
          scan/duckdb_insert_delta.cpp
          scan/duckdb_mvcc_visibility.cpp
          scan/duckdb_native_metadata.cpp
          scan/duckdb_native_metadata_cache.cpp
          scan/duckdb_native_decoder.cpp
          scan/dynamic_filter_merge.cpp
          scan/sirius_physical_dynamic_filter.cpp
          scan/host_keep_mask.cpp
          scan/key_range_pruning.cpp
          scan/owning_table_view.cpp
          scan/parquet_batch_layout.cpp
          scan/parquet_byte_range.cpp
          scan/parquet_source_filter.cpp
          scan/parquet_schema_mapping.cpp
          scan/scan_plan.cpp
          scan/scan_filter_analysis.cpp
          scan/scan_execution_record.cpp
          scan/scan_utils.cpp
          scan/sirius_gpu_scan_operator.cpp
          scan/sirius_gpu_scan_operator_data.cpp
          scan/composite_scan_driver.cpp
          scan/gpu_ingestible.cpp
          scan/parquet_gpu_ingestible.cpp
          scan/parquet_scan_core.cpp
          scan/materialization_contract.cpp
          scan/shared_materializer.cpp
          scan/row_lineage.cpp
          scan/row_lineage.cu
          scan/positional_visibility.cpp
          scan/positional_visibility.cu
          scan/generator/generator_batch.cu
          scan/generator/generator_strings.cu
          scan/generator/generate_function.cpp
          scan/field_id_mapping.cpp
          scan/arrow_materializer.cpp
          scan/parquet_materialize.cpp
          scan/paimon/append_decoder.cpp
          scan/duckdb_native_gpu_ingestible.cpp
          scan/table_scan/owned_arrow_scan.cpp
          scan/table_scan/split_validation.cpp
          scan/table_scan/bound_read_view.cpp
          scan/table_scan/field_mapper.cpp
          scan/table_scan/parquet_physical_profile.cpp
          scan/lake/lake_scan_catalog.cpp
          scan/lake/lake_scan_outcome.cpp
          scan/lake/lake_scan_request.cpp
          scan/lake/lake_scan_validation.cpp
          scan/iceberg_metadata_reader.cpp
          scan/parquet_delete_reader.cpp
          scan/puffin_reader.cpp
          scan/positional_delete_filter.cpp
          scan/equality_delete_filter.cpp
          scan/iceberg_gpu_ingestible.cpp
          scan/iceberg_dv_preparation.cpp
          dynamic_filter/dynamic_filter_key_domain.cpp
          dynamic_filter/dynamic_filter_publish_plan.cpp
          dynamic_filter/complete_build_inventory.cpp
          dynamic_filter/dynamic_filter_publisher.cpp
          dynamic_filter/sirius_physical_build_filter.cpp
          dynamic_filter/sirius_dynamic_filter.cpp
          sirius_physical_column_data_scan.cpp
          sirius_physical_exchange_sink.cpp
          sirius_physical_exchange_source.cpp
          sirius_physical_streaming_sink.cpp
          sirius_physical_streaming_source.cpp
          sirius_physical_concat.cpp
          sirius_physical_cte.cpp
          sirius_physical_dense_count_join.cpp
          sirius_physical_empty_result.cpp
          sirius_physical_filter.cpp
          sirius_physical_generator.cpp
          sirius_physical_gpu_values.cpp
          sirius_physical_grouped_aggregate.cpp
          sirius_physical_grouped_aggregate_merge.cpp
          join_cross_schedule.cpp
          join/match_tracker.cpp
          plan_snapshot.cpp
          plan_walk.cpp
          sirius_physical_hash_join.cpp
          sirius_physical_limit.cpp
          sirius_physical_merge_sort.cpp
          sirius_physical_nested_loop_join.cpp
          sirius_physical_operator.cpp
          sirius_physical_operator_type.cpp
          sirius_physical_order.cpp
          sirius_physical_partition.cpp
          sirius_physical_partition_consumer_operator.cpp
          sirius_physical_passthrough_sink.cpp
          sirius_physical_discard_sink.cpp
          sirius_physical_projection.cpp
          sirius_physical_replicate.cpp
          sirius_physical_parquet_sink.cpp
          sirius_physical_result_collector.cpp
          sirius_physical_arrow_result_collector.cpp
          sirius_physical_sort_key_sample.cpp
          sirius_physical_sort_partition.cpp
          sirius_physical_sort_sample.cpp
          sort_key_sample.cpp
          pipeline_wake.cpp
          distributed/sample_all_gather_boundaries.cpp
          distributed/bloom_all_gather_merge.cpp
          sirius_physical_table_scan.cpp
          sirius_physical_top_n.cpp
          sirius_physical_ungrouped_aggregate.cpp
          sirius_physical_union.cpp
          sirius_physical_window.cpp
          sirius_physical_window_ghost_slice.cpp
          sirius_physical_window_index.cpp
          aggregate/average.cu
          aggregate/wide_integer_sum.cu
          join/kept_build_marks.cu
          join/match_bits.cu
          join/output_slices.cu
          join/probe_ranges.cu
          partition/crc32_partition_hash.cu
          replicate/gpu_replicate_impl.cu
          right_join_build_matches.cu
          scan/equality_delete_mask.cu)

add_subdirectory(scan/arrow)

if(SIRIUS_PAIMON_NATIVE_SCAN)
  if(NOT SIRIUS_ENABLE_PAIMON_SDK OR NOT SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    message(FATAL_ERROR "Native Paimon Append requires a physical read plan")
  endif()
  set(_paimon_required paimon_append_plan.hpp paimon_append_plan.cpp paimon_split.hpp)
  if(SIRIUS_PAIMON_DV)
    list(APPEND _paimon_required sdk_deletion_vectors.hpp deletion_visibility.hpp)
  endif()
  if(SIRIUS_PAIMON_MOR)
    list(APPEND _paimon_required sdk_merge_decode.hpp sdk_merge_plan.hpp merge_group.hpp)
  endif()
  foreach(_file IN LISTS _paimon_required)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scan/paimon/${_file}")
      message(FATAL_ERROR "Missing requested Paimon implementation: ${_file}")
    endif()
  endforeach()
  target_sources(sirius_objects PRIVATE scan/paimon/append_scan.cpp)
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/scan/paimon/append_scan.cpp"
               TARGET_DIRECTORY sirius_objects APPEND PROPERTY
               INCLUDE_DIRECTORIES "${SIRIUS_PAIMON_ARROW_INCLUDE_DIR}")
  foreach(_feature NATIVE_SCAN DV MOR)
    if(SIRIUS_PAIMON_${_feature})
      target_compile_definitions(sirius_objects PRIVATE SIRIUS_PAIMON_${_feature}=1)
    endif()
  endforeach()
endif()
