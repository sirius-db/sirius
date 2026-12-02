target_sources(
  sirius_objects
  PRIVATE plan_source_policy.cpp
          plan_decline_policy.cpp
          gpu_plan_validation.cpp
          read_view_registry.cpp
          replay_admission.cpp
          connection_provenance.cpp
          physical_sirius_execution.cpp
          parquet_footer_statistics.cpp
          parquet_footer_statistics_limits.cpp
          sirius_optimizer_extension.cpp)
