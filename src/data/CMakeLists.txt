target_sources(
  sirius_objects
  PRIVATE data_batch_utils.cpp gpu_batch_handoff.cpp gpu_batch_footprint.cpp
          spill_chunked_converters.cpp spill_io_stats.cpp)
