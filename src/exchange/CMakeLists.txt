target_sources(
  sirius_objects
  PRIVATE all_gather.cpp
          batch_io.cpp
          distributed_session.cpp
          exchange_runtime.cpp
          exchange_service.cpp
          exchange_service_channel.cpp
          fabric.cpp
          fabric_memory.cpp
          messages.cpp
          nixl_fabric.cpp
          path_choice.cpp
          static_stream_registry.cpp
          stream_key.cpp
          worker_control.cpp
          transport.cpp
          wire.cpp)
