target_sources(
  sirius_objects
  PRIVATE all_gather.cpp
          batch_io.cpp
          distributed_session.cpp
          exchange_runtime.cpp
          exchange_service.cpp
          fabric.cpp
          fabric_memory.cpp
          fragment_edges.cpp
          messages.cpp
          nixl_fabric.cpp
          path_choice.cpp
          worker_control.cpp
          transport.cpp
          wire.cpp)
