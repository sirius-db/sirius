cmake_minimum_required(VERSION 3.5)

project(SiriusGatewayExtension)

include_directories(src/include)

set(EXTENSION_SOURCES
    src/sirius_gateway_extension.cpp
    src/gateway_state.cpp
    src/gateway_telemetry.cpp
    src/coordinator.cpp
    src/statement_dispatcher.cpp
    src/shadow_catalog.cpp
    src/worker_supervisor.cpp
    src/statement_facts.cpp
    src/statement_router.cpp)

# Only the generated Quent headers require C++20.
set_source_files_properties(src/gateway_telemetry.cpp PROPERTIES COMPILE_OPTIONS
                                                                 -std=c++20)

build_static_extension(sirius_gateway ${EXTENSION_SOURCES})
build_loadable_extension(sirius_gateway " " ${EXTENSION_SOURCES})

include(${CMAKE_CURRENT_LIST_DIR}/telemetry.cmake)
foreach(target sirius_gateway_extension sirius_gateway_loadable_extension)
  target_link_libraries(${target} sirius_gateway)
endforeach()
