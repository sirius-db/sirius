# The Substrait reader Sirius embeds, built as a loadable DuckDB extension for the CPU
# differential. scripts/build-duckdb-substrait.sh points DuckDB's extension build here and
# passes SUBSTRAIT_READER_DIR, a checkout of the reader commit the repo-root `substrait`
# submodule pins.
#
# The reader sources are the ones cmake/sirius-substrait.cmake compiles into libsirius: the
# Substrait -> DuckDB direction plus its bundled protobuf. The reader branch has not ported
# the rest of the upstream extension (get_substrait, its entry point) to DuckDB v2, so
# substrait_reader_extension.cpp registers from_substrait on its own.
cmake_minimum_required(VERSION 3.5...3.29)

set(TARGET_NAME substrait)
project(${TARGET_NAME})

if(NOT SUBSTRAIT_READER_DIR)
  message(FATAL_ERROR "SUBSTRAIT_READER_DIR is not set; build with scripts/build-duckdb-substrait.sh")
endif()

file(GLOB_RECURSE READER_PROTOBUF_SOURCES
     "${SUBSTRAIT_READER_DIR}/third_party/google/protobuf/*.cc")
set(EXTENSION_SOURCES
    substrait_reader_extension.cpp
    ${SUBSTRAIT_READER_DIR}/src/from_substrait.cpp
    ${SUBSTRAIT_READER_DIR}/src/custom_extensions.cpp
    ${SUBSTRAIT_READER_DIR}/src/custom_extensions_generated.cpp
    ${SUBSTRAIT_READER_DIR}/third_party/substrait/substrait/algebra.pb.cc
    ${SUBSTRAIT_READER_DIR}/third_party/substrait/substrait/extended_expression.pb.cc
    ${SUBSTRAIT_READER_DIR}/third_party/substrait/substrait/plan.pb.cc
    ${SUBSTRAIT_READER_DIR}/third_party/substrait/substrait/type.pb.cc
    ${SUBSTRAIT_READER_DIR}/third_party/substrait/substrait/extensions/extensions.pb.cc
    ${READER_PROTOBUF_SOURCES})

include_directories(${SUBSTRAIT_READER_DIR}/src/include
                    ${SUBSTRAIT_READER_DIR}/third_party
                    ${SUBSTRAIT_READER_DIR}/third_party/substrait)

# The vendored protobuf and the generated Substrait sources are not warning-clean.
build_loadable_extension(${TARGET_NAME} "-no-warnings" ${EXTENSION_SOURCES})
