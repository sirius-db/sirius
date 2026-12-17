cmake_minimum_required(VERSION 3.24)

project(simpatico_codegen LANGUAGES C CXX CUDA)

# libcudf exports its CCCL dependency, including include directories and
# namespace/feature definitions. Use the same targets in every build layout.
if(NOT TARGET cudf::cudf)
  find_package(cudf REQUIRED CONFIG)
endif()
if(DEFINED cudf_VERSION AND cudf_VERSION VERSION_LESS 26.12)
  message(
    FATAL_ERROR "Simpatico requires cuDF 26.12 or newer, found ${cudf_VERSION}")
endif()
find_package(CUDAToolkit REQUIRED)
if(NOT TARGET nvcomp::nvcomp)
  find_package(nvcomp REQUIRED CONFIG)
endif()

include(cmake/jit_header_manifest.cmake)
include(cmake/cache_identity.cmake)

# Embed the project headers the runtime NVRTC JIT #includes as raw-string
# literals, so a binary distribution needs no simpatico source tree on disk.
# Regenerated whenever either header or the generator script changes.
set(EMBED_JIT_HEADERS_OUT
    "${CMAKE_CURRENT_BINARY_DIR}/generated/codegen/jit/embedded_headers.h")
add_custom_command(
  OUTPUT "${EMBED_JIT_HEADERS_OUT}"
  COMMAND
    ${CMAKE_COMMAND}
    "-DIN_STDINT=${CMAKE_CURRENT_SOURCE_DIR}/src/codegen/stdint_shim.hpp"
    "-DIN_RLE=${CMAKE_CURRENT_SOURCE_DIR}/src/codegen/decode/rle_block.cuh"
    "-DOUT=${EMBED_JIT_HEADERS_OUT}" "-DXXHSUM_EXECUTABLE=${XXHSUM_EXECUTABLE}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_jit_headers.cmake"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/codegen/stdint_shim.hpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/codegen/decode/rle_block.cuh"
          "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_jit_headers.cmake"
          "${CMAKE_CURRENT_SOURCE_DIR}/cmake/jit_header_manifest.cmake"
          "${XXHSUM_EXECUTABLE}"
  COMMENT "Embedding JIT project headers into ${EMBED_JIT_HEADERS_OUT}"
  VERBATIM)
add_custom_target(simpatico_embedded_headers DEPENDS "${EMBED_JIT_HEADERS_OUT}")

# Embed the complete CCCL library bundle as named in-memory headers. Runtime
# compilation needs neither an installed header tree nor include-closure rules.
set(EMBED_CCCL_HEADERS_OUT
    "${CMAKE_CURRENT_BINARY_DIR}/generated/codegen/jit/cccl_embedded_headers.cpp"
)
set(EMBED_CCCL_HEADERS_DEPFILE "${EMBED_CCCL_HEADERS_OUT}.d")
# CCCL::CCCL's transitive include directories are resolved at generate time; the
# cmake -P embedder cannot evaluate their generator expressions itself. Pass the
# ordered list to support both installed packages and source checkouts with
# separate cub/, thrust/, and libcudacxx/ roots.
set(EMBED_CCCL_INCLUDE_DIRS
    "${CMAKE_CURRENT_BINARY_DIR}/generated/cccl_include_dirs-$<CONFIG>.txt")
file(
  GENERATE
  OUTPUT "${EMBED_CCCL_INCLUDE_DIRS}"
  CONTENT
    "$<JOIN:$<REMOVE_DUPLICATES:$<TARGET_PROPERTY:CCCL::CCCL,INTERFACE_INCLUDE_DIRECTORIES>>,\n>\n"
)
add_custom_command(
  OUTPUT "${EMBED_CCCL_HEADERS_OUT}"
  COMMAND
    ${CMAKE_COMMAND} "-DINCLUDE_DIRS_FILE=${EMBED_CCCL_INCLUDE_DIRS}"
    "-DOUT=${EMBED_CCCL_HEADERS_OUT}" "-DDEPFILE=${EMBED_CCCL_HEADERS_DEPFILE}"
    "-DXXHSUM_EXECUTABLE=${XXHSUM_EXECUTABLE}" -P
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_cccl_headers.cmake"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_cccl_headers.cmake"
          "${CMAKE_CURRENT_SOURCE_DIR}/cmake/jit_header_manifest.cmake"
          "${EMBED_CCCL_INCLUDE_DIRS}" "${XXHSUM_EXECUTABLE}"
  DEPFILE "${EMBED_CCCL_HEADERS_DEPFILE}"
  COMMENT "Embedding CCCL JIT header bundle into ${EMBED_CCCL_HEADERS_OUT}"
  VERBATIM)

# onpair_train: the OnPair dictionary trainer from the reference C++ codec
# (gargiulofrancesco/onpair_cpp, MIT), the only host step of the GPU OnPair
# encoder. Pinned to the commit Vortex's onpair-sys uses. Only the trainer and
# its longest-prefix matcher are compiled, with Boost's flat map patched out.
# vcpkg builds pass the same commit as FETCHCONTENT_SOURCE_DIR_ONPAIR_CPP_SRC.
include(FetchContent)
set(onpair_cpp_ref ae590713515c7bb7893e14a757b484545e5339c3)
FetchContent_Declare(
  onpair_cpp_src
  URL https://github.com/gargiulofrancesco/onpair_cpp/archive/${onpair_cpp_ref}.tar.gz
  URL_HASH
    SHA256=175ba51d5d10f77aa67aaa872a1408a7e470fa182d7c156dc5bc135d5ba947ff
  SOURCE_SUBDIR do-not-build)
FetchContent_MakeAvailable(onpair_cpp_src)
set(onpair_cpp_patched_dir "${CMAKE_CURRENT_BINARY_DIR}/onpair_cpp_patched")
set(SRC_DIR "${onpair_cpp_src_SOURCE_DIR}")
set(DEST_DIR "${onpair_cpp_patched_dir}")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/onpair_std_unordered.cmake)
unset(SRC_DIR)
unset(DEST_DIR)
add_library(
  onpair_train STATIC
  ${onpair_cpp_patched_dir}/src/onpair/encoding/training/trainer.cpp
  ${onpair_cpp_src_SOURCE_DIR}/src/onpair/core/dictionary_view.cpp)
set_target_properties(
  onpair_train
  PROPERTIES POSITION_INDEPENDENT_CODE ON
             CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON)
# The patched copies come first so they shadow the originals.
target_include_directories(
  onpair_train PUBLIC $<BUILD_INTERFACE:${onpair_cpp_patched_dir}/include>
                      $<BUILD_INTERFACE:${onpair_cpp_src_SOURCE_DIR}/include>)
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS
           "${CMAKE_CURRENT_SOURCE_DIR}/cmake/onpair_std_unordered.cmake")
set_property(GLOBAL PROPERTY SIRIUS_ONPAIR_CPP_SOURCE_DIR
                             "${onpair_cpp_src_SOURCE_DIR}")
set_property(GLOBAL PROPERTY SIRIUS_ONPAIR_CPP_REF "${onpair_cpp_ref}")

add_library(
  simpatico STATIC
  src/decode/decode_session.cpp
  # Generated: complete CCCL header bundle embedded for the runtime JIT.
  "${EMBED_CCCL_HEADERS_OUT}"
  # CUDA kernels: operators + offsets
  src/bridge/offsets_cumsum.cu
  src/bridge/first_mismatch.cu
  src/selection/selection_wave.cu
  src/selection/chunk_row_set_build.cu
  src/selection/row_id_space.cu
  src/selection/chunk_row_set_convert.cu
  src/operators/onpair_compressor.cu
  src/operators/onpair_encoder.cu
  src/operators/alp_compressor.cu
  src/operators/alp_rd_compressor.cu
  src/operators/ans_compressor.cu
  src/operators/bitcomp_compressor.cu
  src/operators/cascaded_compressor.cu
  src/operators/snappy_compressor.cu
  src/operators/lz4_compressor.cu
  src/operators/deflate_compressor.cu
  src/operators/bitjoin_bitextract.cu
  src/operators/dictionary_compressor.cu
  src/operators/str_split_compressor.cu
  src/operators/nvcomp_batched_codec.cu
  # Plain-CUDA JIT host
  src/jit/nvrtc_compiler.cpp
  src/jit/disk_cache.cpp
  src/jit/kernel_cache.cpp
  src/encode/jit/renderer.cpp
  src/decode/jit/renderer.cpp
  # Runtime: plan executor + bridge + API + rep glue
  src/plan/bit_spec.cpp
  src/plan/plan_dsl.cpp
  src/plan/plan_tree.cpp
  src/plan/operator_registry.cpp
  src/plan/representation_factory.cpp
  src/plan/bitjoin_layout.cpp
  src/plan/validity.cpp
  src/plan/compress.cpp
  src/plan/decompress.cpp
  src/util/stream_pool.cpp
  src/util/host_observation.cpp
  src/util/isoc23_compat.c
  src/bridge/fused_tree_build.cpp
  src/bridge/codegen_runtime.cpp
  src/bridge/meld_backend.cpp
  src/simpatico_codegen.cpp
  src/api/compressed_table_io.cpp
  src/explore/compression_explorer.cpp
  # Chunk-span decode: cursor and per-encoding chunk decoders. The header
  # description is in src/api/compressed_table_io.cpp.
  src/api/chunk_decode.cpp
  src/decode/chunk/validity_chunks.cu
  src/decode/chunk/bitpack_chunks.cu
  src/decode/chunk/stored_chunks.cu
  src/decode/chunk/ans_blocks.cu
  src/decode/chunk/delta_chunks.cu
  src/decode/chunk/dictionary_chunks.cu
  src/decode/chunk/str_split_chunks.cu)
# Keep libcudf's CCCL includes ahead of the toolkit's implicit headers. Imported
# -isystem paths would otherwise be searched after ordinary -I paths.
set_target_properties(
  simpatico
  PROPERTIES POSITION_INDEPENDENT_CODE ON
             NO_SYSTEM_FROM_IMPORTED ON
             CXX_SCAN_FOR_MODULES OFF
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON)
if(VCPKG_BUILD)
  set_target_properties(simpatico PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  target_compile_options(
    simpatico
    PRIVATE
      "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xfatbin=-compress-all;--compress-mode=size>"
  )
endif()
target_compile_options(
  simpatico
  PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-extended-lambda>
          $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>)
target_compile_features(simpatico PUBLIC cxx_std_20)
# Name of the NVTX domain simpatico's (and Sirius's) ranges are published into.
# The parent project sets this from its own project name; the fallback only
# applies to the standalone simpatico_codegen build, whose PROJECT_NAME is not
# "sirius". PUBLIC so consumers — sirius_extension and, transitively,
# sirius_unittest and parquet_benchmark — compile their copy of the tag type
# against the same name.
if(NOT DEFINED SIRIUS_NVTX_DOMAIN_NAME)
  set(SIRIUS_NVTX_DOMAIN_NAME "sirius")
endif()
target_compile_definitions(
  simpatico
  PUBLIC LIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE
         CCCL_DISABLE_WARPSPEED_SCAN CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER
         SIRIUS_NVTX_DOMAIN_NAME="${SIRIUS_NVTX_DOMAIN_NAME}")
# nvrtc_compiler.cpp #includes the generated embedded_headers.h from here.
add_dependencies(simpatico simpatico_embedded_headers)
target_include_directories(
  simpatico PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                    "${CMAKE_CURRENT_BINARY_DIR}/generated")
# In the Sirius vcpkg build the overlay nvrtc port provides a static NVRTC
# (nvrtc::nvrtc_static) so the extension carries no libnvrtc.so runtime dep.
# Other builds use the toolkit's shared NVRTC target.
if(VCPKG_BUILD AND NOT TARGET nvrtc::nvrtc_static)
  # A standalone vcpkg configure has no parent to discover this target.
  find_package(nvrtc REQUIRED CONFIG)
endif()
if(TARGET nvrtc::nvrtc_static)
  set(SIMPATICO_NVRTC_LIB nvrtc::nvrtc_static)
else()
  set(SIMPATICO_NVRTC_LIB CUDA::nvrtc)
endif()

if(VCPKG_BUILD)
  set(SIMPATICO_CUDART_LIB CUDA::cudart_static)
else()
  set(SIMPATICO_CUDART_LIB CUDA::cudart)
endif()
target_link_libraries(
  simpatico
  PUBLIC cudf::cudf rmm::rmm nvcomp::nvcomp ${SIMPATICO_CUDART_LIB}
         ${SIMPATICO_NVRTC_LIB} CUDA::cuda_driver
  PRIVATE simpatico_cache_identity onpair_train)

# Sirius already provides cuCascade. Standalone Simpatico keeps its CUDA-only
# backend and does not acquire a dependency on the rest of the engine.
if(TARGET cuCascade::cucascade_static)
  target_link_libraries(simpatico PRIVATE cuCascade::cucascade_static)
  target_compile_definitions(simpatico
                             PRIVATE SIMPATICO_USE_CUCASCADE_STREAM_POOL)
endif()

option(SIMPATICO_ENABLE_MELD "Build Meld's decoders beside the NVRTC JIT" OFF)
set(SIMPATICO_MELD_SOURCE_DIR
    ""
    CACHE PATH "Meld's source tree, for SIMPATICO_ENABLE_MELD")
if(SIMPATICO_ENABLE_MELD)
  if(NOT EXISTS "${SIMPATICO_MELD_SOURCE_DIR}/lib/Codec/CMakeLists.txt")
    message(
      FATAL_ERROR
        "SIMPATICO_ENABLE_MELD needs SIMPATICO_MELD_SOURCE_DIR to name Meld's "
        "source tree; '${SIMPATICO_MELD_SOURCE_DIR}' is not one")
  endif()
  # Only Meld's codec library, which needs MLIR and nothing else of Meld, unless
  # the engine building Simpatico has built all of Meld already.
  if(NOT TARGET MeldDecoderCompiler)
    block()
    set(MELD_CODEC_ONLY ON)
    add_subdirectory("${SIMPATICO_MELD_SOURCE_DIR}"
                     "${CMAKE_CURRENT_BINARY_DIR}/meld" EXCLUDE_FROM_ALL)
    endblock()
  endif()
  # Meld sets its include directories per directory, not per target.
  get_directory_property(
    simpatico_meld_include_dirs DIRECTORY "${SIMPATICO_MELD_SOURCE_DIR}"
                                          INCLUDE_DIRECTORIES)
  set_source_files_properties(
    src/bridge/meld_backend.cpp PROPERTIES INCLUDE_DIRECTORIES
                                           "${simpatico_meld_include_dirs}")
  target_link_libraries(simpatico PRIVATE MeldDecoderCompiler)
  target_compile_definitions(simpatico PRIVATE SIMPATICO_WITH_MELD)
  message(
    STATUS "Simpatico: Meld decode backend from ${SIMPATICO_MELD_SOURCE_DIR}")
endif()

function(add_codegen_host_test name)
  add_executable(${name} tests/${name}.cpp)
  set_target_properties(${name} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(${name} PRIVATE simpatico)
endfunction()

add_codegen_host_test(test_compress_with_plan_roundtrip)
add_codegen_host_test(test_async_decode)
target_link_options(test_async_decode PRIVATE "-Wl,--wrap=cudaStreamQuery"
                    "-Wl,--wrap=cudaStreamSynchronize")
add_codegen_host_test(test_scan_filter_session)
add_codegen_host_test(test_compressed_table_io)
add_codegen_host_test(test_leaf_describe)
add_codegen_host_test(test_plan_tree)
add_codegen_host_test(test_fused_tree_build)
add_codegen_host_test(test_jit_kernel_cache_plain)
add_codegen_host_test(test_jit_kernel_cache)
add_codegen_host_test(test_jit_kernel_cache_single_flight)
target_link_options(
  test_jit_kernel_cache_single_flight PRIVATE "-Wl,--wrap=nvrtcCompileProgram"
  "-Wl,--wrap=cuLibraryLoadData")
add_codegen_host_test(test_fused_operator_sweep)
add_codegen_host_test(test_operator_sweep)
add_codegen_host_test(test_representation_contract)
add_codegen_host_test(test_bitpack_layout_contract)
add_codegen_host_test(test_multi_gpu_stream_affinity)
if(TARGET cuCascade::cucascade_static)
  target_compile_definitions(test_multi_gpu_stream_affinity
                             PRIVATE SIMPATICO_USE_CUCASCADE_STREAM_POOL)
endif()
add_codegen_host_test(test_masked_decode_variants)
add_codegen_host_test(test_selection_wave)
add_codegen_host_test(test_chunk_row_set_build)
add_codegen_host_test(test_row_id_space)
add_codegen_host_test(test_chunk_row_set_convert)
add_codegen_host_test(test_decompress_column_rows)
add_codegen_host_test(test_hpln_describe)
add_codegen_host_test(test_chunk_cursor)
add_codegen_host_test(test_chunk_validity)
add_codegen_host_test(test_chunk_bitpack)
add_codegen_host_test(test_chunk_stored)
add_codegen_host_test(test_chunk_ans_blocks)
add_codegen_host_test(test_chunk_delta)
add_codegen_host_test(test_chunk_dictionary)
add_codegen_host_test(test_chunk_str_split)
add_codegen_host_test(test_chunk_decode_equivalence)
add_codegen_host_test(test_render_signature_contract)
if(SIMPATICO_ENABLE_MELD)
  add_codegen_host_test(test_meld_decode)
endif()
add_codegen_host_test(test_chunk_test_utils)

# Multi-mode CLI. Target is simpatico_cli to avoid clashing with the lib target;
# the installed binary is named 'simpatico'.
add_executable(simpatico_cli cli/simpatico_main.cpp)
set_target_properties(simpatico_cli PROPERTIES OUTPUT_NAME simpatico
                                               CXX_SCAN_FOR_MODULES OFF)
target_include_directories(simpatico_cli
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(simpatico_cli PRIVATE simpatico)

# Plain-Parquet-decode throughput benchmark — a methodology-matched counterpart
# to `simpatico benchmark` for comparing GPU ingestion compute throughput. No
# dependency on the simpatico lib itself.
add_executable(parquet_ingest_bench_cli cli/parquet_ingest_main.cpp)
set_target_properties(parquet_ingest_bench_cli PROPERTIES OUTPUT_NAME
                                                          parquet_ingest_bench)
target_compile_features(parquet_ingest_bench_cli PRIVATE cxx_std_20)
target_link_libraries(parquet_ingest_bench_cli PRIVATE cudf rmm cudart cuda dl)

enable_testing()
add_subdirectory(tests/cache)
add_test(NAME compress_with_plan_roundtrip
         COMMAND test_compress_with_plan_roundtrip)
add_test(NAME async_decode COMMAND test_async_decode)
add_test(NAME scan_filter_session COMMAND test_scan_filter_session)
add_test(NAME compressed_table_io COMMAND test_compressed_table_io)
add_test(NAME leaf_describe COMMAND test_leaf_describe)
add_test(NAME plan_tree COMMAND test_plan_tree)
add_test(NAME fused_tree_build COMMAND test_fused_tree_build)
add_test(NAME jit_kernel_cache_plain COMMAND test_jit_kernel_cache_plain)
add_test(NAME jit_kernel_cache COMMAND test_jit_kernel_cache)
add_test(NAME jit_kernel_cache_single_flight
         COMMAND test_jit_kernel_cache_single_flight)
add_test(NAME fused_operator_sweep COMMAND test_fused_operator_sweep)
add_test(NAME operator_sweep COMMAND test_operator_sweep)
add_test(NAME representation_contract COMMAND test_representation_contract)
add_test(NAME bitpack_layout_contract COMMAND test_bitpack_layout_contract)
add_test(NAME multi_gpu_stream_affinity COMMAND test_multi_gpu_stream_affinity)
add_test(NAME masked_decode_variants COMMAND test_masked_decode_variants)
add_test(NAME selection_wave COMMAND test_selection_wave)
add_test(NAME chunk_row_set_build COMMAND test_chunk_row_set_build)
add_test(NAME row_id_space COMMAND test_row_id_space)
add_test(NAME chunk_row_set_convert COMMAND test_chunk_row_set_convert)
add_test(NAME decompress_column_rows COMMAND test_decompress_column_rows)
add_test(NAME hpln_describe COMMAND test_hpln_describe)
add_test(NAME chunk_cursor COMMAND test_chunk_cursor)
add_test(NAME chunk_validity COMMAND test_chunk_validity)
add_test(NAME chunk_bitpack COMMAND test_chunk_bitpack)
add_test(NAME chunk_stored COMMAND test_chunk_stored)
add_test(NAME chunk_ans_blocks COMMAND test_chunk_ans_blocks)
add_test(NAME chunk_delta COMMAND test_chunk_delta)
add_test(NAME chunk_dictionary COMMAND test_chunk_dictionary)
add_test(NAME chunk_str_split COMMAND test_chunk_str_split)
add_test(NAME chunk_decode_equivalence COMMAND test_chunk_decode_equivalence)
add_test(NAME render_signature_contract COMMAND test_render_signature_contract)
if(SIMPATICO_ENABLE_MELD)
  add_test(NAME meld_decode COMMAND test_meld_decode)
endif()
add_test(NAME chunk_test_utils COMMAND test_chunk_test_utils)
