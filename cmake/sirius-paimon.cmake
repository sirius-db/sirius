# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
find_package(zstd CONFIG REQUIRED)

# Preserve the selected linkage in the installed static Sirius target.
if(TARGET zstd::libzstd_static
   AND (SIRIUS_BUILD_STATIC OR NOT TARGET zstd::libzstd_shared))
  set(_sirius_paimon_zstd zstd::libzstd_static)
elseif(TARGET zstd::libzstd_shared)
  set(_sirius_paimon_zstd zstd::libzstd_shared)
else()
  message(
    FATAL_ERROR
      "Paimon SDK components require an imported Zstandard library target")
endif()

if(NOT TARGET Paimon::paimon_shared)
  message(
    FATAL_ERROR
      "Paimon SDK components require the shared Paimon::paimon_shared target")
endif()

target_sources(sirius_objects PRIVATE src/op/scan/paimon/paimon_append_plan.cpp)
target_link_libraries(sirius_objects PRIVATE Paimon::paimon_shared
                                             ${_sirius_paimon_zstd})
target_link_libraries(sirius_core PRIVATE Paimon::paimon_shared
                                          ${_sirius_paimon_zstd})
target_link_libraries(sirius_shared PRIVATE Paimon::paimon_shared
                                            ${_sirius_paimon_zstd})

if(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  target_link_libraries(sirius_objects PRIVATE ZLIB::ZLIB)
  target_link_libraries(sirius_core PRIVATE ZLIB::ZLIB)
  target_link_libraries(sirius_shared PRIVATE ZLIB::ZLIB)
  target_include_directories(sirius_objects SYSTEM
                             PRIVATE "${SIRIUS_PAIMON_ARROW_INCLUDE_DIR}")
  target_link_libraries(sirius_core PRIVATE ${CMAKE_DL_LIBS})
  target_link_libraries(sirius_shared PRIVATE ${CMAKE_DL_LIBS})
endif()
