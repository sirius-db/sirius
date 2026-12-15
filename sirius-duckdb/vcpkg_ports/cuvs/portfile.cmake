vcpkg_check_linkage(ONLY_STATIC_LIBRARY)

vcpkg_from_github(
  OUT_SOURCE_PATH
  SOURCE_PATH
  REPO
  NVIDIA/cuvs
  REF
  v${VERSION}
  SHA512
  160c3f375f4a47b42cc00f7277761d0c272e67c7fc4a7587be5a7b69f09e67035929990ab8a24c768529a9294518ea79528f1f8744061caf7853f236385a9731
  PATCHES
  # NVCC 13.2 miscompiles kernel pointers with std::optional parameters.
  fix-pq-kernel-optional.patch
  static-cuda-math.patch
  exclude-sources.patch
  # Unfiltered brute-force search no longer links cuSPARSE.
  split-filtered-brute-force.patch
  HEAD_REF
  main)

vcpkg_from_github(
  OUT_SOURCE_PATH
  RAPIDS_CMAKE_PATH
  REPO
  rapidsai/rapids-cmake
  REF
  v26.12.00
  SHA512
  b06a47011fd146e265f692671f91719befea8f7841dd1b2be6cb24bc16cf9cd32ca84a8fa32132fd9f646c435ab183e1b6d71ce07240b5a1b562cbe71a3500d2
  HEAD_REF
  main)

# rapids-cmake otherwise downloads the CPM release asset during configure.
include("${CMAKE_CURRENT_LIST_DIR}/../rapids_common.cmake")

vcpkg_from_github(
  OUT_SOURCE_PATH
  RAPIDS_LOGGER_PATH
  REPO
  rapidsai/rapids-logger
  REF
  v0.3.0
  SHA512
  0952bcd7c6579b0cc613e848c1d695466942d3a09d3f98af4c8fed97d23f5e7ad86d73603bfc58b55a4f33461b4e567716d0a70957935fefb896907bdf1074d1
  HEAD_REF
  main)

# cuvs CPM-clones raft (header-only, RAFT_COMPILE_LIBRARY OFF) via git; vcpkg
# builds offline (FETCHCONTENT_FULLY_DISCONNECTED=ON), so provide it locally.
vcpkg_from_github(
  OUT_SOURCE_PATH
  RAFT_PATH
  REPO
  NVIDIA/raft
  REF
  v26.12.00
  SHA512
  f83d4a19779f5993b6e1baa52fa472466048e098f89c07b18ecc1b51852789457ae904dfe051411f8ecd7463459f9e07e3e492bb88ef7ccf3d576b447a308875
  PATCHES
  "${CMAKE_CURRENT_LIST_DIR}/../raft/static-cuda-math.patch"
  HEAD_REF
  main)

# cutlass 4.1.0 pinned via cpp/cmake/patches/cutlass_override.json
# (header-only).
set(CUTLASS_VERSION 4.1.0)
vcpkg_from_github(
  OUT_SOURCE_PATH
  CUTLASS_PATH
  REPO
  NVIDIA/cutlass
  REF
  v${CUTLASS_VERSION}
  SHA512
  a8c2cdf772ea3b1a35bfc948ca70240477d6e8ee004ae9e487275a7b35e40424b2820396cbc827482ddb75172fcdf56372ea0d4d96ae6f3253369bd315de3ce6
  HEAD_REF
  main)

# cuco: rapids-cmake always_download forces a clone. Same pin as
# vcpkg_ports/cudf.
vcpkg_from_github(
  OUT_SOURCE_PATH
  CUCO_PATH
  REPO
  NVIDIA/cuCollections
  REF
  9f69f1f17c1c45a2dc4038c29a26dc42dee9847f
  SHA512
  9c9e86fadc918f624f117d04f290e477358d75b6dafb4ed2feb3821d46c23c2c81332c363862600b2f22f338c8092c66797bde901b2959e32220ed950442104d
  HEAD_REF
  dev)

# Patch rapids_logger to use vcpkg's spdlog::spdlog target instead of spdlog
vcpkg_replace_string(
  "${RAPIDS_LOGGER_PATH}/CMakeLists.txt"
  "set_target_properties(spdlog PROPERTIES POSITION_INDEPENDENT_CODE ON)"
  "set_target_properties(spdlog::spdlog PROPERTIES POSITION_INDEPENDENT_CODE ON)"
)

# zstd device code on CUDA 12 too (RAPIDS uses LZ4 there); needs a CUDA 12.4+
# driver, below the 12.8 floor.
vcpkg_replace_string("${SOURCE_PATH}/cpp/cmake/modules/ConfigureCUDA.cmake"
                     "TUNE_FOR rapids" "TUNE_FOR size")

# Sirius uses the existing brute-force and IVF-Flat kernels. Skip cuVS's
# optional cuTile generation so distribution builds need no cuda.tile package.
vcpkg_replace_string(
  "${SOURCE_PATH}/cpp/cmake/modules/generate_cutile_kernels.cmake"
  "  set_property(GLOBAL PROPERTY CUVS_CUTILE_ENABLED 0)\n"
  "  set_property(GLOBAL PROPERTY CUVS_CUTILE_ENABLED 0)\n  if(CUVS_DISABLE_CUTILE)\n    message(STATUS \"cuTile kernels disabled for the Sirius vcpkg port\")\n    return()\n  endif()\n"
)

# Sirius only uses brute-force and IVF-Flat search (src/cuda/vss/). Skip the
# sources of other algorithms; update this list when using more cuVS APIs.
set(CUVS_EXCLUDED_SOURCES
    "^src/cluster/(agglomerative|gmm_|single_linkage|spectral)"
    "^src/core/(bloom_filter|roaring)"
    "^src/distance/(kde|sparse_distance)"
    "^src/neighbors/(all_neighbors|ball_cover|brute_force_serialize|cagra|composite/|detail/cagra/|dynamic_batching|epsilon_neighborhood|iface/|ivf_binary|ivf_pq|ivf_rabitq|ivf_sq|nn_descent|refine/|roaring_bitmap_filter|scann/|sparse_brute_force|tiered_index|vamana)"
    "^src/(preprocessing|stats)/"
    "^generated_kernels/(cagra|ivf_pq|ivf_rabitq|ivf_sq)/")
list(JOIN CUVS_EXCLUDED_SOURCES "|" CUVS_EXCLUDE_SOURCES_REGEX)

# The opt-in CAGRA top-1 backend needs the excluded CAGRA search sources, and
# cuVS never selects it on its own.
vcpkg_replace_string(
  "${SOURCE_PATH}/cpp/src/distance/fused_distance_nn-inl.cuh"
  [[      detail::top_1_nn_cagra<DataT, IdxT>(
        handle, output, x, m, workspace, sqrt, *plan.tuning.cagra.index);
      return;]]
  [[      RAFT_FAIL("The CAGRA top-1 backend is not built");]])

# cuVS consumes RTCX, which is installed by the cuDF port and declared as a
# direct manifest dependency below. cuVS pins RTCX 0.1 and cuDF 0.2, whose
# version file only accepts requests for 0.2.
vcpkg_replace_string(
  "${SOURCE_PATH}/cpp/cmake/thirdparty/get_rtcx.cmake"
  [[set(RTCX_MIN_VERSION_cuvs "0.1")]] [[set(RTCX_MIN_VERSION_cuvs "0.2")]])

# Static link forces BUILD_TESTS/BUILD_C_LIBRARY/BUILD_CAGRA_HNSWLIB OFF (so no
# gtest/hnswlib source is needed). BUILD_MG_ALGOS OFF drops the multi-GPU/NCCL
# path. Sirius uses GPU brute-force and IVF-Flat; disable CPU OpenMP support.
vcpkg_cmake_configure(
  SOURCE_PATH
  "${SOURCE_PATH}/cpp"
  OPTIONS
  -DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE=${RAPIDS_CMAKE_PATH}
  -DCPM_DOWNLOAD_LOCATION=${CPM_CMAKE_PATH}
  -DCPM_LOCAL_PACKAGES_ONLY=ON
  -DCPM_rapids_logger_SOURCE=${RAPIDS_LOGGER_PATH}
  -DCPM_raft_SOURCE=${RAFT_PATH}
  -DCPM_NvidiaCutlass_SOURCE=${CUTLASS_PATH}
  -DCPM_cuco_SOURCE=${CUCO_PATH}
  -DBUILD_SHARED_LIBS=OFF
  -DCUDA_STATIC_MATH_LIBRARIES=ON
  -DBUILD_TESTS=OFF
  -DBUILD_C_LIBRARY=OFF
  -DBUILD_CAGRA_HNSWLIB=OFF
  -DBUILD_MG_ALGOS=OFF
  -DDISABLE_OPENMP=ON
  -DCUVS_NVTX=OFF
  -DCUVS_DISABLE_CUTILE=ON
  "-DCUVS_EXCLUDE_SOURCES_REGEX=${CUVS_EXCLUDE_SOURCES_REGEX}"
  "-DCMAKE_CUDA_ARCHITECTURES=${VCPKG_CUDA_ARCHITECTURES}"
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Static
  # GCC 15 diagnoses RAFT's error.hpp snprintf buffer sizing under cuVS -Werror.
  "-DCMAKE_CXX_FLAGS=-I${CURRENT_INSTALLED_DIR}/include -DCCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER -Wno-error=format-truncation"
  "-DCMAKE_CUDA_FLAGS=-I${CURRENT_INSTALLED_DIR}/include -DCCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER -Xcompiler=-Wno-error=format-truncation"
)

vcpkg_cmake_install()

vcpkg_cmake_config_fixup(PACKAGE_NAME cuvs CONFIG_PATH lib/cmake/cuvs)

# Static cuVS exports shared JIT dependencies; use the overlay redistributables.
vcpkg_replace_string(
  "${CURRENT_PACKAGES_DIR}/share/cuvs/cuvs-cuvs_static-static-targets.cmake"
  "CUDA::nvJitLink" "nvjitlink::nvjitlink_static")
vcpkg_replace_string(
  "${CURRENT_PACKAGES_DIR}/share/cuvs/cuvs-cuvs_static-static-targets.cmake"
  "CUDA::nvrtc" "nvrtc::nvrtc_static")
file(READ "${CURRENT_PACKAGES_DIR}/share/cuvs/cuvs-config.cmake" CUVS_CONFIG)
file(
  WRITE "${CURRENT_PACKAGES_DIR}/share/cuvs/cuvs-config.cmake"
  "include(CMakeFindDependencyMacro)\nfind_dependency(cusolver CONFIG)\nfind_dependency(curand CONFIG)\nfind_dependency(nvjitlink CONFIG)\nfind_dependency(nvrtc CONFIG)\n${CUVS_CONFIG}"
)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/share")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")

# CUTLASS kernels compiled into cuVS, and code cuVS adapts from other projects.
include(
  "${CMAKE_CURRENT_LIST_DIR}/../../../cmake/sirius-third-party-component.cmake")
sirius_third_party_component(
  "${CURRENT_PACKAGES_DIR}/share/${PORT}/third_party/cutlass"
  NAME
  "CUTLASS"
  VERSION
  "${CUTLASS_VERSION}"
  LICENSE
  "BSD-3-Clause"
  HOMEPAGE
  "https://github.com/NVIDIA/cutlass"
  FILES
  "${CUTLASS_PATH}/LICENSE.txt")
file(
  GLOB thirdparty_licenses
  LIST_DIRECTORIES false
  "${SOURCE_PATH}/thirdparty/LICENSES/*")
list(SORT thirdparty_licenses)
sirius_third_party_component(
  "${CURRENT_PACKAGES_DIR}/share/${PORT}/third_party/cuvs-derived"
  NAME
  "Code adapted in cuVS"
  VERSION
  "${VERSION}"
  LICENSE
  "MIT AND BSD-3-Clause AND Apache-2.0"
  HOMEPAGE
  "https://github.com/rapidsai/cuvs/tree/v${VERSION}/thirdparty"
  FILES
  ${thirdparty_licenses})
