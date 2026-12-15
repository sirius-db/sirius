# PTX compiler static redistributable, which the static NVRTC and nvJitLink of
# the nvrtc and nvjitlink ports link.
#
# Those ports must not take it from the build machine's CUDA toolkit
# (CUDA::nvptxcompiler_static): the toolkit can be of another CUDA release than
# the redistributables, and NVRTC then fails every compilation with "failed with
# an internal error" (seen on x86_64 with NVRTC 13.5.37 and the PTX compiler of
# 13.4.92). Keep this version equal to that of the nvrtc and nvjitlink ports.
vcpkg_check_linkage(ONLY_STATIC_LIBRARY)

if(NOT DEFINED VCPKG_CUDA_VERSION)
  message(
    FATAL_ERROR
      "VCPKG_CUDA_VERSION not set. Set the VCPKG_CUDA_VERSION environment variable to 12 or 13."
  )
endif()
set(CUDA_VERSION "${VCPKG_CUDA_VERSION}")

# CUDA 13 ships the PTX compiler as its own redist component, CUDA 12 inside
# cuda_nvcc.
if(CUDA_VERSION STREQUAL "13")
  set(NVPTXCOMPILER_VERSION "13.5.37")
  set(NVPTXCOMPILER_COMPONENT "libnvptxcompiler")
elseif(CUDA_VERSION STREQUAL "12")
  set(NVPTXCOMPILER_VERSION "12.9.86")
  set(NVPTXCOMPILER_COMPONENT "cuda_nvcc")
else()
  message(
    FATAL_ERROR "Unsupported CUDA version: ${CUDA_VERSION}. Supported: 12, 13")
endif()

if(VCPKG_TARGET_ARCHITECTURE STREQUAL "x64")
  set(NVPTXCOMPILER_PLATFORM "linux-x86_64")
  if(CUDA_VERSION STREQUAL "13")
    set(NVPTXCOMPILER_SHA512
        "c51b7df1b75bc5cbc1f5c18383dd69e5f2a6b5b1b59730f7dcd8d76a1ced56a30081d0b8ce76bb3b63960dbba9303fcca04a27917f13e2344919ef54dbc56ef8"
    )
  else()
    set(NVPTXCOMPILER_SHA512
        "5f6d1452f1861f2baf087691e537d78408cca38f25b4859d207e5c5f37528db569f61a120684a69ef63610f390599350b8088511df20364774a0ccc99eccf44d"
    )
  endif()
elseif(VCPKG_TARGET_ARCHITECTURE STREQUAL "arm64")
  set(NVPTXCOMPILER_PLATFORM "linux-sbsa")
  if(CUDA_VERSION STREQUAL "13")
    set(NVPTXCOMPILER_SHA512
        "5093f62b286e0c10525dac6254c74c5a4ad8ae3dc9451a640dab39d95cb4d09c6c91301d155d629ed33cea9470fc0849cc6eedae39178c243cb8016f08df4956"
    )
  else()
    set(NVPTXCOMPILER_SHA512
        "3f16b6cbd307b7f2e7e44f12c3cddfd16d0c0df0766c66b61a63a83f4c773c0c4d459007b1ba09cec9e4c341ee7f30c6d4c8ecb0fb0f8a00fab6b724b146c66f"
    )
  endif()
else()
  message(FATAL_ERROR "Unsupported architecture: ${VCPKG_TARGET_ARCHITECTURE}")
endif()

vcpkg_download_distfile(
  ARCHIVE
  URLS
  "https://developer.download.nvidia.com/compute/cuda/redist/${NVPTXCOMPILER_COMPONENT}/${NVPTXCOMPILER_PLATFORM}/${NVPTXCOMPILER_COMPONENT}-${NVPTXCOMPILER_PLATFORM}-${NVPTXCOMPILER_VERSION}-archive.tar.xz"
  FILENAME
  "${NVPTXCOMPILER_COMPONENT}-${NVPTXCOMPILER_PLATFORM}-${NVPTXCOMPILER_VERSION}-archive.tar.xz"
  SHA512
  ${NVPTXCOMPILER_SHA512})

vcpkg_extract_source_archive(SOURCE_PATH ARCHIVE "${ARCHIVE}")

file(INSTALL "${SOURCE_PATH}/include/nvPTXCompiler.h"
     DESTINATION "${CURRENT_PACKAGES_DIR}/include")
file(INSTALL "${SOURCE_PATH}/lib/libnvptxcompiler_static.a"
     DESTINATION "${CURRENT_PACKAGES_DIR}/lib")
file(INSTALL "${CMAKE_CURRENT_LIST_DIR}/nvptxcompiler-config.cmake"
     DESTINATION "${CURRENT_PACKAGES_DIR}/share/nvptxcompiler")
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")
