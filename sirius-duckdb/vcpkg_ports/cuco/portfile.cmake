vcpkg_from_github(
  OUT_SOURCE_PATH
  SOURCE_PATH
  REPO
  NVIDIA/cuCollections
  REF
  9f69f1f17c1c45a2dc4038c29a26dc42dee9847f
  SHA512
  9c9e86fadc918f624f117d04f290e477358d75b6dafb4ed2feb3821d46c23c2c81332c363862600b2f22f338c8092c66797bde901b2959e32220ed950442104d
  HEAD_REF
  dev)

# cuco is header-only. Install just its include tree (headers live under
# include/cuco/...) plus a minimal config that exports an include-dir-only
# cuco::cuco target. We skip cuco's own CMake export, which would add a
# find_dependency(CCCL) chain -- Sirius gets CCCL from cudf.
file(COPY "${SOURCE_PATH}/include/cuco"
     DESTINATION "${CURRENT_PACKAGES_DIR}/include")

file(INSTALL "${CMAKE_CURRENT_LIST_DIR}/cuco-config.cmake"
     DESTINATION "${CURRENT_PACKAGES_DIR}/share/cuco")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")
