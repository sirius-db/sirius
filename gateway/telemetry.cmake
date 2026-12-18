# The gateway's Quent bridge: the shared telemetry-bridge crate without NVTX.
include(FetchContent)
FetchContent_Declare(
  Corrosion
  GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
  GIT_TAG v0.6.1
  FIND_PACKAGE_ARGS 0.6 CONFIG)
FetchContent_MakeAvailable(Corrosion)

corrosion_import_crate(
  MANIFEST_PATH ${CMAKE_CURRENT_LIST_DIR}/../rust/Cargo.toml CRATES
  sirius-gateway LOCKED)

# build.rs stages the generated C++ headers here, apart from Sirius's NVTX ones.
set(GATEWAY_TELEMETRY_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/telemetry/include)
corrosion_set_env_vars(
  sirius_gateway
  "SIRIUS_TELEMETRY_BRIDGE_INCLUDE_DIR=${GATEWAY_TELEMETRY_INCLUDE_DIR}")
target_include_directories(
  sirius_gateway INTERFACE $<BUILD_INTERFACE:${GATEWAY_TELEMETRY_INCLUDE_DIR}>)

# Workers load Sirius into DuckDB. Its NVTX bridge uses the same symbols with
# different signatures, so hide the gateway archive and inline C++ code.
target_link_options(
  sirius_gateway INTERFACE
  "LINKER:--exclude-libs,$<TARGET_FILE_NAME:sirius_gateway-static>")
target_compile_options(sirius_gateway INTERFACE -fvisibility=hidden)
