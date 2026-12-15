# Check that the Rust notice collector works with a vendored source and an empty
# Cargo cache.
cmake_minimum_required(VERSION 3.30.4)

find_program(cargo NAMES cargo REQUIRED)
find_program(rustc NAMES rustc REQUIRED)
execute_process(COMMAND "${rustc}" -vV
                OUTPUT_VARIABLE rust_version COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCH "host: ([^\r\n]+)" host "${rust_version}")
set(target "${CMAKE_MATCH_1}")

string(RANDOM LENGTH 8 run)
set(work "${CMAKE_CURRENT_BINARY_DIR}/build/rust-notices-test-${run}")
set(crate "${work}/vendor/notice-fixture")
file(
  WRITE "${work}/Cargo.toml"
  "[package]\nname = 'notice-test'\nversion = '0.1.0'\nedition = '2021'\n[dependencies]\nnotice-fixture = '=1.0.0'\n"
)
file(WRITE "${work}/src/lib.rs" "")
file(
  WRITE "${work}/.cargo/config.toml"
  "[source.crates-io]\nreplace-with = 'vendored'\n[source.vendored]\ndirectory = 'vendor'\n"
)
file(
  WRITE "${crate}/Cargo.toml"
  "[package]\nname = 'notice-fixture'\nversion = '1.0.0'\nedition = '2021'\nlicense = 'MIT'\nlicense-file = 'legal/LICENSE'\n"
)
file(WRITE "${crate}/src/lib.rs" "")
file(WRITE "${crate}/LICENSE" "Unused license\n")
file(WRITE "${crate}/legal/LICENSE" "Fixture license\n")
file(WRITE "${crate}/.cargo-checksum.json" "{\"files\":{},\"package\":null}\n")

set(ENV{CARGO_HOME} "${work}/empty-cargo-home")
set(ENV{CARGO_NET_OFFLINE} true)
execute_process(COMMAND "${cargo}" generate-lockfile --offline
                WORKING_DIRECTORY "${work}" COMMAND_ERROR_IS_FATAL ANY)

include(
  "${CMAKE_CURRENT_LIST_DIR}/../../../cmake/sirius-rust-third-party.cmake")
sirius_rust_third_party_components(
  "${work}/notices"
  CARGO
  "${cargo}"
  MANIFEST_PATH
  "${work}/Cargo.toml"
  PACKAGE
  notice-test
  TARGET
  "${target}")
set(notice "${work}/notices/rust-notice-fixture-1.0.0")
include("${notice}/component.cmake")
file(READ "${notice}/LICENSE" text)
if(NOT component_version STREQUAL "1.0.0"
   OR NOT component_license STREQUAL "MIT"
   OR NOT text STREQUAL "Fixture license\n"
   OR EXISTS "${work}/notices/rust-notice-test-0.1.0")
  message(FATAL_ERROR "Unexpected vendored crate notice")
endif()
file(REMOVE_RECURSE "${work}")
