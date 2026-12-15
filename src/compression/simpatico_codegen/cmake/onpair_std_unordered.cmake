# SPDX-License-Identifier: Apache-2.0
#
# Patch for onpair_cpp: replaces boost::unordered_flat_map with
# std::unordered_map so Simpatico needs no Boost. Only the dictionary trainer
# and its longest-prefix matcher are compiled, and only they use the Boost
# container. Included with SRC_DIR set to the onpair_cpp source dir, which vcpkg
# builds provide pre-fetched, and DEST_DIR to where the patched copies go; the
# source dir is only read. A copy is rewritten only when its content changes, so
# a reconfigure does not rebuild the trainer.

if(NOT DEFINED SRC_DIR OR NOT DEFINED DEST_DIR)
  message(FATAL_ERROR "onpair_std_unordered.cmake: SRC_DIR or DEST_DIR not set")
endif()

# std::hash may not be specialized for std::pair of standard types, so the
# pair-keyed map takes its own hasher.
set(_pair_hash
    "namespace onpair::detail {\nstruct pair_hash {\n  std::size_t operator()(const std::pair<uint64_t, uint8_t>& p) const noexcept {\n    return std::hash<uint64_t>{}(p.first) ^ (std::hash<uint8_t>{}(p.second) << 1);\n  }\n};\n}  // namespace onpair::detail\n"
)

foreach(_file include/onpair/encoding/lpm.h
              src/onpair/encoding/training/trainer.cpp)
  file(READ "${SRC_DIR}/${_file}" _content)
  string(REPLACE "#include <boost/unordered/unordered_flat_map.hpp>"
                 "#include <unordered_map>" _content "${_content}")
  if(_file MATCHES "lpm.h$")
    string(
      REPLACE
        "boost::unordered_flat_map<std::pair<uint64_t, uint8_t>, Token>"
        "std::unordered_map<std::pair<uint64_t, uint8_t>, Token, ::onpair::detail::pair_hash>"
        _content
        "${_content}")
    string(
      REPLACE
        "#include <unordered_map>"
        "#include <unordered_map>\n#include <cstddef>\n#include <cstdint>\n#include <utility>\n${_pair_hash}"
        _content
        "${_content}")
  endif()
  string(REPLACE "boost::unordered_flat_map" "std::unordered_map" _content
                 "${_content}")
  if(_content MATCHES "boost")
    message(FATAL_ERROR "onpair_std_unordered.cmake: ${_file} still uses Boost")
  endif()
  set(_dest "${DEST_DIR}/${_file}")
  set(_existing "")
  if(EXISTS "${_dest}")
    file(READ "${_dest}" _existing)
  endif()
  if(NOT _content STREQUAL _existing)
    file(WRITE "${_dest}" "${_content}")
  endif()
endforeach()
