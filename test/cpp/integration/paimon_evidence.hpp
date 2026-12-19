// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <yyjson.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace paimon_q {
namespace {
std::string read_file(std::filesystem::path const& path)
{
  std::ifstream input(path, std::ios::binary);
  input.exceptions(std::ios::badbit);
  if (!input.is_open()) throw std::runtime_error("Paimon input file is unreadable");
  std::string bytes;
  std::array<char, 4096> buffer;
  for (;;) {
    input.read(buffer.data(), buffer.size());
    bytes.append(buffer.data(), static_cast<std::size_t>(input.gcount()));
    if (input.eof()) return bytes;
    if (input.fail()) throw std::runtime_error("Paimon input file read failed");
  }
}

namespace qjson = duckdb_yyjson;

void unique_json_keys(qjson::yyjson_val* value)
{
  if (qjson::yyjson_is_obj(value)) {
    std::set<std::string> keys;
    std::size_t index, size;
    qjson::yyjson_val *key, *child;
    yyjson_obj_foreach(value, index, size, key, child)
    {
      if (!keys.emplace(qjson::yyjson_get_str(key), qjson::yyjson_get_len(key)).second)
        throw std::runtime_error("Duplicate Quent JSON key");
      unique_json_keys(child);
    }
  } else if (qjson::yyjson_is_arr(value)) {
    std::size_t index, size;
    qjson::yyjson_val* child;
    yyjson_arr_foreach(value, index, size, child) { unique_json_keys(child); }
  }
}

qjson::yyjson_val* qfield(qjson::yyjson_val* object, char const* name)
{
  if (!qjson::yyjson_is_obj(object)) throw std::runtime_error("Quent object missing");
  auto* field = qjson::yyjson_obj_get(object, name);
  if (!field) throw std::runtime_error("Quent field missing");
  return field;
}

std::string qstring(qjson::yyjson_val* value)
{
  if (!qjson::yyjson_is_str(value)) throw std::runtime_error("Quent string missing");
  return {qjson::yyjson_get_str(value), qjson::yyjson_get_len(value)};
}

std::uint64_t quint(qjson::yyjson_val* value)
{
  if (!qjson::yyjson_is_uint(value)) throw std::runtime_error("Quent unsigned integer missing");
  return qjson::yyjson_get_uint(value);
}
}  // namespace
}  // namespace paimon_q
