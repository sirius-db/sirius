/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "catch.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "sirius_extension.hpp"
#include "yaml_reader.hpp"

#include <duckdb.hpp>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

using namespace sirius;

TEST_CASE("yaml reader basic types", "[config_opt][basic]")
{
  auto node = YAML::Load(R"(
    int_value: 100
    double_value: 6.28
    string_value: "config setter test"
  )");

  int int_value       = 0;
  double double_value = 0.0;
  std::string string_value;

  yaml::reader r(node);
  r.optional("int_value", int_value);
  r.optional("double_value", double_value);
  r.optional("string_value", string_value);
  r.reject_unknown();

  REQUIRE(int_value == 100);
  REQUIRE(double_value == Approx(6.28));
  REQUIRE(string_value == "config setter test");
}

TEST_CASE("yaml reader optional missing field uses default", "[config_opt][optional]")
{
  auto node = YAML::Load("int_value: 100");

  int int_value       = 0;
  double double_value = 3.14;  // should remain unchanged

  yaml::reader r(node);
  r.optional("int_value", int_value);
  r.optional("double_value", double_value);
  r.reject_unknown();

  REQUIRE(int_value == 100);
  REQUIRE(double_value == 3.14);
}

TEST_CASE("yaml reader required field throws if missing", "[config_opt][required]")
{
  auto node = YAML::Load("int_value: 100");

  int int_value = 0;
  std::string name;

  yaml::reader r(node);
  r.optional("int_value", int_value);
  REQUIRE_THROWS_AS(r.required("name", name), std::runtime_error);
}

TEST_CASE("yaml reader validation rejects out-of-range", "[config_opt][conditional]")
{
  auto node = YAML::Load("value: 100");

  int value = 0;
  yaml::reader r(node);
  REQUIRE_THROWS_AS(r.optional("value", value, yaml::greater_than<int>{150}), std::runtime_error);
  REQUIRE(value == 0);  // value should not be changed due to validation failure
}

TEST_CASE("yaml reader validation with fraction", "[config_opt][conditional]")
{
  auto node = YAML::Load("f: 1.5");
  double f  = 0.5;

  yaml::reader r(node);
  REQUIRE_THROWS_AS(r.optional("f", f, yaml::fraction<double>{}), std::runtime_error);
  REQUIRE(f == 0.5);  // unchanged
}

TEST_CASE("yaml reader byte suffix parsing", "[config_opt][bytes]")
{
  SECTION("plain integers work with bytes()")
  {
    auto node          = YAML::Load("size: 1024");
    std::uint64_t size = 0;
    yaml::reader r(node);
    r.optional("size", yaml::bytes(size));
    REQUIRE(size == 1024);
  }

  SECTION("binary suffixes (Ki/KiB = 1024)")
  {
    auto node       = YAML::Load(R"(a: "4Ki"
b: "4KiB"
c: "1GiB"
d: "2MiB")");
    std::uint64_t a = 0, b = 0, c = 0, d = 0;
    yaml::reader r(node);
    r.optional("a", yaml::bytes(a));
    r.optional("b", yaml::bytes(b));
    r.optional("c", yaml::bytes(c));
    r.optional("d", yaml::bytes(d));
    REQUIRE(a == 4 * 1024ULL);
    REQUIRE(b == 4 * 1024ULL);
    REQUIRE(c == 1ULL * 1024 * 1024 * 1024);
    REQUIRE(d == 2ULL * 1024 * 1024);
  }

  SECTION("decimal suffixes (K/KB/G/GB = 1000)")
  {
    auto node       = YAML::Load(R"(a: "4K"
b: "4KB"
c: "1G"
d: "1T")");
    std::uint64_t a = 0, b = 0, c = 0, d = 0;
    yaml::reader r(node);
    r.optional("a", yaml::bytes(a));
    r.optional("b", yaml::bytes(b));
    r.optional("c", yaml::bytes(c));
    r.optional("d", yaml::bytes(d));
    REQUIRE(a == 4000ULL);
    REQUIRE(b == 4000ULL);
    REQUIRE(c == 1000ULL * 1000 * 1000);
    REQUIRE(d == 1000ULL * 1000 * 1000 * 1000);
  }

  SECTION("fractional values")
  {
    auto node        = YAML::Load(R"(si: "1.5G"
bi: "1.5Gi")");
    std::uint64_t si = 0, bi = 0;
    yaml::reader r(node);
    r.optional("si", yaml::bytes(si));
    r.optional("bi", yaml::bytes(bi));
    REQUIRE(si == static_cast<std::uint64_t>(1.5 * 1000 * 1000 * 1000));
    REQUIRE(bi == static_cast<std::uint64_t>(1.5 * 1024 * 1024 * 1024));
  }

  SECTION("string suffix on plain integer field is rejected")
  {
    auto node = YAML::Load(R"(count: "4Ki")");
    int count = 0;
    yaml::reader r(node);
    REQUIRE_THROWS(r.optional("count", count));
  }

  SECTION("invalid suffix throws")
  {
    auto node          = YAML::Load(R"(size: "8X")");
    std::uint64_t size = 0;
    yaml::reader r(node);
    REQUIRE_THROWS_AS(r.optional("size", size), std::runtime_error);
  }
}

TEST_CASE("parse_duration time suffix parsing", "[config_opt][duration]")
{
  using namespace std::chrono_literals;

  SECTION("all supported units")
  {
    REQUIRE(yaml::parse_duration("500ns") == 500ns);
    REQUIRE(yaml::parse_duration("500us") == 500us);
    REQUIRE(yaml::parse_duration("10ms") == 10ms);
    REQUIRE(yaml::parse_duration("2s") == 2s);
    REQUIRE(yaml::parse_duration("3min") == 3min);
    REQUIRE(yaml::parse_duration("1h") == 1h);
  }

  SECTION("long-form and alias suffixes")
  {
    REQUIRE(yaml::parse_duration("500nsec") == 500ns);
    REQUIRE(yaml::parse_duration("500usec") == 500us);
    REQUIRE(yaml::parse_duration("10msec") == 10ms);
    REQUIRE(yaml::parse_duration("2sec") == 2s);
    REQUIRE(yaml::parse_duration("2seconds") == 2s);
    REQUIRE(yaml::parse_duration("3m") == 3min);
    REQUIRE(yaml::parse_duration("3minutes") == 3min);
    REQUIRE(yaml::parse_duration("1hr") == 1h);
    REQUIRE(yaml::parse_duration("1hours") == 1h);
  }

  SECTION("case-insensitive suffixes")
  {
    REQUIRE(yaml::parse_duration("10MS") == 10ms);
    REQUIRE(yaml::parse_duration("2S") == 2s);
    REQUIRE(yaml::parse_duration("1H") == 1h);
  }

  SECTION("whitespace between number and unit") { REQUIRE(yaml::parse_duration("10 ms") == 10ms); }

  SECTION("fractional values round down to nanoseconds")
  {
    REQUIRE(yaml::parse_duration("1.5s") == 1500ms);
    REQUIRE(yaml::parse_duration("2.5ms") == 2500us);
  }

  SECTION("bare numbers are rejected")
  {
    REQUIRE_THROWS_AS(yaml::parse_duration("10"), std::runtime_error);
  }

  SECTION("empty value is rejected")
  {
    REQUIRE_THROWS_AS(yaml::parse_duration(""), std::runtime_error);
  }

  SECTION("unknown suffix is rejected")
  {
    REQUIRE_THROWS_AS(yaml::parse_duration("10years"), std::runtime_error);
  }
}

TEST_CASE("yaml reader duration parsing", "[config_opt][duration]")
{
  using namespace std::chrono_literals;

  SECTION("reads a suffixed string into a milliseconds field")
  {
    auto node = YAML::Load(R"(period: "250ms")");
    std::chrono::milliseconds period{0};
    yaml::reader r(node);
    r.optional("period", period);
    REQUIRE(period == 250ms);
  }

  SECTION("converts units to the target duration type")
  {
    auto node = YAML::Load(R"(period: "2s")");
    std::chrono::milliseconds period{0};
    yaml::reader r(node);
    r.optional("period", period);
    REQUIRE(period == 2000ms);
  }

  SECTION("finer-grained input truncates to target resolution")
  {
    auto node = YAML::Load(R"(period: "1500us")");
    std::chrono::milliseconds period{0};
    yaml::reader r(node);
    r.optional("period", period);
    REQUIRE(period == 1ms);  // 1500us -> 1ms after duration_cast truncation
  }

  SECTION("missing optional field leaves default untouched")
  {
    auto node = YAML::Load(R"(other: 5)");
    std::chrono::milliseconds period{10};
    yaml::reader r(node);
    r.optional("period", period);
    REQUIRE(period == 10ms);
  }

  SECTION("bare number is interpreted in the field's native unit")
  {
    auto node = YAML::Load(R"(period: 10)");
    std::chrono::milliseconds ms_period{0};
    std::chrono::seconds s_period{0};
    yaml::reader r(node);
    r.optional("period", ms_period);
    REQUIRE(ms_period == 10ms);
    yaml::reader r2(node);
    r2.optional("period", s_period);
    REQUIRE(s_period == 10s);
  }
}

TEST_CASE("yaml reader arrays", "[config_opt][array]")
{
  auto node = YAML::Load(R"(
    int_value: [1, 2, 3, 4, 5]
    double_value: [6.28, 3.14]
    string_value: ["config setter test", "another string"]
  )");

  std::vector<int> int_values;
  std::vector<double> double_values;
  std::vector<std::string> string_values;

  yaml::reader r(node);
  r.optional("int_value", int_values);
  r.optional("double_value", double_values);
  r.optional("string_value", string_values);
  r.reject_unknown();

  REQUIRE(int_values == std::vector<int>{1, 2, 3, 4, 5});
  REQUIRE(double_values == std::vector<double>{6.28, 3.14});
  REQUIRE(string_values == std::vector<std::string>{"config setter test", "another string"});
}

// ================ Struct with from_yaml ================= //

struct complex_config {
  int int_value   = 0;
  bool bool_value = false;
  std::vector<std::string> string_values;

  static void from_yaml(const YAML::Node& node, complex_config& opt)
  {
    yaml::reader r(node);
    r.optional("int_value", opt.int_value);
    r.optional("bool_value", opt.bool_value);
    r.optional("string_values", opt.string_values);
    r.reject_unknown();
  }
};

TEST_CASE("yaml reader nested struct via from_yaml", "[config_opt][complex]")
{
  auto node = YAML::Load(R"(
    cfg:
      int_value: 100
      bool_value: true
      string_values: ["config setter test", "another string"]
  )");

  complex_config cfg;
  yaml::reader r(node);
  r.optional("cfg", cfg);
  r.reject_unknown();

  REQUIRE(cfg.int_value == 100);
  REQUIRE(cfg.bool_value == true);
  REQUIRE(cfg.string_values == std::vector<std::string>{"config setter test", "another string"});
}

TEST_CASE("yaml reader list of structs", "[config_opt][complex]")
{
  auto node = YAML::Load(R"(
    cfgs:
      - int_value: 100
        bool_value: true
        string_values: ["config setter test", "another string"]
      - int_value: 200
        bool_value: false
        string_values: ["second config", "more strings"]
  )");

  std::vector<complex_config> cfgs;
  yaml::reader r(node);
  r.optional("cfgs", cfgs);
  r.reject_unknown();

  REQUIRE(cfgs.size() == 2);
  REQUIRE(cfgs[0].int_value == 100);
  REQUIRE(cfgs[0].bool_value == true);
  REQUIRE(cfgs[0].string_values ==
          std::vector<std::string>{"config setter test", "another string"});
  REQUIRE(cfgs[1].int_value == 200);
  REQUIRE(cfgs[1].bool_value == false);
  REQUIRE(cfgs[1].string_values == std::vector<std::string>{"second config", "more strings"});
}

// ================ Enums ================= //

namespace ee {

enum class fruit { apple, banana, orange };

enum class color { red, green, blue };

bool string_to_enum(std::string_view sv, color& c)
{
  static const std::unordered_map<std::string_view, color> str_to_color = {
    {"red", color::red},
    {"green", color::green},
    {"blue", color::blue},
  };
  auto it = str_to_color.find(sv);
  if (it != str_to_color.end()) {
    c = it->second;
    return true;
  }
  return false;
}

bool enum_to_string(color c, std::string& sv)
{
  static const std::unordered_map<color, std::string> color_to_str = {
    {color::red, "red"},
    {color::green, "green"},
    {color::blue, "blue"},
  };
  auto it = color_to_str.find(c);
  if (it != color_to_str.end()) {
    sv = it->second;
    return true;
  }
  return false;
}
}  // namespace ee

TEST_CASE("yaml reader enum arrays", "[config_opt][enum]")
{
  auto node = YAML::Load(R"(
    colors: ["red", "green", "blue"]
    fruits: [0, 1, 2]
  )");

  std::vector<ee::color> colors;
  std::vector<ee::fruit> fruits;

  yaml::reader r(node);
  r.optional("colors", colors);
  r.optional("fruits", fruits);
  r.reject_unknown();

  REQUIRE(colors.size() == 3);
  REQUIRE(colors[0] == ee::color::red);
  REQUIRE(colors[1] == ee::color::green);
  REQUIRE(colors[2] == ee::color::blue);

  REQUIRE(fruits.size() == 3);
  REQUIRE(fruits[0] == ee::fruit::apple);
  REQUIRE(fruits[1] == ee::fruit::banana);
  REQUIRE(fruits[2] == ee::fruit::orange);
}

// ================ Nested structs ================= //

struct nested_config {
  int int_value = 0;
  complex_config cfg;

  static void from_yaml(const YAML::Node& node, nested_config& opt)
  {
    yaml::reader r(node);
    r.optional("int_value", opt.int_value);
    r.optional("inner", opt.cfg);
    r.reject_unknown();
  }
};

TEST_CASE("yaml reader deeply nested struct", "[config_opt][nested]")
{
  auto node = YAML::Load(R"(
    cfg:
      int_value: 100
      inner:
        int_value: 200
        bool_value: true
        string_values: ["nested config test", "another nested string"]
  )");

  nested_config cfg;
  yaml::reader r(node);
  r.optional("cfg", cfg);
  r.reject_unknown();

  REQUIRE(cfg.int_value == 100);
  REQUIRE(cfg.cfg.int_value == 200);
  REQUIRE(cfg.cfg.bool_value == true);
  REQUIRE(cfg.cfg.string_values ==
          std::vector<std::string>{"nested config test", "another nested string"});
}

// ================ Unknown key detection ================= //

TEST_CASE("yaml reader rejects unknown keys", "[config_opt][unregistered]")
{
  SECTION("single unregistered key throws")
  {
    auto node = YAML::Load(R"(
      int_value: 42
      unknown_key: "surprise"
    )");

    int int_value = 0;
    yaml::reader r(node);
    r.optional("int_value", int_value);
    REQUIRE_THROWS_AS(r.reject_unknown(), std::runtime_error);
  }

  SECTION("all keys registered does not throw")
  {
    auto node = YAML::Load(R"(
      int_value: 42
      double_value: 3.14
    )");

    int int_value       = 0;
    double double_value = 0.0;
    yaml::reader r(node);
    r.optional("int_value", int_value);
    r.optional("double_value", double_value);
    REQUIRE_NOTHROW(r.reject_unknown());
  }
}

TEST_CASE("yaml reader nested struct rejects unknown keys", "[config_opt][unknown_key]")
{
  auto node = YAML::Load(R"(
    cfg:
      int_value: 100
      typo_field: 999
  )");

  complex_config cfg;
  yaml::reader r(node);
  REQUIRE_THROWS_AS(r.optional("cfg", cfg), std::runtime_error);
}

// ================ optional_node ================= //

TEST_CASE("yaml reader optional_node", "[config_opt][optional_node]")
{
  auto node = YAML::Load(R"(
    present: 42
  )");

  yaml::reader r(node);
  auto present = r.optional_node("present");
  auto missing = r.optional_node("missing");
  r.reject_unknown();

  REQUIRE(present.has_value());
  REQUIRE(present->as<int>() == 42);
  REQUIRE_FALSE(missing.has_value());
}

// ================ error context ================= //

TEST_CASE("yaml reader error messages include context", "[config_opt][errors]")
{
  auto node = YAML::Load("value: not_a_number");

  int value = 0;
  yaml::reader r(node, "test.section");
  try {
    r.required("value", value);
    FAIL("expected exception");
  } catch (const std::runtime_error& e) {
    std::string msg = e.what();
    REQUIRE(msg.find("test.section.value") != std::string::npos);
  }
}

// ================ enable_partition_coalesce ================= //

namespace {

/// Write @p text to a fresh per-process YAML file and load it into a sirius_config.
sirius::operator_params load_operator_params_from_yaml(std::string const& tag,
                                                       std::string const& text)
{
  auto const path = std::filesystem::temp_directory_path() /
                    ("sirius_coalesce_" + tag + "_" + std::to_string(::getpid()) + ".yaml");
  {
    std::ofstream out(path);
    out << text;
    REQUIRE(out);
  }
  sirius::sirius_config cfg;
  cfg.load_from_file(path);
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return cfg.get_operator_params();
}

bool current_partition_coalesce_setting(duckdb::Connection& con)
{
  auto result = con.Query("SELECT current_setting('enable_partition_coalesce');");
  REQUIRE_FALSE(result->HasError());
  return duckdb::BooleanValue::Get(result->GetValue(0, 0));
}

}  // namespace

TEST_CASE("operator_params enable_partition_coalesce defaults to false",
          "[config_opt][partition_coalesce]")
{
  REQUIRE_FALSE(sirius::operator_params{}.enable_partition_coalesce);
}

TEST_CASE("yaml operator_params enable_partition_coalesce: true parses to true",
          "[config_opt][partition_coalesce]")
{
  auto const params = load_operator_params_from_yaml("on",
                                                     "sirius:\n"
                                                     "  operator_params:\n"
                                                     "    enable_partition_coalesce: true\n");
  REQUIRE(params.enable_partition_coalesce);
}

TEST_CASE("yaml operator_params without enable_partition_coalesce keeps default false",
          "[config_opt][partition_coalesce]")
{
  auto const params = load_operator_params_from_yaml("missing",
                                                     "sirius:\n"
                                                     "  operator_params:\n"
                                                     "    enable_dynamic_zone_map_filter: true\n");
  REQUIRE(params.enable_dynamic_zone_map_filter);
  REQUIRE_FALSE(params.enable_partition_coalesce);
}

TEST_CASE("SET / RESET enable_partition_coalesce round-trips through operator_params",
          "[config_opt][partition_coalesce]")
{
  duckdb::DuckDB db(nullptr);
  try {
    db.LoadStaticExtension<duckdb::SiriusExtension>();
  } catch (std::exception const& e) {
    auto const msg = std::string{e.what()};
    if (msg.find("already exists") == std::string::npos &&
        msg.find("already loaded") == std::string::npos) {
      throw;
    }
  }
  duckdb::Connection con(db);

  // Register a fresh (uninitialized) SiriusContext so the SET callback has operator_params to
  // write, independent of whether a SIRIUS_CONFIG_FILE was picked up at extension load.
  con.context->registered_state->Remove("sirius_state");
  auto sirius_ctx = duckdb::make_shared_ptr<duckdb::SiriusContext>();
  con.context->registered_state->Insert("sirius_state", sirius_ctx);
  auto& params = sirius_ctx->get_config().get_operator_params();

  REQUIRE_FALSE(current_partition_coalesce_setting(con));
  REQUIRE_FALSE(params.enable_partition_coalesce);

  auto set_result = con.Query("SET enable_partition_coalesce = true;");
  REQUIRE_FALSE(set_result->HasError());
  REQUIRE(current_partition_coalesce_setting(con));
  REQUIRE(params.enable_partition_coalesce);

  auto reset_result = con.Query("RESET enable_partition_coalesce;");
  REQUIRE_FALSE(reset_result->HasError());
  REQUIRE_FALSE(current_partition_coalesce_setting(con));
  REQUIRE_FALSE(params.enable_partition_coalesce);
}

TEST_CASE("yaml operator_params enable_partition_coalesce: false parses to false",
          "[config_opt][partition_coalesce]")
{
  auto const params = load_operator_params_from_yaml("off",
                                                     "sirius:\n"
                                                     "  operator_params:\n"
                                                     "    enable_partition_coalesce: false\n");
  REQUIRE_FALSE(params.enable_partition_coalesce);
}

TEST_CASE("yaml operator_params enable_partition_coalesce rejects a non-boolean value",
          "[config_opt][partition_coalesce]")
{
  REQUIRE_THROWS(load_operator_params_from_yaml("bad",
                                                "sirius:\n"
                                                "  operator_params:\n"
                                                "    enable_partition_coalesce: maybe\n"));
}

TEST_CASE("SET enable_partition_coalesce without a SiriusContext is a harmless no-op",
          "[config_opt][partition_coalesce]")
{
  duckdb::DuckDB db(nullptr);
  try {
    db.LoadStaticExtension<duckdb::SiriusExtension>();
  } catch (std::exception const& e) {
    auto const msg = std::string{e.what()};
    if (msg.find("already exists") == std::string::npos &&
        msg.find("already loaded") == std::string::npos) {
      throw;
    }
  }
  duckdb::Connection con(db);
  con.context->registered_state->Remove("sirius_state");

  auto set_result = con.Query("SET enable_partition_coalesce = true;");
  REQUIRE_FALSE(set_result->HasError());
  // DuckDB still records the setting even though there are no operator_params to update.
  REQUIRE(current_partition_coalesce_setting(con));

  auto reset_result = con.Query("RESET enable_partition_coalesce;");
  REQUIRE_FALSE(reset_result->HasError());
  REQUIRE_FALSE(current_partition_coalesce_setting(con));
}
