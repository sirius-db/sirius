// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/plan_internal.hpp"

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <sirius-c/plan/plan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <latch>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace {
using sirius::c_api::plan::local_file;
using sirius::c_api::plan::parquet_scan;
using sirius::c_api::plan::s3_object;

static_assert(!std::is_default_constructible_v<parquet_scan>);
static_assert(!std::is_constructible_v<parquet_scan, std::string>);
static_assert(!std::is_constructible_v<parquet_scan, const char*, size_t>);
static_assert(!std::is_constructible_v<parquet_scan, parquet_scan::source_type>);
static_assert(!std::is_constructible_v<parquet_scan, local_file>);
static_assert(!std::is_constructible_v<parquet_scan, s3_object>);

constexpr std::string_view redacted_scan_line = "ParquetScan(uri=\"s3://<redacted>\")\n";

template <class T, auto Drop>
using handle            = std::unique_ptr<T, decltype(Drop)>;
using schema_handle     = handle<sirius_schema, sirius_schema_release>;
using node_handle       = handle<sirius_plan_node, sirius_plan_node_release>;
using expression_handle = handle<sirius_expression, sirius_expression_release>;
using plan_handle       = handle<sirius_plan, sirius_plan_release>;

schema_handle schema()
{
  const sirius_field fields[] = {{"id", 2, SIRIUS_TYPE_INT64, 1},
                                 {"active", 6, SIRIUS_TYPE_BOOLEAN, 0}};
  sirius_schema* out          = nullptr;
  REQUIRE(sirius_schema_create(fields, 2, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_schema_release};
}
node_handle scan(const sirius_schema* schema, std::string_view path = "missing.parquet")
{
  sirius_plan_node* out = nullptr;
  REQUIRE(sirius_plan_scan_parquet(path.data(), path.size(), schema, &out, nullptr) ==
          SIRIUS_SUCCESS);
  REQUIRE(out != nullptr);
  return {out, sirius_plan_node_release};
}
expression_handle column(const sirius_plan_node* scan, size_t index)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_column(scan, index, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle literal(int64_t value)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_int64(value, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle truth()
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_boolean(1, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle compare(const sirius_expression* left, const sirius_expression* right)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_compare(left, SIRIUS_COMPARISON_EQUAL, right, &out, nullptr) ==
          SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
node_handle filter(const sirius_plan_node* input, const sirius_expression* predicate)
{
  sirius_plan_node* out = nullptr;
  REQUIRE(sirius_plan_filter(input, predicate, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_plan_node_release};
}
plan_handle plan(const sirius_plan_node* root)
{
  sirius_plan* out = nullptr;
  REQUIRE(sirius_plan_from_root(root, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_plan_release};
}

void check_s3_scan(const sirius_plan_node* node,
                   std::string_view location,
                   std::string_view bucket,
                   std::string_view key)
{
  auto const* stored = std::get_if<parquet_scan>(&node->value);
  REQUIRE(stored != nullptr);
  auto const* object = std::get_if<s3_object>(&stored->source());
  REQUIRE(object != nullptr);
  std::string_view const uri = object->uri;
  REQUIRE(uri == location);
  auto const end = object->bucket_end;
  REQUIRE(end == 5 + bucket.size());
  REQUIRE(end < uri.size());
  CHECK(uri[end] == '/');
  CHECK(uri.substr(5, end - 5) == bucket);
  CHECK(uri.substr(end + 1) == key);

  auto result                        = plan(node);
  std::string_view const description = sirius_plan_describe(result.get());
  CHECK(description.starts_with(redacted_scan_line));
  CHECK(description.find("BucketCanary") == std::string_view::npos);
  CHECK(description.find("KeyCanary") == std::string_view::npos);
}

bool builds_redacted_scan(const sirius_schema* fields, std::string_view uri)
{
  sirius_plan_node* raw_node = nullptr;
  auto status = sirius_plan_scan_parquet(uri.data(), uri.size(), fields, &raw_node, nullptr);
  node_handle node(raw_node, sirius_plan_node_release);
  if (status != SIRIUS_SUCCESS || !node) { return false; }
  sirius_plan* raw_plan = nullptr;
  status                = sirius_plan_from_root(node.get(), &raw_plan, nullptr);
  plan_handle result(raw_plan, sirius_plan_release);
  if (status != SIRIUS_SUCCESS || !result || sirius_plan_root(result.get()) != node.get()) {
    return false;
  }
  auto text = sirius_plan_describe(result.get());
  if (!text) { return false; }
  std::string_view const description(text);
  return description.starts_with(redacted_scan_line) &&
         description.find("BucketCanary") == std::string_view::npos &&
         description.find("KeyCanary") == std::string_view::npos;
}

std::string refusal_message(const sirius_schema* fields, const char* data, size_t size)
{
  std::string message;
  for (bool want_error : {false, true}) {
    auto* const sentinel = reinterpret_cast<sirius_plan_node*>(uintptr_t{1});
    auto* out            = sentinel;
    sirius_error* error  = nullptr;
    const auto status =
      sirius_plan_scan_parquet(data, size, fields, &out, want_error ? &error : nullptr);
    node_handle result(out == sentinel ? nullptr : out, sirius_plan_node_release);
    handle<sirius_error, sirius_error_destroy> diagnostic(error, sirius_error_destroy);
    CHECK(status == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    sirius_field field{};
    REQUIRE(sirius_schema_field(fields, 0, &field, nullptr) == SIRIUS_SUCCESS);
    REQUIRE(field.name != nullptr);
    CHECK(std::string_view(field.name, field.name_size) == "id");
    if (want_error) {
      REQUIRE(diagnostic != nullptr);
      message.assign(sirius_error_message(error), sirius_error_message_size(error));
      CHECK_FALSE(message.empty());
      if (data && size) {
        CHECK(message.find("Canary") == std::string::npos);
        CHECK(message.find("SECRET") == std::string::npos);
      }
    }
  }
  return message;
}

// The output columns of a node, as `name Type?`.
std::string columns_of(const sirius_plan_node* node)
{
  constexpr std::array types{"Boolean", "Int64", "String", "Float64", "Date32", "Int32"};
  auto* fields = sirius_plan_node_schema(node);
  std::string text;
  for (size_t i = 0; i < sirius_schema_field_count(fields); ++i) {
    sirius_field field{};
    REQUIRE(sirius_schema_field(fields, i, &field, nullptr) == SIRIUS_SUCCESS);
    text += (i ? ", " : "") + std::string(field.name, field.name_size) + " " +
            types[field.type - 1] + (field.nullable ? "?" : "");
  }
  return text;
}
}  // namespace

TEST_CASE("C Parquet scans keep exact S3 source bytes but hide the whole URI", "[public_plan]")
{
  struct parts {
    std::string_view scheme, bucket, key;
  };
  constexpr parts locations[]{{"s3://", "bucket", "file"},
                              {"S3://", "Bucket", "a:b* c\xff"},
                              {"s3://", "b", "k@part"},
                              {"s3://", "b", "k%40part"},
                              {"s3://", "b", "a//c"},
                              {"s3://", "b", "./c"},
                              {"s3://", "b", "a/../c"},
                              {"s3://", "b", "a%20b"},
                              {"s3://", "b", "dir/"},
                              {"s3://", "BucketCanary_9.-", "KeyCanary"},
                              {"S3://", "BucketCanary", "KeyCanary:a* b\xff"},
                              {"S3://", "BucketCanary", "KeyCanary@part"},
                              {"s3://", "BucketCanary", "KeyCanary%2Fpart"},
                              {"s3://", "BucketCanary", "KeyCanary/part"},
                              {"s3://", "...", "k"},
                              {"s3://", "-b", "k"},
                              {"s3://", "_b", "k"}};
  auto fields = schema();
  for (auto const& [scheme, bucket, key] : locations) {
    std::string const location = std::string(scheme).append(bucket).append("/").append(key);
    CAPTURE(location);
    std::string caller(location);
    sirius_plan_node* out = nullptr;
    const auto status =
      sirius_plan_scan_parquet(caller.data(), caller.size(), fields.get(), &out, nullptr);
    node_handle node(out, sirius_plan_node_release);
    CHECK(status == SIRIUS_SUCCESS);
    if (status != SIRIUS_SUCCESS) { continue; }
    REQUIRE(node != nullptr);
    std::fill(caller.begin(), caller.end(), '!');
    CHECK(sirius_plan_node_get_kind(out) == SIRIUS_NODE_PARQUET_SCAN);
    CHECK(sirius_plan_node_input(out) == nullptr);
    CHECK(sirius_plan_node_schema(out) == fields.get());
    check_s3_scan(out, location, bucket, key);
  }

  std::string caller = "s3://b/k?x";
  auto short_scan    = scan(fields.get(), {caller.data(), 8});
  refusal_message(fields.get(), caller.data(), 9);
  std::fill(caller.begin(), caller.end(), '!');
  check_s3_scan(short_scan.get(), "s3://b/k", "b", "k");
}

TEST_CASE("C Parquet scans reject malformed locations without echoing input", "[public_plan]")
{
  using namespace std::string_view_literals;
  auto fields      = schema();
  auto same_reason = [&](std::string_view control, std::initializer_list<std::string_view> inputs) {
    CAPTURE(control);
    auto reason = refusal_message(fields.get(), control.data(), control.size());
    for (auto input : inputs) {
      CAPTURE(input);
      auto observed = refusal_message(fields.get(), input.data(), input.size());
      CHECK(observed == reason);
    }
    return reason;
  };
  SECTION("null and empty ranges")
  {
    refusal_message(fields.get(), nullptr, 0);
    auto missing_a = refusal_message(fields.get(), nullptr, 1);
    auto missing_b = refusal_message(fields.get(), nullptr, 2);
    CHECK(missing_a == missing_b);
    refusal_message(fields.get(), "", 0);
  }
  SECTION("a delimiter is not a bucket charset error")
  {
    auto charset = same_reason("s3://BucketCanaryA b/k",
                               {"s3://BucketCanaryB c/j",
                                "s3://UserCanaryA@b/k",
                                "s3://UserCanaryB@c/j",
                                "s3://u:SECRET/with/slash@bucket/k",
                                "s3://u:UserCanary/a@other/j",
                                "s3://BucketCanaryA%40b/k",
                                "s3://BucketCanaryB%41c/j",
                                "s3://BucketCanaryA\xff/k",
                                "s3://BucketCanaryB\xfe/j"});
    auto query =
      same_reason("s3://b/k?QueryCanaryA",
                  {"s3://c/j?QueryCanaryB", "s3://b?QueryCanaryA/k", "s3://c?QueryCanaryB/j"});
    auto fragment = same_reason(
      "s3://b/k#FragmentCanaryA",
      {"s3://c/j#FragmentCanaryB", "s3://b#FragmentCanaryA/k", "s3://c#FragmentCanaryB/j"});
    CHECK(query != charset);
    CHECK(fragment != charset);
  }
  SECTION("bucket, key, scheme and counted bytes")
  {
    auto empty_bucket = same_reason("s3:///KeyCanaryA", {"s3:///KeyCanaryB", "s3://", "S3:///k"});
    auto no_key       = same_reason("s3://BucketCanaryA",
                                    {"s3://BucketCanaryB", "s3://BucketCanaryA/", "s3://BucketCanaryB/"});
    CHECK(empty_bucket != no_key);
    same_reason("s3://./KeyCanaryA", {"s3://./KeyCanaryB"});
    same_reason("s3://../KeyCanaryA", {"s3://../KeyCanaryB"});
    same_reason("https://BucketCanaryA/k", {"https://BucketCanaryB/j", "s3a://b/k"});
    same_reason("s3:BucketCanaryA/k", {"s3:BucketCanaryB/j", "s3:/b/k"});
    same_reason("s3://b/KeyCanaryA\0x"sv, {"s3://c/KeyCanaryB\0y"sv});
  }
}

TEST_CASE("C plan construction owns schemas and paths without opening sources", "[public_plan]")
{
  char name[] = "id";
  sirius_field field{name, 2, SIRIUS_TYPE_INT64, 1};
  sirius_schema* raw_schema = nullptr;
  REQUIRE(sirius_schema_create(&field, 1, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle owned_schema(raw_schema, sirius_schema_release);
  name[0]                    = 'x';
  const bool remote          = GENERATE(false, true);
  std::string path           = remote ? "s3://BucketCanary/KeyCanary" : "absent\xff.parquet";
  sirius_plan_node* raw_scan = nullptr;
  REQUIRE(sirius_plan_scan_parquet(
            path.data(), path.size(), owned_schema.get(), &raw_scan, nullptr) == SIRIUS_SUCCESS);
  node_handle owned_scan(raw_scan, sirius_plan_node_release);
  REQUIRE(owned_scan != nullptr);
  path[0] = 'x';
  owned_schema.reset();
  auto reference = column(owned_scan.get(), 0);
  auto ten       = literal(10);
  auto predicate = compare(reference.get(), ten.get());
  CHECK(sirius_expression_type(predicate.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(predicate.get()) == 1);
  auto filtered = filter(owned_scan.get(), predicate.get());
  auto result   = plan(filtered.get());
  owned_scan.reset();
  reference.reset();
  predicate.reset();
  ten.reset();
  filtered.reset();
  auto* root = sirius_plan_root(result.get());
  REQUIRE(root != nullptr);
  CHECK(sirius_plan_node_get_kind(root) == SIRIUS_NODE_FILTER);
  CHECK(sirius_plan_node_get_kind(sirius_plan_node_input(root)) == SIRIUS_NODE_PARQUET_SCAN);
  CHECK(sirius_plan_node_input(sirius_plan_node_input(root)) == nullptr);
  auto* output = sirius_plan_node_schema(root);
  CHECK(sirius_schema_field_count(output) == 1);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(output, 0, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "id");
  CHECK(observed.type == SIRIUS_TYPE_INT64);
  CHECK(observed.nullable == 1);
  auto description = std::string(sirius_plan_describe(result.get()));
  if (remote) {
    CHECK(description.find("ParquetScan(uri=\"s3://<redacted>\")\n") != std::string::npos);
    CHECK(description.find("BucketCanary") == std::string::npos);
    CHECK(description.find("KeyCanary") == std::string::npos);
  } else {
    CHECK(description.find("absent\\xff.parquet") != std::string::npos);
  }
  CHECK(description.find("Filter(") != std::string::npos);
  CHECK(description.find("Int64?") != std::string::npos);
  // Borrowed handles can become independent owning references.
  sirius_plan_node_retain(root);
  node_handle retained(root, sirius_plan_node_release);
  sirius_schema_retain(output);
  schema_handle retained_schema(output, sirius_schema_release);
  result.reset();
  retained.reset();
  REQUIRE(sirius_schema_field(retained_schema.get(), 0, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "id");
}

TEST_CASE("Plan descriptions escape literal path bytes", "[public_plan]")
{
  auto fields            = schema();
  const std::string path = "./quote\"\\line\n\t\xff";
  sirius_plan_node* raw  = nullptr;
  REQUIRE(sirius_plan_scan_parquet(path.data(), path.size(), fields.get(), &raw, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle source(raw, sirius_plan_node_release);
  auto result = plan(source.get());
  CHECK(std::string(sirius_plan_describe(result.get()))
          .find(R"(ParquetScan(path="./quote\"\\line\n\t\xff"))") != std::string::npos);
}

TEST_CASE("Plan descriptions escape UTF-8 names and adjacent hexadecimal digits", "[public_plan]")
{
  const sirius_field field{"\xc3\xa9", 2, SIRIUS_TYPE_INT64, 0};
  sirius_schema* raw_schema = nullptr;
  REQUIRE(sirius_schema_create(&field, 1, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle fields(raw_schema, sirius_schema_release);
  const std::string path =
    "./\xff"
    "a";
  sirius_plan_node* raw = nullptr;
  REQUIRE(sirius_plan_scan_parquet(path.data(), path.size(), fields.get(), &raw, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle source(raw, sirius_plan_node_release);
  auto result                   = plan(source.get());
  const std::string description = sirius_plan_describe(result.get());
  CHECK(description.find(R"(path="./\xff\x61")") != std::string::npos);
  CHECK(description.find(R"(Output: "\xc3\xa9": Int64)") != std::string::npos);
}

TEST_CASE("C expressions enforce types and exact input scopes", "[public_plan]")
{
  auto fields            = schema();
  auto first             = scan(fields.get());
  auto second            = scan(fields.get());
  auto id                = column(first.get(), 0);
  auto other_id          = column(second.get(), 0);
  auto active            = column(first.get(), 1);
  auto ten               = literal(10);
  sirius_expression* out = nullptr;
  CHECK(
    sirius_expression_compare(id.get(), SIRIUS_COMPARISON_EQUAL, other_id.get(), &out, nullptr) ==
    SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_compare(id.get(), SIRIUS_COMPARISON_EQUAL, active.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(
    sirius_expression_compare(active.get(), SIRIUS_COMPARISON_LESS, active.get(), &out, nullptr) ==
    SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_compare(id.get(), UINT32_MAX, ten.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  auto reverse = compare(ten.get(), id.get());
  CHECK(filter(first.get(), reverse.get()) != nullptr);
  REQUIRE(sirius_expression_compare(
            active.get(), SIRIUS_COMPARISON_NOT_EQUAL, active.get(), &out, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle unequal(out, sirius_expression_release);
  out = nullptr;
  CHECK(sirius_expression_type(unequal.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(unequal.get()) == 0);
  auto predicate            = compare(id.get(), ten.get());
  sirius_plan_node* invalid = nullptr;
  CHECK(sirius_plan_filter(second.get(), predicate.get(), &invalid, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_filter(first.get(), id.get(), &invalid, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(invalid == nullptr);
  auto filtered = filter(first.get(), predicate.get());
  CHECK(sirius_plan_filter(filtered.get(), predicate.get(), &invalid, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  auto next_id        = column(filtered.get(), 0);
  auto next_predicate = compare(next_id.get(), ten.get());
  auto another        = filter(filtered.get(), next_predicate.get());
  CHECK(sirius_plan_node_input(another.get()) == filtered.get());
  CHECK(sirius_plan_node_get_kind(first.get()) == SIRIUS_NODE_PARQUET_SCAN);
  auto constant = truth();
  auto unscoped = compare(constant.get(), constant.get());
  CHECK(sirius_expression_nullable(unscoped.get()) == 0);
  auto constant_plan = plan(filter(second.get(), unscoped.get()).get());
  CHECK(std::string(sirius_plan_describe(constant_plan.get())).find("true") != std::string::npos);
  out = nullptr;
  CHECK(sirius_expression_literal_boolean(2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_column(first.get(), 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C division, LIKE and IS NOT NULL state their types and refuse other operands",
          "[public_plan]")
{
  const sirius_field fields[] = {{"id", 2, SIRIUS_TYPE_INT64, 1},
                                 {"price", 5, SIRIUS_TYPE_FLOAT64, 1},
                                 {"type", 4, SIRIUS_TYPE_STRING, 1}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto id                = column(source.get(), 0);
  auto price             = column(source.get(), 1);
  auto type              = column(source.get(), 2);
  sirius_expression* out = nullptr;

  REQUIRE(sirius_expression_arithmetic(
            price.get(), SIRIUS_ARITHMETIC_DIVIDE, price.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle ratio(out, sirius_expression_release);
  CHECK(sirius_expression_type(ratio.get()) == SIRIUS_TYPE_FLOAT64);
  CHECK(sirius_expression_nullable(ratio.get()) == 1);
  sirius_error* error = nullptr;
  CHECK(sirius_expression_arithmetic(id.get(), SIRIUS_ARITHMETIC_DIVIDE, id.get(), &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  CHECK(std::string_view(sirius_error_message(error), sirius_error_message_size(error)) ==
        "Division operands are not Float64");
  sirius_error_destroy(error);
  CHECK(sirius_expression_arithmetic(
          price.get(), SIRIUS_ARITHMETIC_DIVIDE + 1, price.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  REQUIRE(sirius_expression_like(type.get(), "PROMO%", 6, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle promo(out, sirius_expression_release);
  CHECK(sirius_expression_type(promo.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(promo.get()) == 1);
  REQUIRE(sirius_expression_like(type.get(), nullptr, 0, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle empty(out, sirius_expression_release);
  CHECK(sirius_expression_like(id.get(), "1%", 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_like(nullptr, "a", 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_like(type.get(), nullptr, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_like(type.get(), "a\0b", 3, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_like(type.get(), "\xff", 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_like(type.get(), "a", 1, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);

  REQUIRE(sirius_expression_is_not_null(id.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle present(out, sirius_expression_release);
  CHECK(sirius_expression_type(present.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(present.get()) == 0);
  CHECK(sirius_expression_is_not_null(nullptr, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_is_not_null(id.get(), nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);

  REQUIRE(sirius_expression_logical(
            promo.get(), SIRIUS_LOGICAL_AND, present.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle both(out, sirius_expression_release);
  auto described = plan(filter(source.get(), both.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e2 = $2\n"
                       "e1 = e2 LIKE \"PROMO%\"\n"
                       "e4 = $0\n"
                       "e3 = e4 IS NOT NULL\n"
                       "e0 = e1 AND e3\n"
                       "Filter(e0)\n"));
}

TEST_CASE("C IS NULL and NOT state Booleans, and only a Boolean has an opposite", "[public_plan]")
{
  const sirius_field fields[] = {{"id", 2, SIRIUS_TYPE_INT64, 1},
                                 {"comment", 7, SIRIUS_TYPE_STRING, 1},
                                 {"open", 4, SIRIUS_TYPE_BOOLEAN, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto id                = column(source.get(), 0);
  auto comment           = column(source.get(), 1);
  auto open              = column(source.get(), 2);
  sirius_expression* out = nullptr;

  REQUIRE(sirius_expression_is_null(id.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle missing(out, sirius_expression_release);
  CHECK(sirius_expression_type(missing.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(missing.get()) == 0);
  CHECK(sirius_expression_is_null(nullptr, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_is_null(id.get(), nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);

  // A NOT LIKE is the opposite of a LIKE: NULL where the comment is.
  REQUIRE(sirius_expression_like(comment.get(), "%special%requests%", 18, &out, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle special(out, sirius_expression_release);
  REQUIRE(sirius_expression_not(special.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle plain(out, sirius_expression_release);
  CHECK(sirius_expression_type(plain.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(plain.get()) == 1);
  REQUIRE(sirius_expression_not(open.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle closed(out, sirius_expression_release);
  CHECK(sirius_expression_nullable(closed.get()) == 0);
  sirius_error* error = nullptr;
  CHECK(sirius_expression_not(id.get(), &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  CHECK(std::string_view(sirius_error_message(error), sirius_error_message_size(error)) ==
        "Not input is not Boolean");
  sirius_error_destroy(error);
  CHECK(sirius_expression_not(nullptr, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_not(special.get(), nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);

  REQUIRE(sirius_expression_logical(
            plain.get(), SIRIUS_LOGICAL_AND, missing.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle both(out, sirius_expression_release);
  auto described = plan(filter(source.get(), both.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e3 = $1\n"
                       "e2 = e3 LIKE \"%special%requests%\"\n"
                       "e1 = NOT e2\n"
                       "e5 = $0\n"
                       "e4 = e5 IS NULL\n"
                       "e0 = e1 AND e4\n"
                       "Filter(e0)\n"));
}

TEST_CASE("C year states an Int64 of a Date32 and refuses other inputs", "[public_plan]")
{
  const sirius_field fields[] = {{"id", 2, SIRIUS_TYPE_INT64, 1},
                                 {"ordered", 7, SIRIUS_TYPE_DATE32, 1},
                                 {"shipped", 7, SIRIUS_TYPE_DATE32, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto id                = column(source.get(), 0);
  auto ordered           = column(source.get(), 1);
  auto shipped           = column(source.get(), 2);
  sirius_expression* out = nullptr;

  REQUIRE(sirius_expression_year(ordered.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle order_year(out, sirius_expression_release);
  CHECK(sirius_expression_type(order_year.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(order_year.get()) == 1);
  REQUIRE(sirius_expression_year(shipped.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle ship_year(out, sirius_expression_release);
  CHECK(sirius_expression_nullable(ship_year.get()) == 0);

  sirius_error* error = nullptr;
  CHECK(sirius_expression_year(id.get(), &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  CHECK(std::string_view(sirius_error_message(error), sirius_error_message_size(error)) ==
        "Year input is not Date32");
  sirius_error_destroy(error);
  CHECK(sirius_expression_year(order_year.get(), &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_year(nullptr, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_year(ordered.get(), nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);

  // The year is an Int64 as any other: it compares with an Int64 literal.
  auto in_1995   = compare(order_year.get(), literal(1995).get());
  auto described = plan(filter(source.get(), in_1995.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e2 = $1\n"
                       "e1 = year(e2)\n"
                       "e3 = 1995\n"
                       "e0 = e1 = e3\n"
                       "Filter(e0)\n"));
}

TEST_CASE("C cast states a Float64 of an Int32 or an Int64 and refuses other types",
          "[public_plan]")
{
  const sirius_field fields[] = {{"availqty", 8, SIRIUS_TYPE_INT32, 1},
                                 {"id", 2, SIRIUS_TYPE_INT64, 0},
                                 {"total", 5, SIRIUS_TYPE_FLOAT64, 1}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto availqty          = column(source.get(), 0);
  auto id                = column(source.get(), 1);
  auto total             = column(source.get(), 2);
  sirius_expression* out = nullptr;

  REQUIRE(sirius_expression_cast(availqty.get(), SIRIUS_TYPE_FLOAT64, &out, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle available(out, sirius_expression_release);
  CHECK(sirius_expression_type(available.get()) == SIRIUS_TYPE_FLOAT64);
  CHECK(sirius_expression_nullable(available.get()) == 1);
  REQUIRE(sirius_expression_cast(id.get(), SIRIUS_TYPE_FLOAT64, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle real_id(out, sirius_expression_release);
  CHECK(sirius_expression_type(real_id.get()) == SIRIUS_TYPE_FLOAT64);
  CHECK(sirius_expression_nullable(real_id.get()) == 0);

  auto refused = [&](const sirius_expression* input, sirius_data_type type) {
    sirius_error* error = nullptr;
    CHECK(sirius_expression_cast(input, type, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string text(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return text;
  };
  CHECK(refused(total.get(), SIRIUS_TYPE_FLOAT64) == "Cast input is not Int32 or Int64");
  CHECK(refused(availqty.get(), SIRIUS_TYPE_INT64) == "Cast type is not Float64");
  CHECK(refused(id.get(), SIRIUS_TYPE_STRING) == "Cast type is not Float64");
  CHECK(sirius_expression_cast(nullptr, SIRIUS_TYPE_FLOAT64, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_cast(availqty.get(), SIRIUS_TYPE_FLOAT64, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // The cast is a Float64 as any other: it compares with a Float64 column.
  auto enough    = compare(available.get(), total.get());
  auto described = plan(filter(source.get(), enough.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e2 = $0\n"
                       "e1 = CAST(e2 AS Float64)\n"
                       "e3 = $2\n"
                       "e0 = e1 = e3\n"
                       "Filter(e0)\n"));
}

TEST_CASE("C substring states a String of a String and refuses other inputs and bounds",
          "[public_plan]")
{
  const sirius_field fields[] = {{"phone", 5, SIRIUS_TYPE_STRING, 1},
                                 {"name", 4, SIRIUS_TYPE_STRING, 0},
                                 {"id", 2, SIRIUS_TYPE_INT64, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto phone             = column(source.get(), 0);
  auto name              = column(source.get(), 1);
  auto id                = column(source.get(), 2);
  sirius_expression* out = nullptr;

  REQUIRE(sirius_expression_substring(phone.get(), 1, 2, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle country_code(out, sirius_expression_release);
  CHECK(sirius_expression_type(country_code.get()) == SIRIUS_TYPE_STRING);
  CHECK(sirius_expression_nullable(country_code.get()) == 1);
  // No character is a substring too.
  REQUIRE(sirius_expression_substring(name.get(), 3, 0, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle nothing(out, sirius_expression_release);
  CHECK(sirius_expression_type(nothing.get()) == SIRIUS_TYPE_STRING);
  CHECK(sirius_expression_nullable(nothing.get()) == 0);

  auto refused = [&](const sirius_expression* input, int32_t start, int32_t length) {
    sirius_error* error = nullptr;
    CHECK(sirius_expression_substring(input, start, length, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string text(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return text;
  };
  CHECK(refused(id.get(), 1, 2) == "Substring input is not String");
  CHECK(refused(phone.get(), 0, 2) == "Substring start is less than 1");
  CHECK(refused(phone.get(), -1, 2) == "Substring start is less than 1");
  CHECK(refused(phone.get(), 1, -1) == "Substring length is less than 0");
  CHECK(sirius_expression_substring(nullptr, 1, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_substring(phone.get(), 1, 2, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // The substring is a String as any other: it compares with a String literal.
  REQUIRE(sirius_expression_literal_string("13", 2, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle code(out, sirius_expression_release);
  auto in_country = compare(country_code.get(), code.get());
  auto described  = plan(filter(source.get(), in_country.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e2 = $0\n"
                       "e1 = substring(e2, 1, 2)\n"
                       "e3 = \"13\"\n"
                       "e0 = e1 = e3\n"
                       "Filter(e0)\n"));
}

TEST_CASE("C schemas reject malformed names and field descriptors", "[public_plan]")
{
  const std::array<std::string, 10> invalid_names{"",
                                                  std::string("a\0b", 3),
                                                  "\xff",
                                                  "\xc0\xaf",
                                                  "\xe0\x80\xaf",
                                                  "\xf0\x80\x80\xaf",
                                                  "\xed\xa0\x80",
                                                  "\xf4\x90\x80\x80",
                                                  "\xe2\x82",
                                                  "\x80"};
  for (const auto& name : invalid_names) {
    sirius_field field{name.data(), name.size(), SIRIUS_TYPE_INT64, 0};
    sirius_schema* out = nullptr;
    CHECK(sirius_schema_create(&field, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
  }
  for (const auto& name :
       {std::string("\xc3\xa9"), std::string("\xe2\x82\xac"), std::string("\xf0\x9f\x98\x80")}) {
    sirius_field field{name.data(), name.size(), SIRIUS_TYPE_BOOLEAN, 0};
    sirius_schema* out = nullptr;
    REQUIRE(sirius_schema_create(&field, 1, &out, nullptr) == SIRIUS_SUCCESS);
    sirius_schema_release(out);
  }
  const sirius_field case_distinct[] = {{"id", 2, SIRIUS_TYPE_INT64, 0},
                                        {"ID", 2, SIRIUS_TYPE_INT64, 0}};
  sirius_schema* case_schema         = nullptr;
  REQUIRE(sirius_schema_create(case_distinct, 2, &case_schema, nullptr) == SIRIUS_SUCCESS);
  sirius_schema_release(case_schema);
  sirius_field fields[] = {{"same", 4, SIRIUS_TYPE_INT64, 0}, {"same", 4, SIRIUS_TYPE_BOOLEAN, 1}};
  sirius_schema* out    = nullptr;
  CHECK(sirius_schema_create(fields, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  fields[0].type = UINT32_MAX;
  CHECK(sirius_schema_create(fields, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  fields[0].type     = SIRIUS_TYPE_INT64;
  fields[0].nullable = 2;
  CHECK(sirius_schema_create(fields, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_schema_create(nullptr, 0, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C plan failures clear outputs and provide optional diagnostics", "[public_plan]")
{
  auto fields         = schema();
  auto source         = scan(fields.get());
  auto ten            = literal(10);
  auto* invalid       = reinterpret_cast<sirius_plan_node*>(uintptr_t{1});
  sirius_error* error = nullptr;
  CHECK(sirius_plan_filter(source.get(), ten.get(), &invalid, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(invalid == nullptr);
  REQUIRE(error != nullptr);
  CHECK(sirius_error_message_size(error) != 0);
  sirius_error_destroy(error);
  for (const std::string path : {"",
                                 "file:/tmp/data.parquet",
                                 "file:data.parquet",
                                 "s3:bucket/file",
                                 "a+b.c-d:x",
                                 "data:1.parquet"}) {
    CHECK(sirius_plan_scan_parquet(path.data(), path.size(), fields.get(), &invalid, nullptr) ==
          SIRIUS_INVALID_ARGUMENT);
  }
  auto check_local = [&](std::string_view path, std::string_view expected_line) {
    CAPTURE(path);
    auto local         = scan(fields.get(), path);
    auto const* stored = std::get_if<parquet_scan>(&local->value);
    REQUIRE(stored != nullptr);
    auto const* file = std::get_if<local_file>(&stored->source());
    REQUIRE(file != nullptr);
    CHECK(file->path == path);
    auto literal_path                  = plan(local.get());
    const std::string_view description = sirius_plan_describe(literal_path.get());
    auto const end                     = description.find('\n');
    REQUIRE(end != std::string_view::npos);
    CHECK(description.substr(0, end) == expected_line);
  };
  for (const std::string path : {"./data:1.parquet",
                                 "./name:part",
                                 "1a:x.parquet",
                                 "*.parquet",
                                 "a?.parquet",
                                 "a[b].parquet",
                                 "a].parquet",
                                 "./s3://b/k",
                                 "//name/path"}) {
    check_local(path, "ParquetScan(path=\"" + path + "\")");
  }
  check_local(" s3://b/k", R"(ParquetScan(path=" s3://b/k"))");
  check_local("s3//b/k", R"(ParquetScan(path="s3//b/k"))");
  check_local(R"("s3://b/k")", R"(ParquetScan(path="\"s3://b/k\""))");
  CHECK(sirius_plan_scan_parquet("a\0b", 3, fields.get(), &invalid, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_scan_parquet(nullptr, 1, fields.get(), &invalid, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_scan_parquet("a", 1, nullptr, &invalid, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_scan_parquet("a", 1, fields.get(), nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  sirius_expression* expression = nullptr;
  CHECK(sirius_expression_column(nullptr, 0, &expression, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_literal_int64(1, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(
    sirius_expression_compare(ten.get(), SIRIUS_COMPARISON_EQUAL, nullptr, &expression, nullptr) ==
    SIRIUS_INVALID_ARGUMENT);
  sirius_plan* result = reinterpret_cast<sirius_plan*>(uintptr_t{1});
  CHECK(sirius_plan_from_root(nullptr, &result, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(result == nullptr);
  sirius_field field{"stale", 5, SIRIUS_TYPE_INT64, 1};
  CHECK(sirius_schema_field(fields.get(), 99, &field, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(field.name == nullptr);
  CHECK(field.name_size == 0);
  CHECK(sirius_schema_field(nullptr, 0, &field, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_schema_field(fields.get(), 0, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C plan null inspection and release are harmless", "[public_plan]")
{
  CHECK(sirius_schema_field_count(nullptr) == 0);
  CHECK(sirius_expression_type(nullptr) == 0);
  CHECK(sirius_expression_nullable(nullptr) == 0);
  CHECK(sirius_plan_node_get_kind(nullptr) == 0);
  CHECK(sirius_plan_node_input(nullptr) == nullptr);
  CHECK(sirius_plan_node_schema(nullptr) == nullptr);
  CHECK(sirius_plan_root(nullptr) == nullptr);
  CHECK(std::string(sirius_plan_describe(nullptr)).empty());
  sirius_schema_retain(nullptr);
  sirius_schema_release(nullptr);
  sirius_expression_retain(nullptr);
  sirius_expression_release(nullptr);
  sirius_plan_node_retain(nullptr);
  sirius_plan_node_release(nullptr);
  sirius_plan_retain(nullptr);
  sirius_plan_release(nullptr);
}

TEST_CASE("C construction bounds depth and describes shared expressions linearly", "[public_plan]")
{
  auto fields    = schema();
  auto source    = scan(fields.get(), GENERATE("missing.parquet", "s3://bucket/file"));
  auto predicate = truth();
  // A DAG with only 256 nodes but exponentially many paths if expanded as a tree.
  for (size_t i = 1; i < 256; ++i) {
    predicate = compare(predicate.get(), predicate.get());
  }
  auto result = plan(filter(source.get(), predicate.get()).get());
  CHECK(std::string(sirius_plan_describe(result.get())).size() < 20000);
  sirius_expression* overflow = nullptr;
  CHECK(sirius_expression_compare(
          predicate.get(), SIRIUS_COMPARISON_EQUAL, predicate.get(), &overflow, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(overflow == nullptr);
  auto yes = truth();
  for (size_t i = 1; i < 256; ++i) {
    source = filter(source.get(), yes.get());
  }
  sirius_plan_node* node = nullptr;
  CHECK(sirius_plan_filter(source.get(), yes.get(), &node, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(node == nullptr);
}

TEST_CASE("C immutable plans support concurrent ownership and construction", "[public_plan]")
{
  auto fields                   = schema();
  auto source                   = scan(fields.get());
  auto yes                      = truth();
  auto original                 = plan(source.get());
  const std::string description = sirius_plan_describe(original.get());
  std::atomic<unsigned> failures{0};
  std::latch start{1};
  auto worker = [&](std::string uri) {
    start.wait();
    for (int i = 0; i < 100; ++i) {
      sirius_schema_retain(fields.get());
      sirius_plan_node_retain(source.get());
      sirius_expression_retain(yes.get());
      sirius_plan_retain(original.get());
      sirius_plan_node* next = nullptr;
      if (sirius_plan_filter(source.get(), yes.get(), &next, nullptr) != SIRIUS_SUCCESS) ++failures;
      if (std::string_view(sirius_plan_describe(original.get())) != description) ++failures;
      if (!builds_redacted_scan(fields.get(), uri)) ++failures;
      sirius_plan_node_release(next);
      sirius_plan_release(original.get());
      sirius_expression_release(yes.get());
      sirius_plan_node_release(source.get());
      sirius_schema_release(fields.get());
    }
  };
  {
    std::vector<std::jthread> threads;
    try {
      for (int t = 0; t < 4; ++t) {
        auto id = std::to_string(t);
        threads.emplace_back(worker, "s3://BucketCanary" + id + "/KeyCanary" + id);
      }
    } catch (...) {
      start.count_down();
      throw;
    }
    start.count_down();
  }
  CHECK(failures == 0);
}

TEST_CASE("C final expression release tears down combined-depth ownership", "[public_plan]")
{
  auto fields = schema();
  auto source = scan(fields.get());
  for (size_t node_depth = 1; node_depth < 256; ++node_depth) {
    auto predicate = column(source.get(), 1);
    for (size_t expression_depth = 1; expression_depth < 256; ++expression_depth) {
      predicate = compare(predicate.get(), predicate.get());
    }
    source = filter(source.get(), predicate.get());
  }
  // An external expression becomes the sole owner of the entire input chain.
  auto external = column(source.get(), 1);
  for (size_t depth = 1; depth < 256; ++depth) {
    external = compare(external.get(), external.get());
  }
  const auto* borrowed_root = source.get();
  source.reset();
  fields.reset();
  size_t nodes = 0;
  for (auto* node = borrowed_root; node; node = sirius_plan_node_input(node)) {
    ++nodes;
  }
  CHECK(nodes == 256);
  CHECK(sirius_expression_type(external.get()) == SIRIUS_TYPE_BOOLEAN);
  // ASan/LSan check the nested teardown for invalid accesses and leaked references.
  external.reset();
}

TEST_CASE("C shared handles can lose their final references on worker threads", "[public_plan]")
{
  std::atomic<unsigned> failures{0};
  for (int iteration = 0; iteration < 32; ++iteration) {
    auto fields    = schema();
    auto source    = scan(fields.get());
    auto predicate = column(source.get(), 1);
    auto result    = plan(filter(source.get(), predicate.get()).get());
    std::latch start{1};
    std::vector<std::jthread> threads;
    try {
      for (int worker = 0; worker < 4; ++worker) {
        sirius_schema_retain(fields.get());
        schema_handle owned_fields(fields.get(), sirius_schema_release);
        sirius_plan_node_retain(source.get());
        node_handle owned_source(source.get(), sirius_plan_node_release);
        sirius_expression_retain(predicate.get());
        expression_handle owned_predicate(predicate.get(), sirius_expression_release);
        sirius_plan_retain(result.get());
        plan_handle owned_result(result.get(), sirius_plan_release);
        threads.emplace_back([&,
                              fields    = std::move(owned_fields),
                              source    = std::move(owned_source),
                              predicate = std::move(owned_predicate),
                              result    = std::move(owned_result)]() mutable {
          start.wait();
          if (sirius_schema_field_count(fields.get()) != 2 ||
              sirius_plan_node_get_kind(source.get()) != SIRIUS_NODE_PARQUET_SCAN ||
              sirius_expression_type(predicate.get()) != SIRIUS_TYPE_BOOLEAN ||
              sirius_plan_node_input(sirius_plan_root(result.get())) != source.get()) {
            ++failures;
          }
          result.reset();
          predicate.reset();
          source.reset();
          fields.reset();
        });
      }
    } catch (...) {
      // Release waiting workers before their jthread destructors join them.
      start.count_down();
      throw;
    }
    result.reset();
    predicate.reset();
    source.reset();
    fields.reset();
    start.count_down();
  }
  CHECK(failures == 0);
}

TEST_CASE("C project nodes over a file scan name their columns and keep to their input",
          "[public_plan][plan]")
{
  auto fields            = schema();
  auto leaf              = scan(fields.get());
  auto id                = column(leaf.get(), 0);
  auto active            = column(leaf.get(), 1);
  auto yes               = truth();
  sirius_expression* raw = nullptr;
  REQUIRE(sirius_expression_arithmetic(
            id.get(), SIRIUS_ARITHMETIC_ADD, literal(1).get(), &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle next(raw, sirius_expression_release);
  const sirius_named_expression columns[] = {
    {next.get(), "next", 4}, {active.get(), "active", 6}, {yes.get(), "yes", 3}};
  sirius_plan_node* out = nullptr;
  REQUIRE(sirius_plan_project(leaf.get(), columns, 3, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle projected(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(projected.get()) == SIRIUS_NODE_PROJECT);
  CHECK(sirius_plan_node_input(projected.get()) == leaf.get());
  // A column has its expression's type and nullability, and a literal belongs to any input.
  CHECK(columns_of(projected.get()) == "next Int64?, active Boolean, yes Boolean");
  CHECK(std::string(sirius_plan_describe(plan(projected.get()).get())) ==
        "e1 = $0\n"
        "e2 = 1\n"
        "e0 = e1 + e2\n"
        "e3 = $1\n"
        "e4 = true\n"
        "Project [next := e0, active := e3, yes := e4]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n");
  // What is above the project reads the project's columns.
  auto renamed                          = column(projected.get(), 0);
  const sirius_named_expression again[] = {{renamed.get(), "id", 2}};
  REQUIRE(sirius_plan_project(projected.get(), again, 1, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle outer(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_input(outer.get()) == projected.get());
  CHECK(columns_of(outer.get()) == "id Int64?");

  auto refusal =
    [&](const sirius_plan_node* input, const sirius_named_expression* items, size_t count) {
      sirius_error* error = nullptr;
      CHECK(sirius_plan_project(input, items, count, &out, &error) == SIRIUS_INVALID_ARGUMENT);
      CHECK(out == nullptr);
      REQUIRE(error != nullptr);
      std::string message(sirius_error_message(error), sirius_error_message_size(error));
      sirius_error_destroy(error);
      return message;
    };
  const sirius_named_expression of_input[] = {{id.get(), "id", 2}};
  const sirius_named_expression twice[]    = {{id.get(), "a", 1}, {active.get(), "a", 1}};
  const sirius_named_expression unnamed[]  = {{id.get(), "", 0}};
  const sirius_named_expression missing[]  = {{nullptr, "a", 1}};
  const sirius_named_expression not_utf8[] = {{id.get(), "\xff", 1}};
  CHECK(refusal(projected.get(), of_input, 1) ==
        "Output expression belongs to another input scope");
  CHECK(refusal(leaf.get(), twice, 2) == "Duplicate output column name");
  CHECK(refusal(leaf.get(), unnamed, 1) == "Expected nonempty bytes");
  CHECK(refusal(leaf.get(), missing, 1) == "Output expression is NULL");
  CHECK(refusal(leaf.get(), not_utf8, 1) == "Output column name is not UTF-8");
  CHECK(refusal(leaf.get(), columns, 0) == "Expected at least one output column");
  CHECK(refusal(leaf.get(), nullptr, 1) == "Expected at least one output column");
  CHECK(refusal(nullptr, columns, 3) == "Project input is NULL");
  CHECK(sirius_plan_project(leaf.get(), columns, 3, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C aggregates over a file scan give each phase its output columns", "[public_plan][plan]")
{
  const sirius_field fields[] = {{"flag", 4, SIRIUS_TYPE_STRING, 1},
                                 {"price", 5, SIRIUS_TYPE_FLOAT64, 0},
                                 {"units", 5, SIRIUS_TYPE_INT64, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw_schema, sirius_schema_release);
  auto leaf             = scan(columns.get());
  sirius_plan_node* out = nullptr;
  auto aggregate        = [&](const sirius_plan_node* input,
                       sirius_aggregate_phase phase,
                       std::vector<size_t> keys,
                       std::vector<sirius_measure> measures) {
    REQUIRE(
      sirius_plan_aggregate(
        input, phase, keys.data(), keys.size(), measures.data(), measures.size(), &out, nullptr) ==
      SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  const sirius_measure average = {SIRIUS_AGGREGATE_AVG, 1, "avg", 3};
  const sirius_measure rows    = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "rows", 4};
  const sirius_measure sold    = {SIRIUS_AGGREGATE_COUNT, 2, "sold", 4};
  const sirius_measure most    = {SIRIUS_AGGREGATE_MAX, 2, "most", 4};

  // A partial average is its sum and its count. A count is never NULL; an average and a
  // maximum of no value are, whatever their column declares.
  auto partial = aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0}, {average, rows, sold, most});
  CHECK(sirius_plan_node_get_kind(partial.get()) == SIRIUS_NODE_AGGREGATE);
  CHECK(sirius_plan_node_input(partial.get()) == leaf.get());
  CHECK(columns_of(partial.get()) ==
        "flag String?, avg Float64?, avg.count Int64, rows Int64, sold Int64, most Int64?");
  // The final phase reads each state at its column, an average's count after its sum.
  auto final = aggregate(partial.get(),
                         SIRIUS_AGGREGATE_FINAL,
                         {0},
                         {{SIRIUS_AGGREGATE_AVG, 1, "avg", 3},
                          {SIRIUS_AGGREGATE_COUNT_STAR, 3, "rows", 4},
                          {SIRIUS_AGGREGATE_COUNT, 4, "sold", 4},
                          {SIRIUS_AGGREGATE_MAX, 5, "most", 4}});
  CHECK(columns_of(final.get()) ==
        "flag String?, avg Float64?, rows Int64, sold Int64, most Int64?");
  CHECK(std::string(sirius_plan_describe(plan(final.get()).get())) ==
        "Aggregate final keys=[flag] measures=[avg(avg), count(*), count(sold), max(most)]\n"
        "└─ Aggregate partial keys=[flag] measures=[avg(price), count(*), count(units), "
        "max(units)]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n");
  // One phase gives the final columns from the raw rows.
  auto single = aggregate(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {0}, {average, rows, sold, most});
  CHECK(columns_of(single.get()) == columns_of(final.get()));
  // Measures without a key are one row, and keys without a measure are the distinct keys.
  CHECK(columns_of(aggregate(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {rows}).get()) ==
        "rows Int64");
  CHECK(columns_of(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {2, 0}, {}).get()) ==
        "units Int64?, flag String?");

  auto refusal = [&](const sirius_plan_node* input,
                     sirius_aggregate_phase phase,
                     std::vector<size_t> keys,
                     std::vector<sirius_measure> measures) {
    sirius_error* error = nullptr;
    CHECK(
      sirius_plan_aggregate(
        input, phase, keys.data(), keys.size(), measures.data(), measures.size(), &out, &error) ==
      SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  CHECK(refusal(leaf.get(), 0, {0}, {rows}) == "Unknown aggregate phase");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {}) ==
        "Expected at least one key or measure");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {3}, {rows}) == "Key column is out of range");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {0, 0}, {rows}) == "Duplicate key column");
  // A sum reads a number, an average a Float64, and the state of a count is an Int64.
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {{SIRIUS_AGGREGATE_SUM, 0, "s", 1}}) ==
        "Measure column is not Int64 or Float64");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {{SIRIUS_AGGREGATE_AVG, 2, "a", 1}}) ==
        "Average column is not Float64");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_FINAL, {}, {{SIRIUS_AGGREGATE_COUNT, 1, "c", 1}}) ==
        "Measure column is not Int64");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {{SIRIUS_AGGREGATE_MAX, 3, "m", 1}}) ==
        "Measure column is out of range");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {{7, 1, "m", 1}}) ==
        "Unknown aggregate function");
  // A measure is not named like a key or like another measure.
  CHECK(refusal(leaf.get(),
                SIRIUS_AGGREGATE_SINGLE,
                {0},
                {{SIRIUS_AGGREGATE_COUNT_STAR, 0, "flag", 4}}) == "Duplicate output column name");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {0}, {rows, rows}) ==
        "Duplicate output column name");
  CHECK(refusal(nullptr, SIRIUS_AGGREGATE_SINGLE, {0}, {rows}) == "Aggregate input is NULL");
}

TEST_CASE("C sort nodes over a file scan keep the schema and print their keys",
          "[public_plan][plan]")
{
  auto fields                  = schema();
  auto leaf                    = scan(fields.get());
  const sirius_sort_key keys[] = {{1, 1, 1}, {0, 0, 0}};
  sirius_plan_node* out        = nullptr;
  REQUIRE(sirius_plan_sort(leaf.get(), keys, 2, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle sorted(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(sorted.get()) == SIRIUS_NODE_SORT);
  CHECK(sirius_plan_node_input(sorted.get()) == leaf.get());
  CHECK(sirius_plan_node_schema(sorted.get()) == fields.get());
  CHECK(std::string(sirius_plan_describe(plan(sorted.get()).get())) ==
        "Sort [active desc nulls first, id asc]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n");
  // A sort is an input as any other: a filter over it reads its columns.
  auto kept = filter(sorted.get(), compare(column(sorted.get(), 0).get(), literal(10).get()).get());
  CHECK(std::string(sirius_plan_describe(plan(kept.get()).get())) ==
        "e1 = $0\n"
        "e2 = 10\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ Sort [active desc nulls first, id asc]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n");

  auto refusal = [&](const sirius_plan_node* input, const sirius_sort_key* items, size_t count) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_sort(input, items, count, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  const sirius_sort_key twice[]     = {{0, 0, 0}, {0, 1, 0}};
  const sirius_sort_key outside[]   = {{2, 0, 0}};
  const sirius_sort_key direction[] = {{0, 2, 0}};
  const sirius_sort_key placement[] = {{0, 0, 2}};
  CHECK(refusal(leaf.get(), keys, 0) == "Expected at least one sort key");
  CHECK(refusal(leaf.get(), nullptr, 2) == "Expected at least one sort key");
  CHECK(refusal(leaf.get(), twice, 2) == "Duplicate sort key column");
  CHECK(refusal(leaf.get(), outside, 1) == "Sort key column is out of range");
  CHECK(refusal(leaf.get(), direction, 1) ==
        "Sort key direction and NULL placement must be 0 or 1");
  CHECK(refusal(leaf.get(), placement, 1) ==
        "Sort key direction and NULL placement must be 0 or 1");
  CHECK(refusal(nullptr, keys, 2) == "Sort input is NULL");
  CHECK(sirius_plan_sort(leaf.get(), keys, 2, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C hash joins over file scans state the columns of each join type", "[public_plan][plan]")
{
  const sirius_field order_fields[] = {{"o_key", 5, SIRIUS_TYPE_INT64, 0},
                                       {"o_status", 8, SIRIUS_TYPE_STRING, 0}};
  const sirius_field line_fields[]  = {{"l_key", 5, SIRIUS_TYPE_INT64, 1},
                                       {"l_price", 7, SIRIUS_TYPE_FLOAT64, 0}};
  auto table                        = [](const sirius_field* fields, std::string_view path) {
    sirius_schema* raw_schema = nullptr;
    REQUIRE(sirius_schema_create(fields, 2, &raw_schema, nullptr) == SIRIUS_SUCCESS);
    schema_handle columns(raw_schema, sirius_schema_release);
    return scan(columns.get(), path);
  };
  auto orders      = table(order_fields, "orders.parquet");
  auto lines       = table(line_fields, "lineitem.parquet");
  const size_t key = 0;
  auto join        = [&](const sirius_plan_node* build,
                  sirius_join_type type,
                  const sirius_join_options* options,
                  sirius_error** error = nullptr) {
    sirius_plan_node* out = nullptr;
    auto status =
      sirius_plan_hash_join(orders.get(), build, type, &key, &key, 1, options, &out, error);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  auto message = [](sirius_error* error) {
    REQUIRE(error != nullptr);
    std::string text(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return text;
  };

  // The probe's columns, then the build's: a semi or an anti join keeps one side, and an outer
  // join makes the other side nullable.
  const std::pair<sirius_join_type, const char*> expected[] = {
    {SIRIUS_JOIN_INNER, "o_key Int64, o_status String, l_key Int64?, l_price Float64"},
    {SIRIUS_JOIN_LEFT_SEMI, "o_key Int64, o_status String"},
    {SIRIUS_JOIN_LEFT, "o_key Int64, o_status String, l_key Int64?, l_price Float64?"},
    {SIRIUS_JOIN_RIGHT_SEMI, "l_key Int64?, l_price Float64"},
    {SIRIUS_JOIN_RIGHT_ANTI, "l_key Int64?, l_price Float64"},
    {SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI, "o_key Int64, o_status String"},
    {SIRIUS_JOIN_RIGHT, "o_key Int64?, o_status String?, l_key Int64?, l_price Float64"}};
  for (const auto& [type, columns] : expected) {
    CAPTURE(type);
    auto [status, joined] = join(lines.get(), type, nullptr);
    REQUIRE(status == SIRIUS_SUCCESS);
    CHECK(sirius_plan_node_get_kind(joined.get()) == SIRIUS_NODE_HASH_JOIN);
    CHECK(sirius_plan_node_input(joined.get()) == orders.get());
    CHECK(sirius_plan_node_build_input(joined.get()) == lines.get());
    CHECK(columns_of(joined.get()) == columns);
  }

  // Keys pair up by position and type, and a name is in the output one time.
  sirius_error* error   = nullptr;
  sirius_plan_node* out = nullptr;
  const size_t beyond = 2, text_key = 1;
  CHECK(sirius_plan_hash_join(
          orders.get(), lines.get(), SIRIUS_JOIN_INNER, &key, &key, 0, nullptr, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Expected at least one pair of join keys");
  CHECK(sirius_plan_hash_join(
          orders.get(), lines.get(), SIRIUS_JOIN_INNER, &key, &beyond, 1, nullptr, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Join key column is out of range");
  CHECK(sirius_plan_hash_join(orders.get(),
                              lines.get(),
                              SIRIUS_JOIN_INNER,
                              &text_key,
                              &text_key,
                              1,
                              nullptr,
                              &out,
                              &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Join key types differ");
  CHECK(join(orders.get(), SIRIUS_JOIN_INNER, nullptr, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Duplicate output column name");
  CHECK(join(orders.get(), SIRIUS_JOIN_LEFT_SEMI, nullptr).first == SIRIUS_SUCCESS);
  CHECK(join(nullptr, SIRIUS_JOIN_INNER, nullptr, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Join input is NULL");
  CHECK(out == nullptr);

  // Without options, or with options that state no filter, the join builds none.
  const sirius_join_options none = {nullptr, 0};
  auto plain                     = join(lines.get(), SIRIUS_JOIN_INNER, nullptr).second;
  CHECK(std::string(sirius_plan_describe(plan(plain.get()).get())) ==
        "HashJoin inner [o_key] = build [l_key]\n"
        "├─ ParquetScan(path=\"orders.parquet\")\n"
        "└─ ParquetScan(path=\"lineitem.parquet\")\n");
  CHECK(std::string(sirius_plan_describe(
          plan(join(lines.get(), SIRIUS_JOIN_INNER, &none).second.get()).get())) ==
        std::string(sirius_plan_describe(plan(plain.get()).get())));
  // A filter names a position in the key lists and holds the build input's values of that key.
  const sirius_runtime_filter built = {7, 0, SIRIUS_FILTER_WAIT_NEVER};
  const sirius_join_options builds  = {&built, 1};
  auto [built_status, filtering]    = join(lines.get(), SIRIUS_JOIN_LEFT_SEMI, &builds);
  REQUIRE(built_status == SIRIUS_SUCCESS);
  CHECK(std::string(sirius_plan_describe(plan(filtering.get()).get()))
          .starts_with("HashJoin left_semi [o_key] = build [l_key] builds=[rf7:l_key]\n"));
  // The wait is the scan's to state, a filter names a key, and an outer join builds none.
  const sirius_runtime_filter waiting   = {7, 0, SIRIUS_FILTER_WAIT_BUILD};
  const sirius_join_options waits       = {&waiting, 1};
  const sirius_runtime_filter not_a_key = {7, 1, SIRIUS_FILTER_WAIT_NEVER};
  const sirius_join_options misses      = {&not_a_key, 1};
  CHECK(join(lines.get(), SIRIUS_JOIN_INNER, &waits, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A runtime filter states its wait on the scan that applies it");
  CHECK(join(lines.get(), SIRIUS_JOIN_INNER, &misses, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Runtime filter column is out of range");
  CHECK(join(lines.get(), SIRIUS_JOIN_LEFT, &builds, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A left join builds no runtime filter");
}

TEST_CASE("C nested-loop joins over file scans pair their inputs", "[public_plan][plan]")
{
  const sirius_field order_fields[] = {{"o_key", 5, SIRIUS_TYPE_INT64, 0},
                                       {"o_status", 8, SIRIUS_TYPE_STRING, 0}};
  const sirius_field line_fields[]  = {{"l_key", 5, SIRIUS_TYPE_INT64, 1},
                                       {"l_price", 7, SIRIUS_TYPE_FLOAT64, 0}};
  auto table                        = [](const sirius_field* fields, std::string_view path) {
    sirius_schema* raw_schema = nullptr;
    REQUIRE(sirius_schema_create(fields, 2, &raw_schema, nullptr) == SIRIUS_SUCCESS);
    schema_handle columns(raw_schema, sirius_schema_release);
    return scan(columns.get(), path);
  };
  auto orders           = table(order_fields, "orders.parquet");
  auto lines            = table(line_fields, "lineitem.parquet");
  sirius_plan_node* out = nullptr;
  REQUIRE(sirius_plan_nested_loop_join(orders.get(), lines.get(), &out, nullptr) == SIRIUS_SUCCESS);
  node_handle pairs(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(pairs.get()) == SIRIUS_NODE_NESTED_LOOP_JOIN);
  CHECK(sirius_plan_node_input(pairs.get()) == orders.get());
  CHECK(sirius_plan_node_build_input(pairs.get()) == lines.get());
  // Each side's columns as that side declares them.
  CHECK(columns_of(pairs.get()) == "o_key Int64, o_status String, l_key Int64?, l_price Float64");

  // The condition is a filter over the pairs. A filter has an input and no build input, and a
  // scan has neither.
  auto matched =
    filter(pairs.get(), compare(column(pairs.get(), 0).get(), column(pairs.get(), 2).get()).get());
  CHECK(sirius_plan_node_input(matched.get()) == pairs.get());
  CHECK(sirius_plan_node_build_input(matched.get()) == nullptr);
  CHECK(sirius_plan_node_input(orders.get()) == nullptr);
  CHECK(sirius_plan_node_build_input(orders.get()) == nullptr);
  CHECK(sirius_plan_node_build_input(nullptr) == nullptr);
  CHECK(std::string(sirius_plan_describe(plan(matched.get()).get())) ==
        "e1 = $0\n"
        "e2 = $2\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ NestedLoopJoin inner\n"
        "   ├─ ParquetScan(path=\"orders.parquet\")\n"
        "   └─ ParquetScan(path=\"lineitem.parquet\")\n");

  // A column name on both sides, and no input.
  sirius_error* error = nullptr;
  CHECK(sirius_plan_nested_loop_join(orders.get(), orders.get(), &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
        "Duplicate output column name");
  sirius_error_destroy(error);
  CHECK(sirius_plan_nested_loop_join(nullptr, lines.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_nested_loop_join(orders.get(), nullptr, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_nested_loop_join(orders.get(), lines.get(), nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C split scans check their splits and print the scan line", "[public_plan][plan]")
{
  const sirius_field fields[] = {{"RainToday", 9, SIRIUS_TYPE_STRING, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 1, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle strings(raw_schema, sirius_schema_release);
  char first[]               = "part-0.parquet";
  sirius_scan_split splits[] = {{first, sizeof(first) - 1, 0, 100},
                                {first, sizeof(first) - 1, 100, 50},
                                {"part-1.parquet", 14, 4096, 1}};
  auto split_scan            = [&](const sirius_scan_split* items, size_t count) {
    sirius_plan_node* out = nullptr;
    auto status           = sirius_plan_scan_parquet_splits(
      "FILES", 5, items, count, strings.get(), nullptr, 0, &out, nullptr);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  auto [status, node] = split_scan(splits, 3);
  REQUIRE(status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_get_kind(node.get()) == SIRIUS_NODE_PARQUET_SPLIT_SCAN);
  CHECK(sirius_plan_node_input(node.get()) == nullptr);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(sirius_plan_node_schema(node.get()), 0, &observed, nullptr) ==
          SIRIUS_SUCCESS);
  CHECK(observed.type == SIRIUS_TYPE_STRING);
  CHECK(std::string(sirius_plan_describe(plan(node.get()).get())) ==
        "Scan FILES [RainToday]  shards=explicit_splits\n");

  // Strings compare with each other, and with nothing else.
  auto reference         = column(node.get(), 0);
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_string("Yes", 3, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle yes{out, sirius_expression_release};
  out = nullptr;
  REQUIRE(sirius_expression_compare(
            reference.get(), SIRIUS_COMPARISON_EQUAL, yes.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle equal{out, sirius_expression_release};
  CHECK(sirius_expression_type(equal.get()) == SIRIUS_TYPE_BOOLEAN);
  out = nullptr;
  CHECK(sirius_expression_compare(
          reference.get(), SIRIUS_COMPARISON_EQUAL, literal(1).get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);

  CHECK(split_scan(splits, 0).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(split_scan(nullptr, 1).first == SIRIUS_INVALID_ARGUMENT);
  sirius_scan_split empty[]       = {{"a.parquet", 9, 0, 0}};
  sirius_scan_split overflowing[] = {{"a.parquet", 9, UINT64_MAX, 1}};
  sirius_scan_split overlapping[] = {{"a.parquet", 9, 0, 10}, {"a.parquet", 9, 9, 10}};
  sirius_scan_split remote[]      = {{"s3://bucket/a.parquet", 21, 0, 10}};
  CHECK(split_scan(empty, 1).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(split_scan(overflowing, 1).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(split_scan(overlapping, 2).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(split_scan(remote, 1).first == SIRIUS_INVALID_ARGUMENT);
  sirius_plan_node* unnamed = nullptr;
  CHECK(sirius_plan_scan_parquet_splits(
          "", 0, splits, 3, strings.get(), nullptr, 0, &unnamed, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C aggregates print their phase, keys and measures", "[public_plan][plan]")
{
  const sirius_field fields[] = {{"RainToday", 9, SIRIUS_TYPE_STRING, 1},
                                 {"MinTemp", 7, SIRIUS_TYPE_INT64, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 2, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle weather(raw_schema, sirius_schema_release);
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  sirius_plan_node* raw_scan    = nullptr;
  REQUIRE(sirius_plan_scan_parquet_splits(
            "FILES", 5, &split, 1, weather.get(), nullptr, 0, &raw_scan, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle leaf(raw_scan, sirius_plan_node_release);
  auto aggregate = [](const sirius_plan_node* input,
                      sirius_aggregate_phase phase,
                      std::vector<size_t> keys,
                      std::vector<sirius_measure> measures) {
    sirius_plan_node* out = nullptr;
    auto status           = sirius_plan_aggregate(
      input, phase, keys.data(), keys.size(), measures.data(), measures.size(), &out, nullptr);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  const sirius_measure count = {SIRIUS_AGGREGATE_COUNT_STAR, 99, "cnt", 3};
  const sirius_measure total = {SIRIUS_AGGREGATE_SUM, 1, "total", 5};

  auto [status, partial] = aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0}, {count, total});
  REQUIRE(status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_get_kind(partial.get()) == SIRIUS_NODE_AGGREGATE);
  CHECK(sirius_plan_node_input(partial.get()) == leaf.get());
  // The state a final aggregate reads: the key as declared, then one Int64 per measure.
  auto* state = sirius_plan_node_schema(partial.get());
  REQUIRE(sirius_schema_field_count(state) == 3);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(state, 0, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "RainToday");
  CHECK(observed.type == SIRIUS_TYPE_STRING);
  CHECK(observed.nullable == 1);
  REQUIRE(sirius_schema_field(state, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "cnt");
  CHECK(observed.type == SIRIUS_TYPE_INT64);
  CHECK(observed.nullable == 0);
  REQUIRE(sirius_schema_field(state, 2, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(observed.nullable == 1);

  const sirius_measure merged_count = {SIRIUS_AGGREGATE_COUNT_STAR, 1, "cnt", 3};
  const sirius_measure merged_total = {SIRIUS_AGGREGATE_SUM, 2, "total", 5};
  auto [final_status, final] =
    aggregate(partial.get(), SIRIUS_AGGREGATE_FINAL, {0}, {merged_count, merged_total});
  REQUIRE(final_status == SIRIUS_SUCCESS);
  CHECK(std::string(sirius_plan_describe(plan(final.get()).get())) ==
        "Aggregate final keys=[RainToday] measures=[count(*), sum(total)]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[count(*), sum(MinTemp)]\n"
        "   └─ Scan FILES [RainToday, MinTemp]  shards=explicit_splits\n");

  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {count}).first == SIRIUS_SUCCESS);
  // Keys and no measure: the distinct keys, in every phase. The keys are the state.
  auto [keys_status, distinct] = aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {1, 0}, {});
  REQUIRE(keys_status == SIRIUS_SUCCESS);
  auto* distinct_keys = sirius_plan_node_schema(distinct.get());
  REQUIRE(sirius_schema_field_count(distinct_keys) == 2);
  REQUIRE(sirius_schema_field(distinct_keys, 0, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "MinTemp");
  CHECK(observed.type == SIRIUS_TYPE_INT64);
  auto [merged_status, merged_keys] = aggregate(distinct.get(), SIRIUS_AGGREGATE_FINAL, {0, 1}, {});
  REQUIRE(merged_status == SIRIUS_SUCCESS);
  CHECK(sirius_schema_field_count(sirius_plan_node_schema(merged_keys.get())) == 2);
  CHECK(std::string(sirius_plan_describe(plan(merged_keys.get()).get())) ==
        "Aggregate final keys=[MinTemp, RainToday] measures=[]\n"
        "└─ Aggregate partial keys=[MinTemp, RainToday] measures=[]\n"
        "   └─ Scan FILES [RainToday, MinTemp]  shards=explicit_splits\n");
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {0}, {}).first == SIRIUS_SUCCESS);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {}).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(nullptr, SIRIUS_AGGREGATE_PARTIAL, {0}, {count}).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), 0, {0}, {count}).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_SINGLE + 1, {0}, {count}).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {}).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {2}, {count}).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0, 0}, {count}).first ==
        SIRIUS_INVALID_ARGUMENT);
  // A sum over the string column, a final count without an Int64 state, a repeated name, and
  // a measure named like a key.
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {{SIRIUS_AGGREGATE_SUM, 0, "s", 1}})
          .first == SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(partial.get(), SIRIUS_AGGREGATE_FINAL, {0}, {count}).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0}, {count, count}).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(
    aggregate(
      leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0}, {{SIRIUS_AGGREGATE_COUNT_STAR, 0, "RainToday", 9}})
      .first == SIRIUS_INVALID_ARGUMENT);
  CHECK(aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0}, {{7, 0, "x", 1}}).first ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C min and max measures have their column's type, and their state is one column",
          "[public_plan][plan]")
{
  const sirius_field fields[] = {{"part", 4, SIRIUS_TYPE_INT64, 1},
                                 {"cost", 4, SIRIUS_TYPE_FLOAT64, 0},
                                 {"size", 4, SIRIUS_TYPE_INT32, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw_schema, sirius_schema_release);
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  sirius_plan_node* out         = nullptr;
  REQUIRE(sirius_plan_scan_parquet_splits(
            "partsupp", 8, &split, 1, columns.get(), nullptr, 0, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle leaf(out, sirius_plan_node_release);

  const size_t key                = 0;
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_MIN, 1, "least", 5},
                                     {SIRIUS_AGGREGATE_MAX, 0, "last", 4}};
  REQUIRE(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_PARTIAL, &key, 1, measures, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle partial(out, sirius_plan_node_release);
  // A group without a value has none, whatever its column declares.
  auto* state = sirius_plan_node_schema(partial.get());
  REQUIRE(sirius_schema_field_count(state) == 3);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(state, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "least");
  CHECK(observed.type == SIRIUS_TYPE_FLOAT64);
  CHECK(observed.nullable == 1);
  REQUIRE(sirius_schema_field(state, 2, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "last");
  CHECK(observed.type == SIRIUS_TYPE_INT64);

  // The final phase takes the least of the least values and the greatest of the greatest.
  const sirius_measure merged[] = {{SIRIUS_AGGREGATE_MIN, 1, "least", 5},
                                   {SIRIUS_AGGREGATE_MAX, 2, "last", 4}};
  REQUIRE(sirius_plan_aggregate(
            partial.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, merged, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle final(out, sirius_plan_node_release);
  CHECK(sirius_schema_field_count(sirius_plan_node_schema(final.get())) == 3);
  CHECK(std::string(sirius_plan_describe(plan(final.get()).get())) ==
        "Aggregate final keys=[part] measures=[min(least), max(last)]\n"
        "└─ Aggregate partial keys=[part] measures=[min(cost), max(part)]\n"
        "   └─ Scan partsupp [part, cost, size]  shards=explicit_splits\n");

  // No min or max of an Int32, and no seventh function.
  for (sirius_aggregate_function function : {SIRIUS_AGGREGATE_MIN, SIRIUS_AGGREGATE_MAX}) {
    const sirius_measure of_int32 = {function, 2, "m", 1};
    sirius_error* error           = nullptr;
    CHECK(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_SINGLE, nullptr, 0, &of_int32, 1, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    REQUIRE(error != nullptr);
    CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
          "Measure column is not Int64 or Float64");
    sirius_error_destroy(error);
  }
  const sirius_measure unknown = {SIRIUS_AGGREGATE_COUNT + 1, 1, "m", 1};
  CHECK(sirius_plan_aggregate(
          leaf.get(), SIRIUS_AGGREGATE_SINGLE, nullptr, 0, &unknown, 1, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
}

TEST_CASE("C count measures count the values of a column, and a NULL literal states its type",
          "[public_plan][plan]")
{
  const sirius_field fields[] = {{"order", 5, SIRIUS_TYPE_INT64, 1},
                                 {"supplier", 8, SIRIUS_TYPE_INT64, 0},
                                 {"price", 5, SIRIUS_TYPE_FLOAT64, 1},
                                 {"late", 4, SIRIUS_TYPE_BOOLEAN, 0},
                                 {"name", 4, SIRIUS_TYPE_STRING, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 5, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw_schema, sirius_schema_release);
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  sirius_plan_node* out         = nullptr;
  REQUIRE(sirius_plan_scan_parquet_splits(
            "lines", 5, &split, 1, columns.get(), nullptr, 0, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle leaf(out, sirius_plan_node_release);

  // A NULL has no scope and is nullable, and so is the CASE that chooses it.
  sirius_expression* raw = nullptr;
  REQUIRE(sirius_expression_literal_null(SIRIUS_TYPE_INT64, &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle none(raw, sirius_expression_release);
  CHECK(sirius_expression_type(none.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(none.get()) == 1);
  auto supplier = column(leaf.get(), 1);
  REQUIRE(sirius_expression_case(
            column(leaf.get(), 3).get(), supplier.get(), none.get(), &raw, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle late_supplier(raw, sirius_expression_release);
  CHECK(sirius_expression_type(late_supplier.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(supplier.get()) == 0);
  CHECK(sirius_expression_nullable(late_supplier.get()) == 1);
  auto order                              = column(leaf.get(), 0);
  auto price                              = column(leaf.get(), 2);
  const sirius_named_expression outputs[] = {{order.get(), "order", 5},
                                             {late_supplier.get(), "late_supplier", 13},
                                             {price.get(), "price", 5}};
  REQUIRE(sirius_plan_project(leaf.get(), outputs, 3, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle projected(out, sirius_plan_node_release);

  const size_t key                = 0;
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_COUNT, 1, "late_lines", 10},
                                     {SIRIUS_AGGREGATE_COUNT, 2, "prices", 6}};
  REQUIRE(sirius_plan_aggregate(
            projected.get(), SIRIUS_AGGREGATE_PARTIAL, &key, 1, measures, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle partial(out, sirius_plan_node_release);
  // A count is an Int64 that is never NULL, whatever it counts, and so is its state.
  auto* state = sirius_plan_node_schema(partial.get());
  REQUIRE(sirius_schema_field_count(state) == 3);
  for (size_t i : {1, 2}) {
    sirius_field observed{};
    REQUIRE(sirius_schema_field(state, i, &observed, nullptr) == SIRIUS_SUCCESS);
    CHECK(observed.type == SIRIUS_TYPE_INT64);
    CHECK(observed.nullable == 0);
  }
  REQUIRE(sirius_plan_aggregate(
            partial.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, measures, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle final(out, sirius_plan_node_release);
  CHECK(std::string(sirius_plan_describe(plan(final.get()).get())) ==
        "e0 = $0\n"
        "e2 = $3\n"
        "e3 = $1\n"
        "e4 = NULL\n"
        "e1 = CASE WHEN e2 THEN e3 ELSE e4 END\n"
        "e5 = $2\n"
        "Aggregate final keys=[order] measures=[count(late_lines), count(prices)]\n"
        "└─ Aggregate partial keys=[order] measures=[count(late_supplier), count(price)]\n"
        "   └─ Project [order := e0, late_supplier := e1, price := e5]\n"
        "      └─ Scan lines [order, supplier, price, late, name]  shards=explicit_splits\n");

  // No count of a String, and no state of a count that is not an Int64.
  auto refusal = [&](sirius_aggregate_phase phase, size_t counted) {
    const sirius_measure measure = {SIRIUS_AGGREGATE_COUNT, counted, "m", 1};
    sirius_error* error          = nullptr;
    CHECK(sirius_plan_aggregate(leaf.get(), phase, nullptr, 0, &measure, 1, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  CHECK(refusal(SIRIUS_AGGREGATE_PARTIAL, 4) == "Measure column is not Int64 or Float64");
  CHECK(refusal(SIRIUS_AGGREGATE_FINAL, 2) == "Measure column is not Int64");
  CHECK(refusal(SIRIUS_AGGREGATE_SINGLE, 5) == "Measure column is out of range");

  // A NULL has one of the types a column has.
  for (sirius_data_type type : {0, SIRIUS_TYPE_INT32 + 1}) {
    sirius_error* error = nullptr;
    CHECK(sirius_expression_literal_null(type, &raw, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(raw == nullptr);
    REQUIRE(error != nullptr);
    CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
          "Unsupported literal type");
    sirius_error_destroy(error);
  }
  CHECK(sirius_expression_literal_null(SIRIUS_TYPE_STRING, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  // A CASE does not coerce a NULL of another type.
  REQUIRE(sirius_expression_literal_null(SIRIUS_TYPE_FLOAT64, &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle no_price(raw, sirius_expression_release);
  CHECK(sirius_expression_case(
          column(leaf.get(), 3).get(), supplier.get(), no_price.get(), &raw, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C one-phase aggregates give final values, and an Int32 is a key but not a measure",
          "[public_plan][plan]")
{
  const sirius_field fields[] = {{"flag", 4, SIRIUS_TYPE_STRING, 1},
                                 {"price", 5, SIRIUS_TYPE_FLOAT64, 1},
                                 {"priority", 8, SIRIUS_TYPE_INT32, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw_schema, sirius_schema_release);
  CHECK(std::string(sirius_plan_describe(plan(scan(columns.get()).get()).get())) ==
        "ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"flag\": String?, \"price\": Float64?, \"priority\": Int32?\n");
  const sirius_field unknown = {"x", 1, SIRIUS_TYPE_INT32 + 1, 1};
  CHECK(sirius_schema_create(&unknown, 1, &raw_schema, nullptr) == SIRIUS_INVALID_ARGUMENT);
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  sirius_plan_node* raw_scan    = nullptr;
  REQUIRE(sirius_plan_scan_parquet_splits(
            "orders", 6, &split, 1, columns.get(), nullptr, 0, &raw_scan, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle leaf(raw_scan, sirius_plan_node_release);

  // The measures read raw columns, as a partial phase does, and an average is its one final
  // column.
  const size_t keys[]             = {0, 2};
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_AVG, 1, "avg_price", 9},
                                     {SIRIUS_AGGREGATE_COUNT_STAR, 99, "rows", 4},
                                     {SIRIUS_AGGREGATE_SUM, 1, "total", 5}};
  sirius_plan_node* out           = nullptr;
  REQUIRE(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_SINGLE, keys, 2, measures, 3, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle single(out, sirius_plan_node_release);
  auto* rows = sirius_plan_node_schema(single.get());
  REQUIRE(sirius_schema_field_count(rows) == 5);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(rows, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "priority");
  CHECK(observed.type == SIRIUS_TYPE_INT32);
  REQUIRE(sirius_schema_field(rows, 2, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "avg_price");
  CHECK(observed.type == SIRIUS_TYPE_FLOAT64);
  REQUIRE(sirius_schema_field(rows, 3, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "rows");
  CHECK(observed.type == SIRIUS_TYPE_INT64);
  CHECK(observed.nullable == 0);
  REQUIRE(sirius_schema_field(rows, 4, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "total");
  CHECK(std::string(sirius_plan_describe(plan(single.get()).get())) ==
        "Aggregate single keys=[flag, priority] measures=[avg(price), count(*), sum(price)]\n"
        "└─ Scan orders [flag, price, priority]  shards=explicit_splits\n");

  // No sum or average of an Int32, and no fourth phase.
  auto refusal = [&](sirius_aggregate_phase phase, sirius_measure measure) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_aggregate(leaf.get(), phase, nullptr, 0, &measure, 1, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  CHECK(refusal(SIRIUS_AGGREGATE_SINGLE, {SIRIUS_AGGREGATE_SUM, 2, "s", 1}) ==
        "Measure column is not Int64 or Float64");
  CHECK(refusal(SIRIUS_AGGREGATE_PARTIAL, {SIRIUS_AGGREGATE_AVG, 2, "a", 1}) ==
        "Average column is not Float64");
  CHECK(refusal(SIRIUS_AGGREGATE_SINGLE + 1, measures[1]) == "Unknown aggregate phase");

  // An Int32 compares with an Int32, and takes no arithmetic.
  sirius_expression* raw = nullptr;
  REQUIRE(sirius_expression_literal_int32(-7, &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle seven(raw, sirius_expression_release);
  CHECK(sirius_expression_type(seven.get()) == SIRIUS_TYPE_INT32);
  CHECK(sirius_expression_nullable(seven.get()) == 0);
  auto priority = column(leaf.get(), 2);
  CHECK(std::string(sirius_plan_describe(
          plan(filter(leaf.get(), compare(priority.get(), seven.get()).get()).get()).get())) ==
        "e1 = $2\n"
        "e2 = -7\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ Scan orders [flag, price, priority]  shards=explicit_splits\n");
  CHECK(sirius_expression_compare(
          priority.get(), SIRIUS_COMPARISON_EQUAL, literal(-7).get(), &raw, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_arithmetic(
          priority.get(), SIRIUS_ARITHMETIC_ADD, seven.get(), &raw, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(raw == nullptr);
  CHECK(sirius_expression_literal_int32(0, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE(
  "C hash joins print their type: a left semi join keeps the probe's columns, a left outer "
  "join makes the build's nullable, a right semi and a right anti join keep the build's "
  "columns, a null-aware left anti join the probe's, and a right outer join makes the probe's "
  "nullable",
  "[public_plan][plan]")
{
  const sirius_field order_fields[] = {{"o_orderkey", 10, SIRIUS_TYPE_INT64, 1},
                                       {"o_orderpriority", 15, SIRIUS_TYPE_STRING, 1}};
  const sirius_field line_fields[]  = {{"l_orderkey", 10, SIRIUS_TYPE_INT64, 1},
                                       {"l_shipmode", 10, SIRIUS_TYPE_STRING, 1}};
  const sirius_scan_split split     = {"part-0.parquet", 14, 0, 100};
  auto table                        = [&](const char* name, const sirius_field* fields) {
    sirius_schema* raw_schema = nullptr;
    REQUIRE(sirius_schema_create(fields, 2, &raw_schema, nullptr) == SIRIUS_SUCCESS);
    schema_handle columns(raw_schema, sirius_schema_release);
    sirius_plan_node* out = nullptr;
    REQUIRE(
      sirius_plan_scan_parquet_splits(
        name, std::string(name).size(), &split, 1, columns.get(), nullptr, 0, &out, nullptr) ==
      SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto orders      = table("orders", order_fields);
  auto lines       = table("lineitem", line_fields);
  const size_t key = 0;
  auto join        = [&](const sirius_plan_node* build, sirius_join_type type) {
    sirius_plan_node* out = nullptr;
    auto status =
      sirius_plan_hash_join(orders.get(), build, type, &key, &key, 1, nullptr, &out, nullptr);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };

  auto [inner_status, inner] = join(lines.get(), SIRIUS_JOIN_INNER);
  REQUIRE(inner_status == SIRIUS_SUCCESS);
  CHECK(sirius_schema_field_count(sirius_plan_node_schema(inner.get())) == 4);
  CHECK(std::string(sirius_plan_describe(plan(inner.get()).get())) ==
        "HashJoin inner [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n");

  // The orders that have a line: the probe's columns, as the probe declares them.
  auto [semi_status, semi] = join(lines.get(), SIRIUS_JOIN_LEFT_SEMI);
  REQUIRE(semi_status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_get_kind(semi.get()) == SIRIUS_NODE_HASH_JOIN);
  CHECK(sirius_plan_node_input(semi.get()) == orders.get());
  CHECK(sirius_plan_node_build_input(semi.get()) == lines.get());
  auto* kept = sirius_plan_node_schema(semi.get());
  REQUIRE(sirius_schema_field_count(kept) == 2);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(kept, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "o_orderpriority");
  CHECK(observed.type == SIRIUS_TYPE_STRING);
  CHECK(std::string(sirius_plan_describe(plan(semi.get()).get())) ==
        "HashJoin left_semi [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n");

  // The build's names are not in a semi join's output, so they may be the probe's.
  CHECK(join(orders.get(), SIRIUS_JOIN_INNER).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(join(orders.get(), SIRIUS_JOIN_LEFT_SEMI).first == SIRIUS_SUCCESS);

  // Every order, with the count of its lines or a NULL: the build's columns are nullable in
  // the output, whatever the build declares.
  const sirius_field count_fields[] = {{"l_orderkey", 10, SIRIUS_TYPE_INT64, 0},
                                       {"lines", 5, SIRIUS_TYPE_INT64, 0}};
  auto counts                       = table("line_counts", count_fields);
  auto [outer_status, outer]        = join(counts.get(), SIRIUS_JOIN_LEFT);
  REQUIRE(outer_status == SIRIUS_SUCCESS);
  auto* padded = sirius_plan_node_schema(outer.get());
  REQUIRE(sirius_schema_field_count(padded) == 4);
  for (size_t i : {2, 3}) {
    REQUIRE(sirius_schema_field(padded, i, &observed, nullptr) == SIRIUS_SUCCESS);
    CHECK(observed.type == SIRIUS_TYPE_INT64);
    CHECK(observed.nullable == 1);
  }
  CHECK(std::string(observed.name, observed.name_size) == "lines");
  REQUIRE(sirius_schema_field(sirius_plan_node_schema(counts.get()), 1, &observed, nullptr) ==
          SIRIUS_SUCCESS);
  CHECK(observed.nullable == 0);
  CHECK(std::string(sirius_plan_describe(plan(outer.get()).get())) ==
        "HashJoin left [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan line_counts [l_orderkey, lines]  shards=explicit_splits\n");
  CHECK(join(orders.get(), SIRIUS_JOIN_LEFT).first == SIRIUS_INVALID_ARGUMENT);

  // The line counts of the orders there are: the build's columns, as the build declares them,
  // and orders still probes.
  auto [right_status, right] = join(counts.get(), SIRIUS_JOIN_RIGHT_SEMI);
  REQUIRE(right_status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_input(right.get()) == orders.get());
  CHECK(sirius_plan_node_build_input(right.get()) == counts.get());
  auto* built = sirius_plan_node_schema(right.get());
  REQUIRE(sirius_schema_field_count(built) == 2);
  REQUIRE(sirius_schema_field(built, 0, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "l_orderkey");
  REQUIRE(sirius_schema_field(built, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "lines");
  CHECK(observed.type == SIRIUS_TYPE_INT64);
  CHECK(observed.nullable == 0);
  CHECK(std::string(sirius_plan_describe(plan(right.get()).get())) ==
        "HashJoin right_semi [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan line_counts [l_orderkey, lines]  shards=explicit_splits\n");
  // The probe's names are not in its output, so they may be the build's.
  CHECK(join(orders.get(), SIRIUS_JOIN_RIGHT_SEMI).first == SIRIUS_SUCCESS);

  // The line counts of the orders there are not: the build's columns again, and orders still
  // probes.
  auto [right_anti_status, right_anti] = join(counts.get(), SIRIUS_JOIN_RIGHT_ANTI);
  REQUIRE(right_anti_status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_input(right_anti.get()) == orders.get());
  CHECK(sirius_plan_node_build_input(right_anti.get()) == counts.get());
  auto* orphans = sirius_plan_node_schema(right_anti.get());
  REQUIRE(sirius_schema_field_count(orphans) == 2);
  REQUIRE(sirius_schema_field(orphans, 0, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "l_orderkey");
  REQUIRE(sirius_schema_field(orphans, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "lines");
  CHECK(observed.nullable == 0);
  CHECK(std::string(sirius_plan_describe(plan(right_anti.get()).get())) ==
        "HashJoin right_anti [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan line_counts [l_orderkey, lines]  shards=explicit_splits\n");
  CHECK(join(orders.get(), SIRIUS_JOIN_RIGHT_ANTI).first == SIRIUS_SUCCESS);

  // The orders whose key is NOT IN the lines': the probe's columns, as the probe declares
  // them.
  auto [anti_status, anti] = join(lines.get(), SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI);
  REQUIRE(anti_status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_input(anti.get()) == orders.get());
  CHECK(sirius_plan_node_build_input(anti.get()) == lines.get());
  auto* unmatched = sirius_plan_node_schema(anti.get());
  REQUIRE(sirius_schema_field_count(unmatched) == 2);
  REQUIRE(sirius_schema_field(unmatched, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "o_orderpriority");
  CHECK(std::string(sirius_plan_describe(plan(anti.get()).get())) ==
        "HashJoin null_aware_left_anti [o_orderkey] = build [l_orderkey]\n"
        "├─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "└─ Scan lineitem [l_orderkey, l_shipmode]  shards=explicit_splits\n");
  CHECK(join(orders.get(), SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI).first == SIRIUS_SUCCESS);
  // It has one key: NOT IN over a row of keys is not stated.
  {
    const size_t both[]   = {0, 1};
    sirius_plan_node* out = nullptr;
    sirius_error* error   = nullptr;
    CHECK(sirius_plan_hash_join(orders.get(),
                                lines.get(),
                                SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI,
                                both,
                                both,
                                2,
                                nullptr,
                                &out,
                                &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
          "A null-aware left anti join has one key");
    sirius_error_destroy(error);
  }

  // Every order, with the count of its lines or a NULL, where the counts probe and the orders
  // build: the probe's columns are nullable in the output, whatever the probe declares.
  {
    sirius_plan_node* out = nullptr;
    REQUIRE(
      sirius_plan_hash_join(
        counts.get(), orders.get(), SIRIUS_JOIN_RIGHT, &key, &key, 1, nullptr, &out, nullptr) ==
      SIRIUS_SUCCESS);
    node_handle right_join(out, sirius_plan_node_release);
    CHECK(sirius_plan_node_input(right_join.get()) == counts.get());
    CHECK(sirius_plan_node_build_input(right_join.get()) == orders.get());
    auto* padded_probe = sirius_plan_node_schema(right_join.get());
    REQUIRE(sirius_schema_field_count(padded_probe) == 4);
    for (size_t i : {0, 1}) {
      REQUIRE(sirius_schema_field(padded_probe, i, &observed, nullptr) == SIRIUS_SUCCESS);
      CHECK(observed.type == SIRIUS_TYPE_INT64);
      CHECK(observed.nullable == 1);
    }
    CHECK(std::string(observed.name, observed.name_size) == "lines");
    REQUIRE(sirius_schema_field(padded_probe, 3, &observed, nullptr) == SIRIUS_SUCCESS);
    CHECK(std::string(observed.name, observed.name_size) == "o_orderpriority");
    CHECK(std::string(sirius_plan_describe(plan(right_join.get()).get())) ==
          "HashJoin right [l_orderkey] = build [o_orderkey]\n"
          "├─ Scan line_counts [l_orderkey, lines]  shards=explicit_splits\n"
          "└─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n");
    // The build's columns stay as the build declares them, and the names of both sides are in
    // the output.
    auto [build_status, build_kept] = join(counts.get(), SIRIUS_JOIN_RIGHT);
    REQUIRE(build_status == SIRIUS_SUCCESS);
    REQUIRE(sirius_schema_field(sirius_plan_node_schema(build_kept.get()), 3, &observed, nullptr) ==
            SIRIUS_SUCCESS);
    CHECK(observed.nullable == 0);
    CHECK(join(orders.get(), SIRIUS_JOIN_RIGHT).first == SIRIUS_INVALID_ARGUMENT);
  }

  for (sirius_join_type unknown : {0u, SIRIUS_JOIN_RIGHT + 1u}) {
    sirius_plan_node* out = nullptr;
    sirius_error* error   = nullptr;
    CHECK(sirius_plan_hash_join(
            orders.get(), lines.get(), unknown, &key, &key, 1, nullptr, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
          "Unknown join type");
    sirius_error_destroy(error);
  }
}

TEST_CASE("C nested-loop joins pair their inputs, and a filter over one is its condition",
          "[public_plan][plan]")
{
  const sirius_field sum_fields[]   = {{"ps_partkey", 10, SIRIUS_TYPE_INT64, 1},
                                       {"value", 5, SIRIUS_TYPE_FLOAT64, 1}};
  const sirius_field total_fields[] = {{"total", 5, SIRIUS_TYPE_FLOAT64, 0}};
  const sirius_scan_split split     = {"part-0.parquet", 14, 0, 100};
  auto table = [&](const char* name, const sirius_field* fields, size_t count) {
    sirius_schema* raw_schema = nullptr;
    REQUIRE(sirius_schema_create(fields, count, &raw_schema, nullptr) == SIRIUS_SUCCESS);
    schema_handle columns(raw_schema, sirius_schema_release);
    sirius_plan_node* out = nullptr;
    REQUIRE(
      sirius_plan_scan_parquet_splits(
        name, std::string(name).size(), &split, 1, columns.get(), nullptr, 0, &out, nullptr) ==
      SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto sums  = table("sums", sum_fields, 2);
  auto total = table("total", total_fields, 1);

  // Every pair of a sum and the total: the probe's columns, then the build's, as each side
  // declares them.
  sirius_plan_node* out = nullptr;
  REQUIRE(sirius_plan_nested_loop_join(sums.get(), total.get(), &out, nullptr) == SIRIUS_SUCCESS);
  node_handle pairs(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(pairs.get()) == SIRIUS_NODE_NESTED_LOOP_JOIN);
  CHECK(sirius_plan_node_input(pairs.get()) == sums.get());
  CHECK(sirius_plan_node_build_input(pairs.get()) == total.get());
  auto* paired = sirius_plan_node_schema(pairs.get());
  REQUIRE(sirius_schema_field_count(paired) == 3);
  sirius_field observed{};
  REQUIRE(sirius_schema_field(paired, 1, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "value");
  CHECK(observed.nullable == 1);
  REQUIRE(sirius_schema_field(paired, 2, &observed, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(observed.name, observed.name_size) == "total");
  CHECK(observed.type == SIRIUS_TYPE_FLOAT64);
  CHECK(observed.nullable == 0);
  CHECK(std::string(sirius_plan_describe(plan(pairs.get()).get())) ==
        "NestedLoopJoin inner\n"
        "├─ Scan sums [ps_partkey, value]  shards=explicit_splits\n"
        "└─ Scan total [total]  shards=explicit_splits\n");

  // The sums above the total: the join's condition is a filter over it, whose predicate reads
  // a column of each side.
  auto value                   = column(pairs.get(), 1);
  auto limit                   = column(pairs.get(), 2);
  sirius_expression* raw_above = nullptr;
  REQUIRE(sirius_expression_compare(
            value.get(), SIRIUS_COMPARISON_GREATER, limit.get(), &raw_above, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle above(raw_above, sirius_expression_release);
  auto kept = filter(pairs.get(), above.get());
  CHECK(sirius_plan_node_schema(kept.get()) == paired);
  CHECK(std::string(sirius_plan_describe(plan(kept.get()).get())) ==
        "e1 = $1\n"
        "e2 = $2\n"
        "e0 = e1 > e2\n"
        "Filter(e0)\n"
        "└─ NestedLoopJoin inner\n"
        "   ├─ Scan sums [ps_partkey, value]  shards=explicit_splits\n"
        "   └─ Scan total [total]  shards=explicit_splits\n");
  // A column of one input is not a column of the pairs.
  auto of_probe = column(sums.get(), 1);
  auto of_build = column(total.get(), 0);
  CHECK(sirius_expression_compare(
          of_probe.get(), SIRIUS_COMPARISON_GREATER, of_build.get(), &raw_above, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // A column name on both sides, no input, no output slot, and a terminal as an input.
  sirius_error* error = nullptr;
  CHECK(sirius_plan_nested_loop_join(sums.get(), sums.get(), &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
        "Duplicate output column name");
  sirius_error_destroy(error);
  CHECK(sirius_plan_nested_loop_join(nullptr, total.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_nested_loop_join(sums.get(), nullptr, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_nested_loop_join(sums.get(), total.get(), nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  REQUIRE(sirius_plan_output(total.get(), "result", 6, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle result(out, sirius_plan_node_release);
  CHECK(sirius_plan_nested_loop_join(sums.get(), result.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_nested_loop_join(result.get(), sums.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
}

TEST_CASE("C runtime filters name a scan's columns and a join's keys", "[public_plan][plan]")
{
  const sirius_field line_fields[]  = {{"l_orderkey", 10, SIRIUS_TYPE_INT64, 1},
                                       {"l_suppkey", 9, SIRIUS_TYPE_INT64, 1}};
  const sirius_field order_fields[] = {{"o_orderkey", 10, SIRIUS_TYPE_INT64, 1},
                                       {"o_custkey", 9, SIRIUS_TYPE_INT64, 1}};
  auto columns_of                   = [](const sirius_field* fields) {
    sirius_schema* out = nullptr;
    REQUIRE(sirius_schema_create(fields, 2, &out, nullptr) == SIRIUS_SUCCESS);
    return schema_handle(out, sirius_schema_release);
  };
  auto lines                    = columns_of(line_fields);
  auto orders                   = columns_of(order_fields);
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  auto message                  = [](sirius_error* error) {
    REQUIRE(error != nullptr);
    std::string text(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return text;
  };
  auto split_scan = [&](std::string_view table,
                        const sirius_schema* columns,
                        const sirius_runtime_filter* filters,
                        size_t count,
                        sirius_error** error = nullptr) {
    sirius_plan_node* out = nullptr;
    auto status           = sirius_plan_scan_parquet_splits(
      table.data(), table.size(), &split, 1, columns, filters, count, &out, error);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };

  const sirius_runtime_filter applied[] = {{2, 1, SIRIUS_FILTER_WAIT_BUILD},
                                           {5, 0, SIRIUS_FILTER_WAIT_NEVER}};
  auto [filtered_status, filtered]      = split_scan("lineitem", lines.get(), applied, 2);
  REQUIRE(filtered_status == SIRIUS_SUCCESS);
  // A filter leaves the scan's columns as they are.
  CHECK(sirius_plan_node_schema(filtered.get()) == lines.get());
  CHECK(std::string(sirius_plan_describe(plan(filtered.get()).get())) ==
        "Scan lineitem [l_orderkey, l_suppkey]  shards=explicit_splits "
        "filters=[rf2:l_suppkey, rf5:l_orderkey]\n");

  sirius_error* error                        = nullptr;
  const sirius_runtime_filter out_of_range[] = {{2, 2, SIRIUS_FILTER_WAIT_BUILD}};
  CHECK(split_scan("lineitem", lines.get(), out_of_range, 1, &error).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Runtime filter column is out of range");
  const sirius_runtime_filter repeated[] = {{2, 0, SIRIUS_FILTER_WAIT_BUILD},
                                            {2, 1, SIRIUS_FILTER_WAIT_BUILD}};
  CHECK(split_scan("lineitem", lines.get(), repeated, 2, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Duplicate runtime filter id");
  CHECK(split_scan("lineitem", lines.get(), nullptr, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Runtime filters are NULL");
  // A scan states for each filter whether it waits for the build input: never or build.
  const sirius_runtime_filter unknown_wait[] = {{5, 0, SIRIUS_FILTER_WAIT_BUILD + 1}};
  CHECK(split_scan("lineitem", lines.get(), unknown_wait, 1, &error).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Unknown runtime filter wait");

  auto build        = split_scan("orders", orders.get(), nullptr, 0).second;
  const size_t keys = 0;
  auto join         = [&](sirius_join_type type,
                  const sirius_runtime_filter* filters,
                  size_t count,
                  sirius_error** error = nullptr) {
    sirius_plan_node* out             = nullptr;
    const sirius_join_options options = {filters, count};
    auto status                       = sirius_plan_hash_join(
      filtered.get(), build.get(), type, &keys, &keys, 1, &options, &out, error);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  const sirius_runtime_filter built[] = {{5, 0, SIRIUS_FILTER_WAIT_NEVER}};
  auto [inner_status, inner]          = join(SIRIUS_JOIN_INNER, built, 1);
  REQUIRE(inner_status == SIRIUS_SUCCESS);
  CHECK(sirius_schema_field_count(sirius_plan_node_schema(inner.get())) == 4);
  CHECK(std::string(sirius_plan_describe(plan(inner.get()).get())) ==
        "HashJoin inner [l_orderkey] = build [o_orderkey] builds=[rf5:o_orderkey]\n"
        "├─ Scan lineitem [l_orderkey, l_suppkey]  shards=explicit_splits "
        "filters=[rf2:l_suppkey, rf5:l_orderkey]\n"
        "└─ Scan orders [o_orderkey, o_custkey]  shards=explicit_splits\n");
  auto [semi_status, semi] = join(SIRIUS_JOIN_LEFT_SEMI, built, 1);
  REQUIRE(semi_status == SIRIUS_SUCCESS);
  CHECK(sirius_schema_field_count(sirius_plan_node_schema(semi.get())) == 2);
  // The wait is the scan's to state: a join's filter that states one is refused.
  const sirius_runtime_filter waiting[] = {{5, 0, SIRIUS_FILTER_WAIT_BUILD}};
  CHECK(join(SIRIUS_JOIN_INNER, waiting, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A runtime filter states its wait on the scan that applies it");
  // Without options the join builds no filter, as with options that state none.
  {
    sirius_plan_node* out = nullptr;
    REQUIRE(
      sirius_plan_hash_join(
        filtered.get(), build.get(), SIRIUS_JOIN_INNER, &keys, &keys, 1, nullptr, &out, nullptr) ==
      SIRIUS_SUCCESS);
    node_handle unfiltered(out, sirius_plan_node_release);
    CHECK(std::string(sirius_plan_describe(plan(unfiltered.get()).get())) ==
          std::string(
            sirius_plan_describe(plan(join(SIRIUS_JOIN_INNER, nullptr, 0).second.get()).get())));
    CHECK(std::string(sirius_plan_describe(plan(unfiltered.get()).get()))
            .starts_with("HashJoin inner [l_orderkey] = build [o_orderkey]\n"));
  }

  // A left join returns the probe rows without a match, which a filter would drop.
  CHECK(join(SIRIUS_JOIN_LEFT, built, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A left join builds no runtime filter");
  CHECK(join(SIRIUS_JOIN_LEFT, nullptr, 0).first == SIRIUS_SUCCESS);
  CHECK(join(SIRIUS_JOIN_RIGHT_SEMI, built, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A right semi join builds no runtime filter");
  CHECK(join(SIRIUS_JOIN_RIGHT_SEMI, nullptr, 0).first == SIRIUS_SUCCESS);
  CHECK(join(SIRIUS_JOIN_RIGHT_ANTI, built, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A right anti join builds no runtime filter");
  CHECK(join(SIRIUS_JOIN_RIGHT_ANTI, nullptr, 0).first == SIRIUS_SUCCESS);
  CHECK(join(SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI, built, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A null-aware left anti join builds no runtime filter");
  CHECK(join(SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI, nullptr, 0).first == SIRIUS_SUCCESS);
  CHECK(join(SIRIUS_JOIN_RIGHT, built, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "A right join builds no runtime filter");
  CHECK(join(SIRIUS_JOIN_RIGHT, nullptr, 0).first == SIRIUS_SUCCESS);

  // A join's filter names a position in its key lists, not a column.
  const sirius_runtime_filter not_a_key[] = {{5, 1, SIRIUS_FILTER_WAIT_NEVER}};
  CHECK(join(SIRIUS_JOIN_INNER, not_a_key, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Runtime filter column is out of range");
  const sirius_runtime_filter twice[] = {{5, 0, SIRIUS_FILTER_WAIT_NEVER},
                                         {5, 0, SIRIUS_FILTER_WAIT_NEVER}};
  CHECK(join(SIRIUS_JOIN_INNER, twice, 2, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Duplicate runtime filter id");
  CHECK(join(SIRIUS_JOIN_INNER, nullptr, 1, &error).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Runtime filters are NULL");
}

TEST_CASE("C instance plans print the stages of a three-stage aggregation", "[public_plan][plan]")
{
  using set_handle = handle<sirius_worker_set, sirius_worker_set_release>;
  auto workers     = [](const char* name, size_t size) {
    sirius_worker_set* out = nullptr;
    REQUIRE(sirius_worker_set_create(name, std::string(name).size(), size, &out, nullptr) ==
            SIRIUS_SUCCESS);
    return set_handle(out, sirius_worker_set_release);
  };
  sirius_plan_node* out = nullptr;
  // Reads the node a factory wrote to `out`; a call's status is its only argument, so the
  // factory has returned by then.
  auto owned = [&out](sirius_status status) {
    REQUIRE(status == SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto instance = [](
                    const sirius_plan_node* terminal, const sirius_worker_set* set, size_t worker) {
    sirius_plan* out = nullptr;
    auto status      = sirius_plan_create_instance(terminal, set, worker, &out, nullptr);
    return std::pair{status, plan_handle(out, sirius_plan_release)};
  };
  auto frag2 = workers("frag2", 4);
  auto frag1 = workers("frag1", 2);
  auto frag0 = workers("frag0", 1);
  CHECK(sirius_worker_set_size(frag2.get()) == 4);
  CHECK(sirius_worker_set_size(nullptr) == 0);

  const sirius_field fields[] = {{"RainToday", 9, SIRIUS_TYPE_STRING, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 1, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle weather(raw_schema, sirius_schema_release);
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  const size_t key              = 0;

  // S1: scan, partial count, hashed on the key to the two workers of frag1.
  auto leaf                  = owned(sirius_plan_scan_parquet_splits(
    "weather", 7, &split, 1, weather.get(), nullptr, 0, &out, nullptr));
  const sirius_measure count = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "cnt", 3};
  auto partial               = owned(
    sirius_plan_aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, &key, 1, &count, 1, &out, nullptr));
  const sirius_exchange hash = {SIRIUS_EXCHANGE_HASH, &key, 1, frag1.get()};
  auto hashed = owned(sirius_plan_exchange_sink(partial.get(), 1, &hash, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(hashed.get()) == SIRIUS_NODE_EXCHANGE_SINK);
  CHECK(sirius_plan_node_input(hashed.get()) == partial.get());
  CHECK(sirius_plan_node_schema(hashed.get()) == sirius_plan_node_schema(partial.get()));
  auto [s1_status, s1] = instance(hashed.get(), frag2.get(), 3);
  REQUIRE(s1_status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_is_instance(s1.get()) == 1);
  CHECK(sirius_plan_instance_worker(s1.get()) == 3);
  CHECK(std::string(sirius_plan_describe(s1.get())) ==
        "Stage S1 instance frag2#3\n"
        "ExchangeSink x1 hash(RainToday) -> frag1[2]\n"
        "└─ Aggregate partial keys=[RainToday] measures=[count(*)]\n"
        "   └─ Scan weather [RainToday]  shards=explicit_splits\n");

  // S2: the partial states of all four leaves, merged, gathered to the one worker of frag0.
  auto states = owned(sirius_plan_exchange_source(
    1, sirius_plan_node_schema(partial.get()), &hash, frag2.get(), &out, nullptr));
  CHECK(sirius_plan_node_get_kind(states.get()) == SIRIUS_NODE_EXCHANGE_SOURCE);
  CHECK(sirius_plan_node_input(states.get()) == nullptr);
  const sirius_measure merged  = {SIRIUS_AGGREGATE_COUNT_STAR, 1, "cnt", 3};
  auto final_aggregate         = owned(sirius_plan_aggregate(
    states.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, &merged, 1, &out, nullptr));
  const sirius_exchange gather = {SIRIUS_EXCHANGE_GATHER, nullptr, 0, frag0.get()};
  auto gathered =
    owned(sirius_plan_exchange_sink(final_aggregate.get(), 2, &gather, &out, nullptr));
  auto [s2_status, s2] = instance(gathered.get(), frag1.get(), 0);
  REQUIRE(s2_status == SIRIUS_SUCCESS);
  CHECK(std::string(sirius_plan_describe(s2.get())) ==
        "Stage S2 instance frag1#0\n"
        "ExchangeSink x2 gather -> frag0[1]\n"
        "└─ Aggregate final keys=[RainToday] measures=[count(*)]\n"
        "   └─ ExchangeSource x1 hash(RainToday) <- S1 senders=frag2[4]\n");

  // S3: what the two merges send, returned as the query's result.
  auto merges = owned(sirius_plan_exchange_source(
    2, sirius_plan_node_schema(final_aggregate.get()), &gather, frag1.get(), &out, nullptr));
  auto result = owned(sirius_plan_output(merges.get(), "result", 6, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(result.get()) == SIRIUS_NODE_OUTPUT);
  auto [s3_status, s3] = instance(result.get(), frag0.get(), 0);
  REQUIRE(s3_status == SIRIUS_SUCCESS);
  CHECK(std::string(sirius_plan_describe(s3.get())) ==
        "Stage S:result instance frag0#0\n"
        "Output \"result\"\n"
        "└─ ExchangeSource x2 gather <- S2 senders=frag1[2]\n");

  // A plan that is not an instance has no stage line and no worker.
  auto whole = plan(result.get());
  CHECK(sirius_plan_is_instance(whole.get()) == 0);
  CHECK(sirius_plan_instance_worker(whole.get()) == 0);
  CHECK(std::string(sirius_plan_describe(whole.get())) ==
        "Output \"result\"\n└─ ExchangeSource x2 gather <- S2 senders=frag1[2]\n");
  // The instance keeps its nodes after every other reference is gone.
  hashed.reset();
  partial.reset();
  leaf.reset();
  frag2.reset();
  auto* retained_sink = sirius_plan_root(s1.get());
  CHECK(sirius_plan_node_get_kind(retained_sink) == SIRIUS_NODE_EXCHANGE_SINK);
  auto* retained_scan = sirius_plan_node_input(sirius_plan_node_input(retained_sink));
  CHECK(sirius_plan_node_get_kind(retained_scan) == SIRIUS_NODE_PARQUET_SPLIT_SCAN);
  sirius_field retained_field{};
  REQUIRE(sirius_schema_field(
            sirius_plan_node_schema(retained_scan), 0, &retained_field, nullptr) == SIRIUS_SUCCESS);
  CHECK(std::string(retained_field.name, retained_field.name_size) == "RainToday");

  // Refusals: a worker outside its set, a node that is not a terminal, a terminal as an input,
  // a gather to two workers or with a key, a hash without a key or on a column out of range,
  // a broadcast with a key,
  // and an empty set or name.
  CHECK(instance(result.get(), frag0.get(), 1).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(instance(merges.get(), frag0.get(), 0).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(instance(result.get(), nullptr, 0).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_output(result.get(), "again", 5, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_exchange_sink(gathered.get(), 3, &gather, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_aggregate(
          gathered.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, nullptr, 0, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  const sirius_exchange wide_gather     = {SIRIUS_EXCHANGE_GATHER, nullptr, 0, frag1.get()};
  const sirius_exchange keyed_gather    = {SIRIUS_EXCHANGE_GATHER, &key, 1, frag0.get()};
  const sirius_exchange keyless_hash    = {SIRIUS_EXCHANGE_HASH, nullptr, 0, frag1.get()};
  const sirius_exchange keyed_broadcast = {SIRIUS_EXCHANGE_BROADCAST, &key, 1, frag1.get()};
  CHECK(sirius_plan_exchange_sink(merges.get(), 3, &keyed_broadcast, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  const size_t missing             = 2;
  const sirius_exchange wrong_hash = {SIRIUS_EXCHANGE_HASH, &missing, 1, frag1.get()};
  const sirius_exchange unknown    = {9, &key, 1, frag1.get()};
  const sirius_exchange untargeted = {SIRIUS_EXCHANGE_HASH, &key, 1, nullptr};
  // An exchange source states the exchange as its sink does, and is refused as its sink is: the
  // key of a hash is a column of the source's schema.
  auto* arriving = sirius_plan_node_schema(final_aggregate.get());
  for (const auto* refused : {&wide_gather,
                              &keyed_gather,
                              &keyless_hash,
                              &keyed_broadcast,
                              &wrong_hash,
                              &unknown,
                              &untargeted}) {
    CHECK(sirius_plan_exchange_sink(final_aggregate.get(), 2, refused, &out, nullptr) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    CHECK(sirius_plan_exchange_source(2, arriving, refused, frag1.get(), &out, nullptr) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
  }
  sirius_error* error = nullptr;
  CHECK(sirius_plan_exchange_source(2, arriving, &keyed_gather, frag1.get(), &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  REQUIRE(error != nullptr);
  CHECK(std::string(sirius_error_message(error), sirius_error_message_size(error)) ==
        "A gather exchange takes no keys");
  sirius_error_destroy(error);
  // A source prints the mode of its exchange: a broadcast here, to the two workers of frag1.
  const sirius_exchange broadcast = {SIRIUS_EXCHANGE_BROADCAST, nullptr, 0, frag1.get()};
  auto copies =
    owned(sirius_plan_exchange_source(7, arriving, &broadcast, frag0.get(), &out, nullptr));
  CHECK(std::string(sirius_plan_describe(plan(copies.get()).get())) ==
        "ExchangeSource x7 broadcast <- S7 senders=frag0[1]\n");
  CHECK(sirius_plan_exchange_sink(final_aggregate.get(), 2, nullptr, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_exchange_source(2, nullptr, &gather, frag1.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_exchange_source(2, arriving, &gather, nullptr, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_exchange_source(2, arriving, nullptr, frag1.get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  sirius_worker_set* empty = nullptr;
  CHECK(sirius_worker_set_create("frag9", 5, 0, &empty, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_worker_set_create("", 0, 1, &empty, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(empty == nullptr);
  sirius_worker_set_retain(nullptr);
  sirius_worker_set_release(nullptr);
}

TEST_CASE("C top-N nodes print their limit and keys and refuse no rows or keys",
          "[public_plan][plan]")
{
  auto fields                  = schema();
  auto leaf                    = scan(fields.get());
  const sirius_sort_key keys[] = {{0, 1, 0}, {1, 0, 1}};
  sirius_plan_node* out        = nullptr;
  REQUIRE(sirius_plan_top_n(leaf.get(), 100, keys, 2, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle first(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(first.get()) == SIRIUS_NODE_TOP_N);
  CHECK(sirius_plan_node_input(first.get()) == leaf.get());
  CHECK(sirius_plan_node_schema(first.get()) == fields.get());
  CHECK(std::string(sirius_plan_describe(plan(first.get()).get())) ==
        "TopN 100 [id desc, active asc nulls first]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n");

  // No row to keep, no key, a key twice, a key outside the schema, a direction that is not 0
  // or 1, and no input.
  const sirius_sort_key twice[]   = {{0, 0, 0}, {0, 1, 0}};
  const sirius_sort_key outside[] = {{2, 0, 0}};
  const sirius_sort_key unknown[] = {{0, 2, 0}};
  CHECK(sirius_plan_top_n(leaf.get(), 0, keys, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_plan_top_n(leaf.get(), 100, keys, 0, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_top_n(leaf.get(), 100, nullptr, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_top_n(leaf.get(), 100, twice, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_top_n(leaf.get(), 100, outside, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_top_n(leaf.get(), 100, unknown, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_top_n(nullptr, 100, keys, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_top_n(leaf.get(), 100, keys, 2, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
  // A terminal is the input of no node.
  REQUIRE(sirius_plan_output(first.get(), "result", 6, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle result(out, sirius_plan_node_release);
  CHECK(sirius_plan_top_n(result.get(), 100, keys, 2, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
}
