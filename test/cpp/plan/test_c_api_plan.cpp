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
}
