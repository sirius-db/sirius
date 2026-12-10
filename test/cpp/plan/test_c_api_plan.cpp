// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/engine_type.hpp"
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
#include <limits>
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
expression_handle text(std::string_view value)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_string(value.data(), value.size(), &out, nullptr) ==
          SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle int32(int32_t value)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_int32(value, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle float64(double value)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_float64(value, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle date32(int32_t days)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_date32(days, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle null_of(sirius_data_type type)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_literal_null(type, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
expression_handle binary(const sirius_expression* left,
                         sirius_binary_operator operation,
                         const sirius_expression* right)
{
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_binary(left, operation, right, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_expression_release};
}
/// The diagnostic of a construction that is refused. @p attempt takes the two output slots.
template <class F>
std::string refusal(F&& attempt)
{
  sirius_expression* out = nullptr;
  sirius_error* error    = nullptr;
  CHECK(attempt(&out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  std::string message(sirius_error_message(error), sirius_error_message_size(error));
  sirius_error_destroy(error);
  return message;
}
sirius_status call(std::string_view name,
                   std::initializer_list<const sirius_expression*> arguments,
                   sirius_expression** out,
                   sirius_error** error = nullptr)
{
  return sirius_expression_call(
    name.data(), name.size(), arguments.begin(), arguments.size(), out, error);
}
std::string refused_call(std::string_view name,
                         std::initializer_list<const sirius_expression*> arguments)
{
  sirius_expression* out = nullptr;
  sirius_error* error    = nullptr;
  CHECK(call(name, arguments, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  std::string message(sirius_error_message(error), sirius_error_message_size(error));
  sirius_error_destroy(error);
  return message;
}
sirius_status logical(sirius_logical operation,
                      std::initializer_list<const sirius_expression*> operands,
                      sirius_expression** out,
                      sirius_error** error = nullptr)
{
  return sirius_expression_logical(operation, operands.begin(), operands.size(), out, error);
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

std::string type_text(sirius_data_type type)
{
  switch (type) {
    case SIRIUS_TYPE_BOOLEAN: return "Boolean";
    case SIRIUS_TYPE_INT32: return "Int32";
    case SIRIUS_TYPE_INT64: return "Int64";
    case SIRIUS_TYPE_FLOAT32: return "Float32";
    case SIRIUS_TYPE_FLOAT64: return "Float64";
    case SIRIUS_TYPE_STRING: return "String";
    case SIRIUS_TYPE_DATE32: return "Date32";
  }
  return "type " + std::to_string(type);
}
schema_handle schema_of(std::initializer_list<sirius_field> fields)
{
  sirius_schema* out = nullptr;
  REQUIRE(sirius_schema_create(fields.begin(), fields.size(), &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_schema_release};
}
// A scan of one split of a local file, under the display name `table`.
node_handle split_scan(std::string_view table, const sirius_schema* schema)
{
  const sirius_scan_split split = {"part-0.parquet", 14, 0, 100};
  sirius_plan_node* out         = nullptr;
  REQUIRE(sirius_plan_scan_parquet_splits(
            table.data(), table.size(), &split, 1, schema, &out, nullptr) == SIRIUS_SUCCESS);
  return {out, sirius_plan_node_release};
}
// The message of a diagnostic, which it destroys.
std::string message_of(sirius_error* error)
{
  REQUIRE(error != nullptr);
  std::string message(sirius_error_message(error), sirius_error_message_size(error));
  sirius_error_destroy(error);
  return message;
}

// The output columns of a node, as `name Type?`.
std::string columns_of(const sirius_plan_node* node)
{
  auto* fields = sirius_plan_node_schema(node);
  std::string text;
  for (size_t i = 0; i < sirius_schema_field_count(fields); ++i) {
    sirius_field field{};
    REQUIRE(sirius_schema_field(fields, i, &field, nullptr) == SIRIUS_SUCCESS);
    text += (i ? ", " : "") + std::string(field.name, field.name_size) + " " +
            type_text(field.type) + (field.nullable ? "?" : "");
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

TEST_CASE("C output terminals retain their input and must be terminal", "[public_plan]")
{
  auto fields           = schema();
  auto input            = scan(fields.get());
  const auto* input_ref = input.get();
  sirius_plan_node* raw = nullptr;
  std::string name      = "result";
  REQUIRE(sirius_plan_output(input.get(), name.data(), name.size(), &raw, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle collector(raw, sirius_plan_node_release);
  name.assign("changed");
  input.reset();

  CHECK(sirius_plan_node_get_kind(collector.get()) == SIRIUS_NODE_OUTPUT);
  CHECK(sirius_plan_node_schema(collector.get()) == fields.get());
  CHECK(sirius_plan_node_input(collector.get()) == input_ref);
  auto query = plan(collector.get());
  CHECK(
    std::string_view(sirius_plan_describe(query.get())).starts_with("Output(name=\"result\")\n"));

  sirius_plan_node* invalid = nullptr;
  CHECK(sirius_plan_output(input_ref, "", 0, &invalid, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(invalid == nullptr);
  CHECK(sirius_plan_output(collector.get(), "result", 6, &invalid, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(invalid == nullptr);
  auto predicate = truth();
  CHECK(sirius_plan_filter(collector.get(), predicate.get(), &invalid, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(invalid == nullptr);

  // These descriptors are valid independently of the input, so refusal must enforce
  // the terminal boundary rather than fail a scope, key, or measure check.
  auto one                                = literal(1);
  const sirius_named_expression columns[] = {{one.get(), "one", 3}};
  const sirius_measure measures[]         = {{SIRIUS_AGGREGATE_COUNT_STAR, 999, "rows", 4}};
  const sirius_sort_key order[]           = {{0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
  const auto refused                      = [&](auto create) {
    sirius_plan_node* out = nullptr;
    sirius_error* error   = nullptr;
    auto status           = create(&out, &error);
    node_handle result(out, sirius_plan_node_release);
    auto diagnostic =
      std::unique_ptr<sirius_error, decltype(&sirius_error_destroy)>(error, sirius_error_destroy);
    CHECK(status == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    CHECK(std::string_view(sirius_error_message(error), sirius_error_message_size(error))
            .find("terminal") != std::string_view::npos);
  };
  refused([&](auto out, auto error) {
    return sirius_plan_project(collector.get(), columns, std::size(columns), out, error);
  });
  refused([&](auto out, auto error) {
    return sirius_plan_aggregate(collector.get(),
                                 SIRIUS_AGGREGATE_SINGLE,
                                 nullptr,
                                 0,
                                 measures,
                                 std::size(measures),
                                 out,
                                 error);
  });
  refused([&](auto out, auto error) {
    return sirius_plan_sort(collector.get(), order, std::size(order), out, error);
  });
  refused([&](auto out, auto error) {
    return sirius_plan_top_n(collector.get(), 1, order, std::size(order), out, error);
  });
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
                                 {"width", 5, SIRIUS_TYPE_FLOAT64, 1},
                                 {"type", 4, SIRIUS_TYPE_STRING, 1},
                                 {"brand", 5, SIRIUS_TYPE_STRING, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 4, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto id                = column(source.get(), 0);
  auto width             = column(source.get(), 1);
  auto type              = column(source.get(), 2);
  auto brand             = column(source.get(), 3);
  sirius_expression* out = nullptr;

  REQUIRE(sirius_expression_binary(width.get(), SIRIUS_BINARY_DIVIDE, width.get(), &out, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle ratio(out, sirius_expression_release);
  CHECK(sirius_expression_type(ratio.get()) == SIRIUS_TYPE_FLOAT64);
  CHECK(sirius_expression_nullable(ratio.get()) == 1);
  sirius_error* error = nullptr;
  CHECK(sirius_expression_binary(id.get(), SIRIUS_BINARY_DIVIDE, id.get(), &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  REQUIRE(error != nullptr);
  CHECK(std::string_view(sirius_error_message(error), sirius_error_message_size(error)) ==
        "Division operands are not Float64");
  sirius_error_destroy(error);
  CHECK(
    sirius_expression_binary(width.get(), SIRIUS_BINARY_DIVIDE + 1, width.get(), &out, nullptr) ==
    SIRIUS_INVALID_ARGUMENT);

  auto pattern = text("PROMO%");
  REQUIRE(call("like", {type.get(), pattern.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle promo(out, sirius_expression_release);
  CHECK(sirius_expression_type(promo.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(promo.get()) == 1);
  REQUIRE(call("like", {type.get(), text("").get()}, &out) == SIRIUS_SUCCESS);
  expression_handle empty(out, sirius_expression_release);
  REQUIRE(call("like", {brand.get(), pattern.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle branded(out, sirius_expression_release);
  CHECK(sirius_expression_nullable(branded.get()) == 0);
  // The match belongs to the node of its first argument.
  auto other                = scan(columns.get(), "other.parquet");
  sirius_plan_node* no_node = nullptr;
  CHECK(sirius_plan_filter(other.get(), promo.get(), &no_node, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(no_node == nullptr);
  CHECK(refused_call("like", {id.get(), pattern.get()}) == "Like input is not String");
  CHECK(refused_call("like", {type.get()}) == "Like takes 2 arguments");
  CHECK(refused_call("like", {type.get(), pattern.get(), pattern.get()}) ==
        "Like takes 2 arguments");
  CHECK(refused_call("like", {type.get(), type.get()}) ==
        "Like pattern is not a non-NULL String literal");
  CHECK(refused_call("like", {type.get(), literal(1).get()}) ==
        "Like pattern is not a non-NULL String literal");
  REQUIRE(sirius_expression_literal_null(SIRIUS_TYPE_STRING, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle no_pattern(out, sirius_expression_release);
  CHECK(refused_call("like", {type.get(), no_pattern.get()}) ==
        "Like pattern is not a non-NULL String literal");
  CHECK(call("like", {nullptr, pattern.get()}, &out) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(call("like", {type.get(), nullptr}, &out) == SIRIUS_INVALID_ARGUMENT);
  // The count is checked before any argument is read.
  CHECK(refused_call("like", {type.get(), pattern.get(), nullptr}) == "Like takes 2 arguments");
  CHECK(call("like", {type.get(), pattern.get()}, nullptr) == SIRIUS_INVALID_ARGUMENT);

  REQUIRE(sirius_expression_is_not_null(id.get(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle present(out, sirius_expression_release);
  CHECK(sirius_expression_type(present.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(present.get()) == 0);
  CHECK(sirius_expression_is_not_null(nullptr, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_is_not_null(id.get(), nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);

  REQUIRE(logical(SIRIUS_LOGICAL_AND, {promo.get(), present.get()}, &out) == SIRIUS_SUCCESS);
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
  REQUIRE(call("like", {comment.get(), text("%special%requests%").get()}, &out) == SIRIUS_SUCCESS);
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

  REQUIRE(logical(SIRIUS_LOGICAL_AND, {plain.get(), missing.get()}, &out) == SIRIUS_SUCCESS);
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

  REQUIRE(call("year", {ordered.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle order_year(out, sirius_expression_release);
  CHECK(sirius_expression_type(order_year.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(order_year.get()) == 1);
  REQUIRE(call("year", {shipped.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle ship_year(out, sirius_expression_release);
  CHECK(sirius_expression_nullable(ship_year.get()) == 0);

  CHECK(refused_call("year", {id.get()}) == "Year input is not Date32");
  CHECK(refused_call("year", {order_year.get()}) == "Year input is not Date32");
  CHECK(refused_call("year", {}) == "Year takes 1 argument");
  CHECK(refused_call("year", {ordered.get(), shipped.get()}) == "Year takes 1 argument");
  CHECK(call("year", {nullptr}, &out) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(call("year", {ordered.get()}, nullptr) == SIRIUS_INVALID_ARGUMENT);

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

TEST_CASE("C cast converts between the integers and Float64 and refuses any other pair",
          "[public_plan]")
{
  const sirius_field fields[] = {{"availqty", 8, SIRIUS_TYPE_INT32, 1},
                                 {"id", 2, SIRIUS_TYPE_INT64, 0},
                                 {"total", 5, SIRIUS_TYPE_FLOAT64, 1},
                                 {"name", 4, SIRIUS_TYPE_STRING, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 4, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto availqty          = column(source.get(), 0);
  auto id                = column(source.get(), 1);
  auto total             = column(source.get(), 2);
  auto name              = column(source.get(), 3);
  sirius_expression* out = nullptr;

  auto converted = [&](const sirius_expression* input, sirius_data_type type) {
    sirius_expression* result = nullptr;
    REQUIRE(sirius_expression_cast(input, type, &result, nullptr) == SIRIUS_SUCCESS);
    CHECK(sirius_expression_type(result) == type);
    CHECK(sirius_expression_nullable(result) == sirius_expression_nullable(input));
    return expression_handle(result, sirius_expression_release);
  };
  auto available = converted(availqty.get(), SIRIUS_TYPE_FLOAT64);
  auto wide      = converted(availqty.get(), SIRIUS_TYPE_INT64);
  auto real_id   = converted(id.get(), SIRIUS_TYPE_FLOAT64);
  auto whole     = converted(total.get(), SIRIUS_TYPE_INT64);
  auto narrow    = converted(total.get(), SIRIUS_TYPE_INT32);

  auto refused = [&](const sirius_expression* input, sirius_data_type type) {
    sirius_error* error = nullptr;
    CHECK(sirius_expression_cast(input, type, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string text(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return text;
  };
  CHECK(refused(total.get(), SIRIUS_TYPE_FLOAT64) == "No cast from Float64 to Float64");
  CHECK(refused(id.get(), SIRIUS_TYPE_INT64) == "No cast from Int64 to Int64");
  CHECK(refused(id.get(), SIRIUS_TYPE_STRING) == "No cast from Int64 to String");
  CHECK(refused(name.get(), SIRIUS_TYPE_INT64) == "No cast from String to Int64");
  CHECK(refused(id.get(), 2) == "Unsupported cast type");
  CHECK(refused(id.get(), UINT32_MAX) == "Unsupported cast type");
  CHECK(sirius_expression_cast(nullptr, SIRIUS_TYPE_FLOAT64, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_cast(availqty.get(), SIRIUS_TYPE_FLOAT64, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // A cast has the type it states as any other expression of that type: it compares with a
  // column of that type, and the description names the type.
  auto enough = compare(available.get(), total.get());
  auto same   = compare(wide.get(), whole.get());
  REQUIRE(logical(SIRIUS_LOGICAL_AND, {enough.get(), same.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle both(out, sirius_expression_release);
  auto described = plan(filter(source.get(), both.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e3 = $0\n"
                       "e2 = CAST(e3 AS Float64)\n"
                       "e4 = $2\n"
                       "e1 = e2 = e4\n"
                       "e6 = CAST(e3 AS Int64)\n"
                       "e7 = CAST(e4 AS Int64)\n"
                       "e5 = e6 = e7\n"
                       "e0 = e1 AND e5\n"
                       "Filter(e0)\n"));
  auto small = plan(filter(source.get(), compare(narrow.get(), availqty.get()).get()).get());
  CHECK(std::string_view(sirius_plan_describe(small.get()))
          .starts_with("e2 = $2\n"
                       "e1 = CAST(e2 AS Int32)\n"
                       "e3 = $0\n"
                       "e0 = e1 = e3\n"
                       "Filter(e0)\n"));
}

TEST_CASE("C substring states a String of a String and refuses other inputs and bounds",
          "[public_plan]")
{
  const sirius_field fields[] = {{"phone", 5, SIRIUS_TYPE_STRING, 1},
                                 {"name", 4, SIRIUS_TYPE_STRING, 0},
                                 {"id", 2, SIRIUS_TYPE_INT64, 0},
                                 {"width", 5, SIRIUS_TYPE_INT32, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 4, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto phone             = column(source.get(), 0);
  auto name              = column(source.get(), 1);
  auto id                = column(source.get(), 2);
  auto width             = column(source.get(), 3);
  auto one               = int32(1);
  auto two               = int32(2);
  sirius_expression* out = nullptr;

  REQUIRE(call("substring", {phone.get(), one.get(), two.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle country_code(out, sirius_expression_release);
  CHECK(sirius_expression_type(country_code.get()) == SIRIUS_TYPE_STRING);
  CHECK(sirius_expression_nullable(country_code.get()) == 1);
  // No character is a substring too.
  REQUIRE(call("substring", {name.get(), int32(3).get(), int32(0).get()}, &out) == SIRIUS_SUCCESS);
  expression_handle nothing(out, sirius_expression_release);
  CHECK(sirius_expression_type(nothing.get()) == SIRIUS_TYPE_STRING);
  CHECK(sirius_expression_nullable(nothing.get()) == 0);

  CHECK(refused_call("substring", {id.get(), one.get(), two.get()}) ==
        "Substring input is not String");
  CHECK(refused_call("substring", {phone.get(), int32(0).get(), two.get()}) ==
        "Substring start is less than 1");
  CHECK(refused_call("substring", {phone.get(), int32(-1).get(), two.get()}) ==
        "Substring start is less than 1");
  CHECK(refused_call("substring", {phone.get(), one.get(), int32(-1).get()}) ==
        "Substring length is less than 0");
  CHECK(refused_call("substring", {phone.get(), width.get(), two.get()}) ==
        "Substring start is not a non-NULL Int32 literal");
  CHECK(refused_call("substring", {phone.get(), one.get(), width.get()}) ==
        "Substring length is not a non-NULL Int32 literal");
  CHECK(refused_call("substring", {phone.get(), one.get(), literal(2).get()}) ==
        "Substring length is not a non-NULL Int32 literal");
  REQUIRE(sirius_expression_literal_null(SIRIUS_TYPE_INT32, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle no_bound(out, sirius_expression_release);
  CHECK(refused_call("substring", {phone.get(), no_bound.get(), two.get()}) ==
        "Substring start is not a non-NULL Int32 literal");
  CHECK(refused_call("substring", {phone.get(), literal(1).get(), two.get()}) ==
        "Substring start is not a non-NULL Int32 literal");
  CHECK(refused_call("substring", {phone.get(), one.get()}) == "Substring takes 3 arguments");
  CHECK(refused_call("substring", {phone.get(), one.get(), two.get(), two.get()}) ==
        "Substring takes 3 arguments");
  CHECK(call("substring", {nullptr, one.get(), two.get()}, &out) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(call("substring", {phone.get(), one.get(), two.get()}, nullptr) == SIRIUS_INVALID_ARGUMENT);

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

TEST_CASE("C calls match a builtin name exactly and refuse any other", "[public_plan]")
{
  const sirius_field fields[] = {{"ordered", 7, SIRIUS_TYPE_DATE32, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 1, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source                    = scan(columns.get());
  auto ordered                   = column(source.get(), 0);
  const sirius_expression* one[] = {ordered.get()};
  sirius_expression* out         = nullptr;

  // The name ends at its size, not at a NUL.
  REQUIRE(sirius_expression_call("yearly", 4, one, 1, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle order_year(out, sirius_expression_release);
  CHECK(sirius_expression_type(order_year.get()) == SIRIUS_TYPE_INT64);

  CHECK(refused_call("month", {ordered.get()}) == "Unknown function \"month\"");
  CHECK(refused_call("YEAR", {ordered.get()}) == "Unknown function \"YEAR\"");
  CHECK(refused_call("yea", {ordered.get()}) == "Unknown function \"yea\"");
  CHECK(refused_call(std::string_view("year\0", 5), {ordered.get()}) ==
        "Unknown function \"year\\x00\"");
  CHECK(refused_call("", {ordered.get()}) == "Unknown function \"\"");
  CHECK(sirius_expression_call(nullptr, 0, one, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(sirius_expression_call("year", 4, nullptr, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C literals state their type and are described with it", "[public_plan]")
{
  auto fields = schema();
  auto source = scan(fields.get());
  // A filter that compares a literal with itself defines the literal on its first line.
  auto described = [&](const expression_handle& literal) {
    auto same        = compare(literal.get(), literal.get());
    std::string text = sirius_plan_describe(plan(filter(source.get(), same.get()).get()).get());
    constexpr std::string_view rest = "\ne0 = e1 = e1\nFilter(e0)\n";
    auto const end                  = text.find(rest);
    REQUIRE(text.starts_with("e1 = "));
    REQUIRE(end != std::string::npos);
    return text.substr(5, end - 5);
  };

  auto five = int32(5);
  CHECK(sirius_expression_type(five.get()) == SIRIUS_TYPE_INT32);
  CHECK(sirius_expression_nullable(five.get()) == 0);
  CHECK(described(five) == "int32 5");
  CHECK(described(int32(INT32_MIN)) == "int32 -2147483648");
  // An Int64 is the one number that is described without its type.
  CHECK(described(literal(5)) == "5");

  auto fraction = float64(0.1234567);
  CHECK(sirius_expression_type(fraction.get()) == SIRIUS_TYPE_FLOAT64);
  CHECK(sirius_expression_nullable(fraction.get()) == 0);
  CHECK(described(fraction) == "float64 0.1234567");
  CHECK(described(float64(1.0)) == "float64 1");
  CHECK(described(float64(1.0 / 3.0)) == "float64 0.3333333333333333");
  CHECK(described(float64(1e300)) == "float64 1e+300");
  CHECK(described(float64(-0.0)) == "float64 -0");
  auto const infinity = std::numeric_limits<double>::infinity();
  CHECK(described(float64(infinity)) == "float64 inf");
  CHECK(described(float64(-infinity)) == "float64 -inf");
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(sirius_expression_type(float64(nan).get()) == SIRIUS_TYPE_FLOAT64);
  CHECK(described(float64(nan)) == "float64 nan");
  CHECK(described(float64(-nan)) == "float64 nan");

  auto day = date32(8766);
  CHECK(sirius_expression_type(day.get()) == SIRIUS_TYPE_DATE32);
  CHECK(sirius_expression_nullable(day.get()) == 0);
  CHECK(described(day) == "date32 '1994-01-01'");
  CHECK(described(date32(0)) == "date32 '1970-01-01'");
  CHECK(described(date32(-1)) == "date32 '1969-12-31'");
  CHECK(described(date32(11016)) == "date32 '2000-02-29'");
  CHECK(described(date32(-719528)) == "date32 '0000-01-01'");
  CHECK(described(date32(-719893)) == "date32 '-0001-01-01'");
  // A Date32 holds any int32 of days: its year does not fit in 16 bits.
  CHECK(described(date32(11248737)) == "date32 '32767-12-31'");
  CHECK(described(date32(11248738)) == "date32 '32768-01-01'");
  CHECK(described(date32(INT32_MAX)) == "date32 '5881580-07-11'");
  CHECK(described(date32(INT32_MIN)) == "date32 '-5877641-06-23'");

  for (auto [type, name] : std::initializer_list<std::pair<sirius_data_type, std::string_view>>{
         {SIRIUS_TYPE_BOOLEAN, "Boolean"},
         {SIRIUS_TYPE_INT32, "Int32"},
         {SIRIUS_TYPE_INT64, "Int64"},
         {SIRIUS_TYPE_FLOAT64, "Float64"},
         {SIRIUS_TYPE_STRING, "String"},
         {SIRIUS_TYPE_DATE32, "Date32"}}) {
    CAPTURE(name);
    auto none = null_of(type);
    CHECK(sirius_expression_type(none.get()) == type);
    CHECK(sirius_expression_nullable(none.get()) == 1);
    CHECK(described(none) == "NULL " + std::string(name));
  }
  for (sirius_data_type unknown : {0U, 2U, 8U, 17U, UINT32_MAX}) {
    CHECK(refusal([&](auto out, auto error) {
            return sirius_expression_literal_null(unknown, out, error);
          }) == "Unsupported literal type");
  }
  CHECK(sirius_expression_literal_int32(1, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_literal_float64(1.0, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_literal_date32(1, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_literal_null(SIRIUS_TYPE_INT64, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C AND and OR take two or more Boolean operands of one scope", "[public_plan]")
{
  const sirius_field fields[] = {{"id", 2, SIRIUS_TYPE_INT64, 1},
                                 {"open", 4, SIRIUS_TYPE_BOOLEAN, 0},
                                 {"late", 4, SIRIUS_TYPE_BOOLEAN, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source            = scan(columns.get());
  auto id                = column(source.get(), 0);
  auto open              = column(source.get(), 1);
  auto late              = column(source.get(), 2);
  auto small             = compare(id.get(), literal(10).get());
  sirius_expression* out = nullptr;

  REQUIRE(logical(SIRIUS_LOGICAL_OR, {open.get(), late.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle either(out, sirius_expression_release);
  CHECK(sirius_expression_type(either.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_nullable(either.get()) == 0);
  // One nullable operand makes the result nullable, wherever it stands.
  REQUIRE(logical(SIRIUS_LOGICAL_OR, {open.get(), small.get(), late.get()}, &out) ==
          SIRIUS_SUCCESS);
  expression_handle any(out, sirius_expression_release);
  CHECK(sirius_expression_nullable(any.get()) == 1);
  auto described = plan(filter(source.get(), any.get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e1 = $1\n"
                       "e3 = $0\n"
                       "e4 = 10\n"
                       "e2 = e3 = e4\n"
                       "e5 = $2\n"
                       "e0 = e1 OR e2 OR e5\n"
                       "Filter(e0)\n"));
  // A literal has no scope and joins the operands of any.
  REQUIRE(logical(SIRIUS_LOGICAL_AND, {truth().get(), open.get()}, &out) == SIRIUS_SUCCESS);
  expression_handle constant(out, sirius_expression_release);
  CHECK(filter(source.get(), constant.get()) != nullptr);

  auto refused = [](sirius_logical operation,
                    std::initializer_list<const sirius_expression*> operands) {
    return refusal([&](auto out, auto error) { return logical(operation, operands, out, error); });
  };
  CHECK(refused(SIRIUS_LOGICAL_AND, {}) == "Logical operation takes at least 2 operands");
  CHECK(refused(SIRIUS_LOGICAL_AND, {open.get()}) == "Logical operation takes at least 2 operands");
  CHECK(refused(SIRIUS_LOGICAL_OR, {open.get(), id.get()}) == "Logical operand is not Boolean");
  CHECK(refused(SIRIUS_LOGICAL_OR, {open.get(), late.get(), nullptr}) == "Operand is NULL");
  CHECK(refused(SIRIUS_LOGICAL_OR + 1, {open.get(), late.get()}) == "Unknown logical operation");
  auto other     = scan(columns.get(), "other.parquet");
  auto elsewhere = column(other.get(), 1);
  CHECK(refused(SIRIUS_LOGICAL_AND, {open.get(), late.get(), elsewhere.get()}) ==
        "Operands belong to different input scopes");
  CHECK(sirius_expression_logical(SIRIUS_LOGICAL_AND, nullptr, 2, &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(logical(SIRIUS_LOGICAL_AND, {open.get(), late.get()}, nullptr) == SIRIUS_INVALID_ARGUMENT);

  // A chain of two-operand nodes is one level deeper with each term, so the 256th term does
  // not fit. One node over the same 256 terms is one level deeper than a single term.
  std::vector<expression_handle> terms;
  std::vector<const sirius_expression*> operands;
  for (int64_t value = 0; value < 256; ++value) {
    terms.push_back(compare(id.get(), literal(value).get()));
    operands.push_back(terms.back().get());
  }
  std::vector<expression_handle> chain;
  const sirius_expression* deepest = operands[0];
  size_t chained                   = 1;
  for (; chained < operands.size(); ++chained) {
    if (logical(SIRIUS_LOGICAL_AND, {deepest, operands[chained]}, &out) != SIRIUS_SUCCESS) {
      break;
    }
    chain.emplace_back(out, sirius_expression_release);
    deepest = out;
  }
  CHECK(chained == 255);
  REQUIRE(sirius_expression_logical(
            SIRIUS_LOGICAL_AND, operands.data(), operands.size(), &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle all(out, sirius_expression_release);
  CHECK(filter(source.get(), all.get()) != nullptr);
  // The limit still counts the levels under a list, wherever the deepest operand stands.
  CHECK(refused(SIRIUS_LOGICAL_AND, {operands[0], operands[1], deepest}) ==
        "Expression depth exceeds 256");
}

TEST_CASE("C add, subtract and multiply take two Int64 or two Float64 operands", "[public_plan]")
{
  const sirius_field fields[] = {{"count", 5, SIRIUS_TYPE_INT64, 1},
                                 {"step", 4, SIRIUS_TYPE_INT64, 0},
                                 {"width", 5, SIRIUS_TYPE_FLOAT64, 0},
                                 {"height", 6, SIRIUS_TYPE_FLOAT64, 1},
                                 {"units", 5, SIRIUS_TYPE_INT32, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 5, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source = scan(columns.get());
  auto count  = column(source.get(), 0);
  auto step   = column(source.get(), 1);
  auto width  = column(source.get(), 2);
  auto height = column(source.get(), 3);
  auto units  = column(source.get(), 4);

  for (auto [operation, symbol] :
       std::initializer_list<std::pair<sirius_binary_operator, std::string_view>>{
         {SIRIUS_BINARY_ADD, "+"}, {SIRIUS_BINARY_SUBTRACT, "-"}, {SIRIUS_BINARY_MULTIPLY, "*"}}) {
    CAPTURE(symbol);
    auto whole = binary(count.get(), operation, step.get());
    CHECK(sirius_expression_type(whole.get()) == SIRIUS_TYPE_INT64);
    CHECK(sirius_expression_nullable(whole.get()) == 1);
    auto real = binary(width.get(), operation, width.get());
    CHECK(sirius_expression_type(real.get()) == SIRIUS_TYPE_FLOAT64);
    CHECK(sirius_expression_nullable(real.get()) == 0);
    CHECK(sirius_expression_nullable(binary(width.get(), operation, height.get()).get()) == 1);
    auto described = plan(filter(source.get(), compare(whole.get(), count.get()).get()).get());
    CHECK(std::string_view(sirius_plan_describe(described.get()))
            .starts_with("e2 = $0\n"
                         "e3 = $1\n"
                         "e1 = e2 " +
                         std::string(symbol) +
                         " e3\n"
                         "e0 = e1 = e2\n"
                         "Filter(e0)\n"));
  }

  auto refused = [](const sirius_expression* left,
                    sirius_binary_operator operation,
                    const sirius_expression* right) {
    return refusal([&](auto out, auto error) {
      return sirius_expression_binary(left, operation, right, out, error);
    });
  };
  // Operands are not coerced: an Int32 has no arithmetic, and two types do not mix.
  CHECK(refused(units.get(), SIRIUS_BINARY_ADD, units.get()) ==
        "Arithmetic operands are not Int64 or Float64");
  CHECK(refused(units.get(), SIRIUS_BINARY_ADD, count.get()) == "Arithmetic operand types differ");
  CHECK(refused(count.get(), SIRIUS_BINARY_MULTIPLY, width.get()) ==
        "Arithmetic operand types differ");
  CHECK(refused(count.get(), SIRIUS_BINARY_SUBTRACT, float64(1.0).get()) ==
        "Arithmetic operand types differ");
  CHECK(refused(count.get(), SIRIUS_BINARY_DIVIDE + 1, step.get()) == "Unknown binary operator");
  CHECK(refused(count.get(), SIRIUS_BINARY_ADD, nullptr) == "Operand is NULL");
  CHECK(refused(nullptr, SIRIUS_BINARY_ADD, count.get()) == "Operand is NULL");
  auto other = scan(columns.get(), "other.parquet");
  CHECK(refused(count.get(), SIRIUS_BINARY_ADD, column(other.get(), 1).get()) ==
        "Operands belong to different input scopes");
  CHECK(sirius_expression_binary(count.get(), SIRIUS_BINARY_ADD, step.get(), nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // A cast is the way of an Int32 into arithmetic.
  sirius_expression* out = nullptr;
  REQUIRE(sirius_expression_cast(units.get(), SIRIUS_TYPE_INT64, &out, nullptr) == SIRIUS_SUCCESS);
  expression_handle wide(out, sirius_expression_release);
  auto total = binary(wide.get(), SIRIUS_BINARY_ADD, literal(1).get());
  CHECK(sirius_expression_type(total.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(total.get()) == 0);
}

TEST_CASE("C CASE chooses among values of one type by Boolean conditions", "[public_plan]")
{
  const sirius_field fields[] = {{"id", 2, SIRIUS_TYPE_INT64, 1},
                                 {"open", 4, SIRIUS_TYPE_BOOLEAN, 0},
                                 {"late", 4, SIRIUS_TYPE_BOOLEAN, 1},
                                 {"name", 4, SIRIUS_TYPE_STRING, 0}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 4, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source = scan(columns.get());
  auto id     = column(source.get(), 0);
  auto open   = column(source.get(), 1);
  auto late   = column(source.get(), 2);
  auto name   = column(source.get(), 3);
  auto zero   = literal(0);
  auto one    = literal(1);
  auto two    = literal(2);
  auto chosen = [](std::initializer_list<sirius_case_branch> branches,
                   const sirius_expression* otherwise) {
    sirius_expression* out = nullptr;
    REQUIRE(sirius_expression_case(branches.begin(), branches.size(), otherwise, &out, nullptr) ==
            SIRIUS_SUCCESS);
    return expression_handle(out, sirius_expression_release);
  };

  // A condition that can be NULL does not make the result nullable: it only skips its branch.
  auto priority = chosen({{open.get(), two.get()}, {late.get(), one.get()}}, zero.get());
  CHECK(sirius_expression_type(priority.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(priority.get()) == 0);
  auto described = plan(filter(source.get(), compare(priority.get(), one.get()).get()).get());
  CHECK(std::string_view(sirius_plan_describe(described.get()))
          .starts_with("e2 = $1\n"
                       "e3 = 2\n"
                       "e4 = $2\n"
                       "e5 = 1\n"
                       "e6 = 0\n"
                       "e1 = CASE WHEN e2 THEN e3 WHEN e4 THEN e5 ELSE e6 END\n"
                       "e0 = e1 = e5\n"
                       "Filter(e0)\n"));
  // A nullable value makes the result nullable, in a branch or as otherwise.
  CHECK(sirius_expression_nullable(chosen({{open.get(), id.get()}}, zero.get()).get()) == 1);
  auto none    = null_of(SIRIUS_TYPE_INT64);
  auto partial = chosen({{open.get(), one.get()}}, none.get());
  CHECK(sirius_expression_type(partial.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(partial.get()) == 1);
  auto label = chosen({{open.get(), name.get()}}, text("none").get());
  CHECK(sirius_expression_type(label.get()) == SIRIUS_TYPE_STRING);
  // The choice belongs to the node of its columns, also when only otherwise has one.
  auto other                = scan(columns.get(), "other.parquet");
  auto positive             = compare(priority.get(), one.get());
  sirius_plan_node* no_node = nullptr;
  CHECK(sirius_plan_filter(other.get(), positive.get(), &no_node, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  auto fallback = chosen({{truth().get(), one.get()}}, id.get());
  CHECK(
    sirius_plan_filter(other.get(), compare(fallback.get(), one.get()).get(), &no_node, nullptr) ==
    SIRIUS_INVALID_ARGUMENT);
  CHECK(filter(source.get(), compare(fallback.get(), one.get()).get()) != nullptr);

  auto refused = [](std::initializer_list<sirius_case_branch> branches,
                    const sirius_expression* otherwise) {
    return refusal([&](auto out, auto error) {
      return sirius_expression_case(branches.begin(), branches.size(), otherwise, out, error);
    });
  };
  CHECK(refused({}, zero.get()) == "Case takes at least 1 branch");
  CHECK(refused({{id.get(), one.get()}}, zero.get()) == "Case condition is not Boolean");
  CHECK(refused({{open.get(), one.get()}}, name.get()) == "Case choices have different types");
  CHECK(refused({{open.get(), one.get()}, {late.get(), name.get()}}, zero.get()) ==
        "Case choices have different types");
  CHECK(refused({{nullptr, one.get()}}, zero.get()) == "Operand is NULL");
  CHECK(refused({{open.get(), nullptr}}, zero.get()) == "Operand is NULL");
  CHECK(refused({{open.get(), one.get()}}, nullptr) == "Operand is NULL");
  CHECK(refused({{open.get(), one.get()}, {column(other.get(), 1).get(), two.get()}}, zero.get()) ==
        "Operands belong to different input scopes");
  sirius_expression* out = nullptr;
  CHECK(sirius_expression_case(nullptr, 1, zero.get(), &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  const sirius_case_branch branch{open.get(), one.get()};
  CHECK(sirius_expression_case(&branch, 1, zero.get(), nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // The limit of 256 levels counts the levels under a condition, a value and otherwise alike.
  std::vector<expression_handle> sums;
  sums.push_back(binary(id.get(), SIRIUS_BINARY_ADD, one.get()));
  while (sums.size() < 255) {
    sums.push_back(binary(sums.back().get(), SIRIUS_BINARY_ADD, one.get()));
  }
  auto* fitting   = sums[253].get();
  auto* deepest   = sums[254].get();
  auto late_check = compare(fitting, one.get());
  CHECK(chosen({{open.get(), fitting}}, fitting) != nullptr);
  CHECK(refused({{open.get(), deepest}}, zero.get()) == "Expression depth exceeds 256");
  CHECK(refused({{open.get(), one.get()}}, deepest) == "Expression depth exceeds 256");
  CHECK(refused({{late_check.get(), one.get()}}, zero.get()) == "Expression depth exceeds 256");

  // The branches of one node do not add levels: 300 of them fit in one.
  std::vector<expression_handle> conditions;
  std::vector<sirius_case_branch> many;
  for (int64_t value = 0; value < 300; ++value) {
    conditions.push_back(compare(id.get(), literal(value).get()));
    many.push_back({conditions.back().get(), one.get()});
  }
  REQUIRE(sirius_expression_case(many.data(), many.size(), zero.get(), &out, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle wide(out, sirius_expression_release);
  CHECK(filter(source.get(), compare(wide.get(), one.get()).get()) != nullptr);
}

TEST_CASE("Plan types map to engine types without a Boolean fallback", "[public_plan]")
{
  using sirius::c_api::engine_type;
  CHECK(engine_type(SIRIUS_TYPE_BOOLEAN).id() == sirius::type_id::BOOLEAN);
  CHECK(engine_type(SIRIUS_TYPE_INT64).id() == sirius::type_id::BIGINT);
  CHECK_THROWS_AS(engine_type(0), sirius::not_implemented_exception);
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
  // The ids are Arrow's and leave gaps: a number between two types is no type.
  for (sirius_data_type unknown : {0U, 2U, 8U, 17U, UINT32_MAX}) {
    fields[0].type = unknown;
    CHECK(sirius_schema_create(fields, 1, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  }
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
  CHECK(predicate->expanded_nodes == std::numeric_limits<size_t>::max());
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

TEST_CASE("Float32 literals preserve their type, precision and special values", "[public_plan]")
{
  auto make = [](float value) {
    sirius_expression* result = nullptr;
    REQUIRE(sirius_expression_literal_float32(value, &result, nullptr) == SIRIUS_SUCCESS);
    return expression_handle(result, sirius_expression_release);
  };
  auto describe = [&](float value) {
    auto expression = make(value);
    auto predicate  = compare(expression.get(), expression.get());
    auto fields     = schema();
    auto source     = scan(fields.get());
    return std::string(
      sirius_plan_describe(plan(filter(source.get(), predicate.get()).get()).get()));
  };
  CHECK(describe(0.1f).starts_with("e1 = float32 0.1\n"));
  CHECK(describe(-0.0f).starts_with("e1 = float32 -0\n"));
  CHECK(describe(std::numeric_limits<float>::infinity()).starts_with("e1 = float32 inf\n"));
  CHECK(describe(std::numeric_limits<float>::quiet_NaN()).starts_with("e1 = float32 nan\n"));
  auto smallest = make(std::numeric_limits<float>::denorm_min());
  CHECK(std::get<float>(smallest->value) == std::numeric_limits<float>::denorm_min());
  CHECK(sirius_expression_type(smallest.get()) == SIRIUS_TYPE_FLOAT32);
  CHECK(sirius_expression_nullable(smallest.get()) == 0);
  CHECK(sirius_expression_literal_float32(1.0f, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("Every distinct Boolean and numeric pair casts with its declared type", "[public_plan]")
{
  const sirius_field fields[] = {{"b", 1, SIRIUS_TYPE_BOOLEAN, 1},
                                 {"i", 1, SIRIUS_TYPE_INT32, 1},
                                 {"l", 1, SIRIUS_TYPE_INT64, 1},
                                 {"f", 1, SIRIUS_TYPE_FLOAT32, 1},
                                 {"d", 1, SIRIUS_TYPE_FLOAT64, 1}};
  sirius_schema* raw          = nullptr;
  REQUIRE(sirius_schema_create(fields, 5, &raw, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw, sirius_schema_release);
  auto source                          = scan(columns.get());
  const sirius::type_id engine_types[] = {sirius::type_id::BOOLEAN,
                                          sirius::type_id::INTEGER,
                                          sirius::type_id::BIGINT,
                                          sirius::type_id::FLOAT,
                                          sirius::type_id::DOUBLE};
  const char* formats[]                = {"b", "i", "l", "f", "g"};
  for (size_t from = 0; from < 5; ++from) {
    auto input = column(source.get(), from);
    CHECK(sirius::c_api::engine_type(fields[from].type).id() == engine_types[from]);
    CHECK(std::string_view(sirius::c_api::arrow_format(fields[from].type)) == formats[from]);
    for (size_t to = 0; to < 5; ++to) {
      CAPTURE(from, to);
      sirius_expression* raw_cast = nullptr;
      const auto status = sirius_expression_cast(input.get(), fields[to].type, &raw_cast, nullptr);
      if (from == to) {
        CHECK(status == SIRIUS_INVALID_ARGUMENT);
        CHECK(raw_cast == nullptr);
        continue;
      }
      REQUIRE(status == SIRIUS_SUCCESS);
      expression_handle converted(raw_cast, sirius_expression_release);
      CHECK(converted->type == fields[to].type);
      CHECK(converted->nullable);
      CHECK(converted->scope.get() == source.get());
    }
  }
}

TEST_CASE("C project nodes over a file scan name their columns and keep to their input",
          "[public_plan][plan]")
{
  auto fields                             = schema();
  auto leaf                               = scan(fields.get());
  auto id                                 = column(leaf.get(), 0);
  auto active                             = column(leaf.get(), 1);
  auto yes                                = truth();
  auto next                               = binary(id.get(), SIRIUS_BINARY_ADD, literal(1).get());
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
        "└─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"next\": Int64?, \"active\": Boolean, \"yes\": Boolean\n");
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

TEST_CASE("C aggregates over a file scan give their keys and measures as columns",
          "[public_plan][plan]")
{
  const sirius_field fields[] = {{"flag", 4, SIRIUS_TYPE_STRING, 1},
                                 {"price", 5, SIRIUS_TYPE_FLOAT64, 0},
                                 {"units", 5, SIRIUS_TYPE_INT64, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 3, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw_schema, sirius_schema_release);
  auto leaf             = scan(columns.get());
  sirius_plan_node* out = nullptr;
  auto aggregate        = [&](std::vector<size_t> keys, std::vector<sirius_measure> measures) {
    REQUIRE(sirius_plan_aggregate(leaf.get(),
                                  SIRIUS_AGGREGATE_SINGLE,
                                  keys.data(),
                                  keys.size(),
                                  measures.data(),
                                  measures.size(),
                                  &out,
                                  nullptr) == SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  const sirius_measure average = {SIRIUS_AGGREGATE_AVG, 1, "avg", 3};
  const sirius_measure rows    = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "rows", 4};
  const sirius_measure sold    = {SIRIUS_AGGREGATE_COUNT, 2, "sold", 4};
  const sirius_measure most    = {SIRIUS_AGGREGATE_MAX, 2, "most", 4};

  // A count is never NULL; an average and a maximum of no value are, whatever their column
  // declares.
  auto grouped = aggregate({0}, {average, rows, sold, most});
  CHECK(sirius_plan_node_get_kind(grouped.get()) == SIRIUS_NODE_AGGREGATE);
  CHECK(sirius_plan_node_input(grouped.get()) == leaf.get());
  CHECK(columns_of(grouped.get()) ==
        "flag String?, avg Float64?, rows Int64, sold Int64, most Int64?");
  CHECK(std::string(sirius_plan_describe(plan(grouped.get()).get())) ==
        "Aggregate single keys=[flag] measures=[avg := avg(price), rows := count(*), "
        "sold := count(units), most := max(units)]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"flag\": String?, \"avg\": Float64?, \"rows\": Int64, \"sold\": Int64, \"most\": "
        "Int64?\n");
  // Measures without a key are one row, and keys without a measure are the distinct keys.
  CHECK(columns_of(aggregate({}, {rows}).get()) == "rows Int64");
  CHECK(columns_of(aggregate({2, 0}, {}).get()) == "units Int64?, flag String?");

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
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_FINAL + 1, {0}, {rows}) == "Unknown aggregate phase");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {}) ==
        "Expected at least one key or measure");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {3}, {rows}) == "Key column is out of range");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {0, 0}, {rows}) == "Duplicate key column");
  // A sum and an average read a number. A count of values reads any type, and an average of
  // an Int64 is a Float64.
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {{SIRIUS_AGGREGATE_SUM, 0, "s", 1}}) ==
        "Sum column is not a number");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {}, {{SIRIUS_AGGREGATE_AVG, 0, "a", 1}}) ==
        "Average column is not a number");
  CHECK(columns_of(aggregate({}, {{SIRIUS_AGGREGATE_COUNT, 0, "c", 1}}).get()) == "c Int64");
  CHECK(columns_of(aggregate({}, {{SIRIUS_AGGREGATE_AVG, 2, "a", 1}}).get()) == "a Float64?");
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

TEST_CASE("C measures state their type over every input type and refuse an undefined pair",
          "[public_plan][plan]")
{
  const sirius_field fields[] = {{"b", 1, SIRIUS_TYPE_BOOLEAN, 0},
                                 {"i", 1, SIRIUS_TYPE_INT32, 0},
                                 {"l", 1, SIRIUS_TYPE_INT64, 0},
                                 {"d", 1, SIRIUS_TYPE_FLOAT64, 0},
                                 {"s", 1, SIRIUS_TYPE_STRING, 0},
                                 {"t", 1, SIRIUS_TYPE_DATE32, 0},
                                 {"f", 1, SIRIUS_TYPE_FLOAT32, 0}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 7, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  schema_handle columns(raw_schema, sirius_schema_release);
  auto leaf = scan(columns.get());
  // The type of a measure over the input column, a `?` after a nullable one, or why the
  // measure is refused.
  auto measured = [&](sirius_aggregate_function function, size_t column) {
    const sirius_measure measure = {function, column, "m", 1};
    sirius_plan_node* out        = nullptr;
    sirius_error* error          = nullptr;
    auto status                  = sirius_plan_aggregate(
      leaf.get(), SIRIUS_AGGREGATE_SINGLE, nullptr, 0, &measure, 1, &out, &error);
    node_handle node(out, sirius_plan_node_release);
    if (status == SIRIUS_SUCCESS) { return columns_of(node.get()).substr(2); }
    CHECK(status == SIRIUS_INVALID_ARGUMENT);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  // Over a Boolean, an Int32, an Int64, a Float64, a String, a Date32 and a Float32, in that
  // order.
  auto over_each_type = [&](sirius_aggregate_function function) {
    std::string text;
    for (size_t column = 0; column < 7; ++column) {
      text += (column ? ", " : "") + measured(function, column);
    }
    return text;
  };
  CHECK(over_each_type(SIRIUS_AGGREGATE_COUNT) ==
        "Int64, Int64, Int64, Int64, Int64, Int64, Int64");
  CHECK(over_each_type(SIRIUS_AGGREGATE_MIN) ==
        "Boolean?, Int32?, Int64?, Float64?, String?, Date32?, Float32?");
  CHECK(over_each_type(SIRIUS_AGGREGATE_MAX) ==
        "Boolean?, Int32?, Int64?, Float64?, String?, Date32?, Float32?");
  CHECK(over_each_type(SIRIUS_AGGREGATE_SUM) ==
        "Sum column is not a number, Int64?, Int64?, Float64?, Sum column is not a number, "
        "Sum column is not a number, Float64?");
  CHECK(over_each_type(SIRIUS_AGGREGATE_AVG) ==
        "Average column is not a number, Float64?, Float64?, Float64?, "
        "Average column is not a number, Average column is not a number, Float64?");
  // A count of rows reads no column, so its column is not checked.
  CHECK(over_each_type(SIRIUS_AGGREGATE_COUNT_STAR) ==
        "Int64, Int64, Int64, Int64, Int64, Int64, Int64");
  CHECK(measured(SIRIUS_AGGREGATE_COUNT_STAR, 7) == "Int64");
  CHECK(measured(SIRIUS_AGGREGATE_COUNT, 7) == "Measure column is out of range");
}

TEST_CASE("C sort nodes over a file scan keep the schema and print their keys",
          "[public_plan][plan]")
{
  auto fields                  = schema();
  auto leaf                    = scan(fields.get());
  const sirius_sort_key keys[] = {{1, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_FIRST},
                                  {0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
  sirius_plan_node* out        = nullptr;
  REQUIRE(sirius_plan_sort(leaf.get(), keys, 2, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle sorted(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(sorted.get()) == SIRIUS_NODE_SORT);
  CHECK(sirius_plan_node_input(sorted.get()) == leaf.get());
  CHECK(sirius_plan_node_schema(sorted.get()) == fields.get());
  CHECK(std::string(sirius_plan_describe(plan(sorted.get()).get())) ==
        "Sort [active desc nulls first, id asc]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"id\": Int64?, \"active\": Boolean\n");
  // A sort is an input as any other: a filter over it reads its columns.
  auto kept = filter(sorted.get(), compare(column(sorted.get(), 0).get(), literal(10).get()).get());
  CHECK(std::string(sirius_plan_describe(plan(kept.get()).get())) ==
        "e1 = $0\n"
        "e2 = 10\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ Sort [active desc nulls first, id asc]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"id\": Int64?, \"active\": Boolean\n");

  auto refusal = [&](const sirius_plan_node* input, const sirius_sort_key* items, size_t count) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_sort(input, items, count, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  const sirius_sort_key twice[]     = {{0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST},
                                       {0, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_LAST}};
  const sirius_sort_key outside[]   = {{2, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
  const sirius_sort_key direction[] = {{0, 2, SIRIUS_NULLS_LAST}};
  const sirius_sort_key placement[] = {{0, SIRIUS_SORT_ASCENDING, 2}};
  CHECK(refusal(leaf.get(), keys, 0) == "Expected at least one sort key");
  CHECK(refusal(leaf.get(), nullptr, 2) == "Expected at least one sort key");
  CHECK(refusal(leaf.get(), twice, 2) == "Duplicate sort key column");
  CHECK(refusal(leaf.get(), outside, 1) == "Sort key column is out of range");
  CHECK(refusal(leaf.get(), direction, 1) == "Unknown sort direction");
  CHECK(refusal(leaf.get(), placement, 1) == "Unknown NULL order");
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
  auto join        = [&](const sirius_plan_node* right,
                  sirius_join_type type,
                  sirius_join_build_side build_side,
                  sirius_error** error = nullptr) {
    sirius_plan_node* out = nullptr;
    auto status =
      sirius_plan_hash_join(orders.get(), right, type, build_side, &key, &key, 1, &out, error);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  auto message = [](sirius_error* error) {
    REQUIRE(error != nullptr);
    std::string text(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return text;
  };

  // Left's columns, then right's: a semi or an anti join keeps one input, and an outer join
  // makes the other input's columns nullable. The build side changes neither a column nor
  // which input is the left and which the right.
  const sirius_join_build_side sides[] = {
    SIRIUS_JOIN_BUILD_AUTO, SIRIUS_JOIN_BUILD_LEFT, SIRIUS_JOIN_BUILD_RIGHT};
  const std::pair<sirius_join_type, const char*> expected[] = {
    {SIRIUS_JOIN_INNER, "o_key Int64, o_status String, l_key Int64?, l_price Float64"},
    {SIRIUS_JOIN_LEFT_SEMI, "o_key Int64, o_status String"},
    {SIRIUS_JOIN_LEFT, "o_key Int64, o_status String, l_key Int64?, l_price Float64?"},
    {SIRIUS_JOIN_RIGHT_SEMI, "l_key Int64?, l_price Float64"},
    {SIRIUS_JOIN_RIGHT_ANTI, "l_key Int64?, l_price Float64"},
    {SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI, "o_key Int64, o_status String"},
    {SIRIUS_JOIN_RIGHT, "o_key Int64?, o_status String?, l_key Int64?, l_price Float64"}};
  for (const auto& [type, columns] : expected) {
    for (auto build_side : sides) {
      CAPTURE(type, build_side);
      auto [status, joined] = join(lines.get(), type, build_side);
      REQUIRE(status == SIRIUS_SUCCESS);
      CHECK(sirius_plan_node_get_kind(joined.get()) == SIRIUS_NODE_HASH_JOIN);
      CHECK(sirius_plan_node_input(joined.get()) == orders.get());
      CHECK(sirius_plan_node_right_input(joined.get()) == lines.get());
      CHECK(sirius_plan_node_join_build_side(joined.get()) == build_side);
      CHECK(columns_of(joined.get()) == columns);
    }
  }

  // A description shows the build side.
  auto built_left  = join(lines.get(), SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_LEFT).second;
  auto built_right = join(lines.get(), SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_RIGHT).second;
  auto unstated    = join(lines.get(), SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_AUTO).second;
  CHECK(
    std::string(sirius_plan_describe(plan(built_left.get()).get())) ==
    "HashJoin inner [o_key] = [l_key] build=left\n"
    "├─ ParquetScan(path=\"orders.parquet\")\n"
    "└─ ParquetScan(path=\"lineitem.parquet\")\n"
    "Output: \"o_key\": Int64, \"o_status\": String, \"l_key\": Int64?, \"l_price\": Float64\n");
  CHECK(
    std::string(sirius_plan_describe(plan(built_right.get()).get())) ==
    "HashJoin inner [o_key] = [l_key] build=right\n"
    "├─ ParquetScan(path=\"orders.parquet\")\n"
    "└─ ParquetScan(path=\"lineitem.parquet\")\n"
    "Output: \"o_key\": Int64, \"o_status\": String, \"l_key\": Int64?, \"l_price\": Float64\n");
  CHECK(
    std::string(sirius_plan_describe(plan(unstated.get()).get())) ==
    "HashJoin inner [o_key] = [l_key] build=auto\n"
    "├─ ParquetScan(path=\"orders.parquet\")\n"
    "└─ ParquetScan(path=\"lineitem.parquet\")\n"
    "Output: \"o_key\": Int64, \"o_status\": String, \"l_key\": Int64?, \"l_price\": Float64\n");

  // A build side is one of the three, keys pair up by position and type, and a name is in the
  // output one time.
  sirius_error* error   = nullptr;
  sirius_plan_node* out = nullptr;
  const size_t beyond = 2, text_key = 1;
  CHECK(join(lines.get(), SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_RIGHT + 1, &error).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Unknown join build side");
  CHECK(join(lines.get(), SIRIUS_JOIN_RIGHT + 1, SIRIUS_JOIN_BUILD_AUTO, &error).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Unknown join type");
  auto keyed = [&](const size_t* left_key, const size_t* right_key, size_t count) {
    return sirius_plan_hash_join(orders.get(),
                                 lines.get(),
                                 SIRIUS_JOIN_INNER,
                                 SIRIUS_JOIN_BUILD_RIGHT,
                                 left_key,
                                 right_key,
                                 count,
                                 &out,
                                 &error);
  };
  CHECK(keyed(&key, &key, 0) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Expected at least one pair of join keys");
  CHECK(keyed(&key, &beyond, 1) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Join key column is out of range");
  CHECK(keyed(&text_key, &text_key, 1) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Join key types differ");
  CHECK(join(orders.get(), SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_RIGHT, &error).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Duplicate output column name");
  CHECK(join(orders.get(), SIRIUS_JOIN_LEFT_SEMI, SIRIUS_JOIN_BUILD_RIGHT).first == SIRIUS_SUCCESS);
  CHECK(join(nullptr, SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_RIGHT, &error).first ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message(error) == "Join input is NULL");
  CHECK(out == nullptr);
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
  auto pair_up          = [&](sirius_join_build_side build_side) {
    REQUIRE(sirius_plan_nested_loop_join(orders.get(), lines.get(), build_side, &out, nullptr) ==
            SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto pairs = pair_up(SIRIUS_JOIN_BUILD_RIGHT);
  CHECK(sirius_plan_node_get_kind(pairs.get()) == SIRIUS_NODE_NESTED_LOOP_JOIN);
  CHECK(sirius_plan_node_input(pairs.get()) == orders.get());
  // Each input's columns as that input declares them.
  CHECK(columns_of(pairs.get()) == "o_key Int64, o_status String, l_key Int64?, l_price Float64");
  // The right input is the second whatever the build side, and the join gives the stated side.
  auto built_left = pair_up(SIRIUS_JOIN_BUILD_LEFT);
  auto unstated   = pair_up(SIRIUS_JOIN_BUILD_AUTO);
  for (auto* joined : {pairs.get(), built_left.get(), unstated.get()}) {
    CHECK(sirius_plan_node_input(joined) == orders.get());
    CHECK(sirius_plan_node_right_input(joined) == lines.get());
  }
  CHECK(sirius_plan_node_join_build_side(pairs.get()) == SIRIUS_JOIN_BUILD_RIGHT);
  CHECK(sirius_plan_node_join_build_side(built_left.get()) == SIRIUS_JOIN_BUILD_LEFT);
  CHECK(sirius_plan_node_join_build_side(unstated.get()) == SIRIUS_JOIN_BUILD_AUTO);
  CHECK(columns_of(built_left.get()) == columns_of(pairs.get()));
  CHECK(std::string(sirius_plan_describe(plan(built_left.get()).get()))
          .starts_with("NestedLoopJoin inner build=left\n"));
  CHECK(std::string(sirius_plan_describe(plan(unstated.get()).get()))
          .starts_with("NestedLoopJoin inner build=auto\n"));

  // The condition is a filter over the pairs. A filter has an input and no right input, and a
  // scan has neither. A node that is not a join states no build side.
  auto matched =
    filter(pairs.get(), compare(column(pairs.get(), 0).get(), column(pairs.get(), 2).get()).get());
  CHECK(sirius_plan_node_input(matched.get()) == pairs.get());
  CHECK(sirius_plan_node_right_input(matched.get()) == nullptr);
  CHECK(sirius_plan_node_join_build_side(matched.get()) == SIRIUS_JOIN_BUILD_AUTO);
  CHECK(sirius_plan_node_input(orders.get()) == nullptr);
  CHECK(sirius_plan_node_right_input(orders.get()) == nullptr);
  CHECK(sirius_plan_node_join_build_side(orders.get()) == SIRIUS_JOIN_BUILD_AUTO);
  CHECK(sirius_plan_node_right_input(nullptr) == nullptr);
  CHECK(sirius_plan_node_join_build_side(nullptr) == SIRIUS_JOIN_BUILD_AUTO);
  CHECK(
    std::string(sirius_plan_describe(plan(matched.get()).get())) ==
    "e1 = $0\n"
    "e2 = $2\n"
    "e0 = e1 = e2\n"
    "Filter(e0)\n"
    "└─ NestedLoopJoin inner build=right\n"
    "   ├─ ParquetScan(path=\"orders.parquet\")\n"
    "   └─ ParquetScan(path=\"lineitem.parquet\")\n"
    "Output: \"o_key\": Int64, \"o_status\": String, \"l_key\": Int64?, \"l_price\": Float64\n");

  // A build side that is none of the three, a column name on both inputs, and no input.
  auto refusal = [&](const sirius_plan_node* left,
                     const sirius_plan_node* right,
                     sirius_join_build_side build_side) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_nested_loop_join(left, right, build_side, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    REQUIRE(error != nullptr);
    std::string message(sirius_error_message(error), sirius_error_message_size(error));
    sirius_error_destroy(error);
    return message;
  };
  CHECK(refusal(orders.get(), lines.get(), SIRIUS_JOIN_BUILD_RIGHT + 1) ==
        "Unknown join build side");
  CHECK(refusal(orders.get(), orders.get(), SIRIUS_JOIN_BUILD_RIGHT) ==
        "Duplicate output column name");
  CHECK(refusal(nullptr, lines.get(), SIRIUS_JOIN_BUILD_RIGHT) == "Join input is NULL");
  CHECK(refusal(orders.get(), nullptr, SIRIUS_JOIN_BUILD_RIGHT) == "Join input is NULL");
  CHECK(sirius_plan_nested_loop_join(
          orders.get(), lines.get(), SIRIUS_JOIN_BUILD_RIGHT, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C split scans check their splits and print the scan line", "[public_plan][plan]")
{
  auto strings               = schema_of({{"RainToday", 9, SIRIUS_TYPE_STRING, 1}});
  char first[]               = "part-0.parquet";
  sirius_scan_split splits[] = {{first, sizeof(first) - 1, 0, 100},
                                {first, sizeof(first) - 1, 100, 50},
                                {"part-1.parquet", 14, 4096, 1}};
  auto scan_of               = [&](const sirius_scan_split* items, size_t count) {
    sirius_plan_node* out = nullptr;
    auto status =
      sirius_plan_scan_parquet_splits("FILES", 5, items, count, strings.get(), &out, nullptr);
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  auto [status, node] = scan_of(splits, 3);
  REQUIRE(status == SIRIUS_SUCCESS);
  CHECK(sirius_plan_node_get_kind(node.get()) == SIRIUS_NODE_PARQUET_SPLIT_SCAN);
  CHECK(sirius_plan_node_input(node.get()) == nullptr);
  CHECK(sirius_plan_node_schema(node.get()) == strings.get());
  CHECK(std::string(sirius_plan_describe(plan(node.get()).get())) ==
        "Scan FILES [RainToday]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?\n");

  // Strings compare with each other, and with nothing else.
  auto reference         = column(node.get(), 0);
  auto equal             = compare(reference.get(), text("Yes").get());
  sirius_expression* out = nullptr;
  CHECK(sirius_expression_type(equal.get()) == SIRIUS_TYPE_BOOLEAN);
  CHECK(sirius_expression_compare(
          reference.get(), SIRIUS_COMPARISON_EQUAL, literal(1).get(), &out, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);

  // No split, a range without a byte or past the last offset, two ranges of one file that
  // share a byte, a file that is not local, and no table name.
  CHECK(scan_of(splits, 0).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(scan_of(nullptr, 1).first == SIRIUS_INVALID_ARGUMENT);
  sirius_scan_split empty[]       = {{"a.parquet", 9, 0, 0}};
  sirius_scan_split overflowing[] = {{"a.parquet", 9, UINT64_MAX, 1}};
  sirius_scan_split overlapping[] = {{"a.parquet", 9, 0, 10}, {"a.parquet", 9, 9, 10}};
  sirius_scan_split remote[]      = {{"s3://bucket/a.parquet", 21, 0, 10}};
  CHECK(scan_of(empty, 1).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(scan_of(overflowing, 1).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(scan_of(overlapping, 2).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(scan_of(remote, 1).first == SIRIUS_INVALID_ARGUMENT);
  sirius_plan_node* unnamed = nullptr;
  CHECK(sirius_plan_scan_parquet_splits("", 0, splits, 3, strings.get(), &unnamed, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_scan_parquet_splits("FILES", 5, splits, 3, nullptr, &unnamed, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(unnamed == nullptr);
}

TEST_CASE(
  "C count measures count the values of a projected column, and a NULL literal states "
  "its type",
  "[public_plan][plan]")
{
  auto columns = schema_of({{"order", 5, SIRIUS_TYPE_INT64, 1},
                            {"supplier", 8, SIRIUS_TYPE_INT64, 0},
                            {"price", 5, SIRIUS_TYPE_FLOAT64, 1},
                            {"late", 4, SIRIUS_TYPE_BOOLEAN, 0},
                            {"name", 4, SIRIUS_TYPE_STRING, 1}});
  auto leaf    = split_scan("lines", columns.get());

  // A NULL has no scope and is nullable, and so is the CASE that chooses it.
  sirius_expression* raw = nullptr;
  REQUIRE(sirius_expression_literal_null(SIRIUS_TYPE_INT64, &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle none(raw, sirius_expression_release);
  CHECK(sirius_expression_type(none.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(none.get()) == 1);
  auto supplier                      = column(leaf.get(), 1);
  auto late                          = column(leaf.get(), 3);
  const sirius_case_branch when_late = {late.get(), supplier.get()};
  REQUIRE(sirius_expression_case(&when_late, 1, none.get(), &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle late_supplier(raw, sirius_expression_release);
  CHECK(sirius_expression_type(late_supplier.get()) == SIRIUS_TYPE_INT64);
  CHECK(sirius_expression_nullable(supplier.get()) == 0);
  CHECK(sirius_expression_nullable(late_supplier.get()) == 1);
  auto order                              = column(leaf.get(), 0);
  auto price                              = column(leaf.get(), 2);
  const sirius_named_expression outputs[] = {{order.get(), "order", 5},
                                             {late_supplier.get(), "late_supplier", 13},
                                             {price.get(), "price", 5}};
  sirius_plan_node* out                   = nullptr;
  REQUIRE(sirius_plan_project(leaf.get(), outputs, 3, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle projected(out, sirius_plan_node_release);

  // A count is an Int64 that is never NULL, whatever it counts.
  const size_t key                = 0;
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_COUNT, 1, "late_lines", 10},
                                     {SIRIUS_AGGREGATE_COUNT, 2, "prices", 6}};
  REQUIRE(sirius_plan_aggregate(
            projected.get(), SIRIUS_AGGREGATE_SINGLE, &key, 1, measures, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle counted(out, sirius_plan_node_release);
  CHECK(columns_of(counted.get()) == "order Int64?, late_lines Int64, prices Int64");
  CHECK(std::string(sirius_plan_describe(plan(counted.get()).get())) ==
        "e0 = $0\n"
        "e2 = $3\n"
        "e3 = $1\n"
        "e4 = NULL Int64\n"
        "e1 = CASE WHEN e2 THEN e3 ELSE e4 END\n"
        "e5 = $2\n"
        "Aggregate single keys=[order] measures=[late_lines := count(late_supplier), "
        "prices := count(price)]\n"
        "└─ Project [order := e0, late_supplier := e1, price := e5]\n"
        "   └─ Scan lines [order, supplier, price, late, name]  shards=explicit_splits\n"
        "Output: \"order\": Int64?, \"late_lines\": Int64, \"prices\": Int64\n");

  // A count takes a column of any type, and none that the input has not.
  const sirius_measure of_name = {SIRIUS_AGGREGATE_COUNT, 4, "names", 5};
  REQUIRE(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_SINGLE, nullptr, 0, &of_name, 1, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle named(out, sirius_plan_node_release);
  CHECK(columns_of(named.get()) == "names Int64");
  auto refusal = [&](size_t counted_column) {
    const sirius_measure measure = {SIRIUS_AGGREGATE_COUNT, counted_column, "m", 1};
    sirius_error* error          = nullptr;
    CHECK(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_SINGLE, nullptr, 0, &measure, 1, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    return message_of(error);
  };
  CHECK(refusal(5) == "Measure column is out of range");

  // A NULL has one of the types a column has.
  for (sirius_data_type type : {0U, 2U, 8U, 17U, UINT32_MAX}) {
    sirius_error* error = nullptr;
    CHECK(sirius_expression_literal_null(type, &raw, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(raw == nullptr);
    CHECK(message_of(error) == "Unsupported literal type");
  }
  CHECK(sirius_expression_literal_null(SIRIUS_TYPE_STRING, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  // A CASE does not coerce a NULL of another type.
  REQUIRE(sirius_expression_literal_null(SIRIUS_TYPE_FLOAT64, &raw, nullptr) == SIRIUS_SUCCESS);
  expression_handle no_price(raw, sirius_expression_release);
  CHECK(sirius_expression_case(&when_late, 1, no_price.get(), &raw, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C one-phase aggregates give final values, and an Int32 is a key and a measure",
          "[public_plan][plan]")
{
  auto columns = schema_of({{"flag", 4, SIRIUS_TYPE_STRING, 1},
                            {"price", 5, SIRIUS_TYPE_FLOAT64, 1},
                            {"priority", 8, SIRIUS_TYPE_INT32, 1}});
  CHECK(std::string(sirius_plan_describe(plan(scan(columns.get()).get()).get())) ==
        "ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"flag\": String?, \"price\": Float64?, \"priority\": Int32?\n");
  const sirius_field unknown = {"x", 1, 8, 1};
  sirius_schema* raw_schema  = nullptr;
  CHECK(sirius_schema_create(&unknown, 1, &raw_schema, nullptr) == SIRIUS_INVALID_ARGUMENT);
  auto leaf = split_scan("orders", columns.get());

  // An average is its one final column.
  const size_t keys[]             = {0, 2};
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_AVG, 1, "avg_price", 9},
                                     {SIRIUS_AGGREGATE_COUNT_STAR, 99, "rows", 4},
                                     {SIRIUS_AGGREGATE_SUM, 1, "total", 5}};
  sirius_plan_node* out           = nullptr;
  REQUIRE(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_SINGLE, keys, 2, measures, 3, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle single(out, sirius_plan_node_release);
  CHECK(columns_of(single.get()) ==
        "flag String?, priority Int32?, avg_price Float64?, rows Int64, total Float64?");
  CHECK(std::string(sirius_plan_describe(plan(single.get()).get())) ==
        "Aggregate single keys=[flag, priority] measures=[avg_price := avg(price), "
        "rows := count(*), total := sum(price)]\n"
        "└─ Scan orders [flag, price, priority]  shards=explicit_splits\n"
        "Output: \"flag\": String?, \"priority\": Int32?, \"avg_price\": Float64?, "
        "\"rows\": Int64, \"total\": Float64?\n");

  // The sum of an Int32 is an Int64, its minimum and its maximum are Int32, and its average is
  // a Float64.
  const sirius_measure of_priority[] = {{SIRIUS_AGGREGATE_SUM, 2, "sum", 3},
                                        {SIRIUS_AGGREGATE_MIN, 2, "min", 3},
                                        {SIRIUS_AGGREGATE_MAX, 2, "max", 3},
                                        {SIRIUS_AGGREGATE_AVG, 2, "avg", 3}};
  REQUIRE(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_SINGLE, nullptr, 0, of_priority, 4, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle measured(out, sirius_plan_node_release);
  CHECK(columns_of(measured.get()) == "sum Int64?, min Int32?, max Int32?, avg Float64?");

  // No sum or average of a String, and no phase that is not stated.
  auto refusal = [&](sirius_aggregate_phase phase, sirius_measure measure) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_aggregate(leaf.get(), phase, nullptr, 0, &measure, 1, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    return message_of(error);
  };
  CHECK(refusal(SIRIUS_AGGREGATE_SINGLE, {SIRIUS_AGGREGATE_SUM, 0, "m", 1}) ==
        "Sum column is not a number");
  CHECK(refusal(SIRIUS_AGGREGATE_SINGLE, {SIRIUS_AGGREGATE_AVG, 0, "a", 1}) ==
        "Average column is not a number");
  CHECK(refusal(0, measures[1]) == "Unknown aggregate phase");

  // An Int32 compares with an Int32, and takes no arithmetic.
  auto seven = int32(-7);
  CHECK(sirius_expression_type(seven.get()) == SIRIUS_TYPE_INT32);
  CHECK(sirius_expression_nullable(seven.get()) == 0);
  auto priority = column(leaf.get(), 2);
  CHECK(std::string(sirius_plan_describe(
          plan(filter(leaf.get(), compare(priority.get(), seven.get()).get()).get()).get())) ==
        "e1 = $2\n"
        "e2 = int32 -7\n"
        "e0 = e1 = e2\n"
        "Filter(e0)\n"
        "└─ Scan orders [flag, price, priority]  shards=explicit_splits\n"
        "Output: \"flag\": String?, \"price\": Float64?, \"priority\": Int32?\n");
  sirius_expression* raw = nullptr;
  CHECK(sirius_expression_compare(
          priority.get(), SIRIUS_COMPARISON_EQUAL, literal(-7).get(), &raw, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_expression_binary(priority.get(), SIRIUS_BINARY_ADD, seven.get(), &raw, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(raw == nullptr);
  CHECK(sirius_expression_literal_int32(0, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C hash joins over split scans print their type and keep the columns it states",
          "[public_plan][plan]")
{
  auto orders = split_scan("orders",
                           schema_of({{"o_orderkey", 10, SIRIUS_TYPE_INT64, 1},
                                      {"o_orderpriority", 15, SIRIUS_TYPE_STRING, 1}})
                             .get());
  auto lines  = split_scan(
    "lineitem",
    schema_of({{"l_orderkey", 10, SIRIUS_TYPE_INT64, 1}, {"l_shipmode", 10, SIRIUS_TYPE_STRING, 1}})
      .get());
  auto counts = split_scan(
    "line_counts",
    schema_of({{"l_orderkey", 10, SIRIUS_TYPE_INT64, 0}, {"lines", 5, SIRIUS_TYPE_INT64, 0}})
      .get());
  const size_t key = 0;
  auto join        = [&](const sirius_plan_node* left,
                  const sirius_plan_node* right,
                  sirius_join_type type,
                  sirius_error** error = nullptr) {
    sirius_plan_node* out = nullptr;
    auto status =
      sirius_plan_hash_join(left, right, type, SIRIUS_JOIN_BUILD_RIGHT, &key, &key, 1, &out, error);
    CHECK((status == SIRIUS_SUCCESS) == (out != nullptr));
    return std::pair{status, node_handle(out, sirius_plan_node_release)};
  };
  auto described = [](const node_handle& node) {
    return std::string(sirius_plan_describe(plan(node.get()).get()));
  };
  const std::string order_lines =
    "├─ Scan orders [o_orderkey, o_orderpriority]  "
    "shards=explicit_splits\n"
    "└─ Scan lineitem [l_orderkey, l_shipmode]  "
    "shards=explicit_splits\n";
  const std::string order_counts =
    "├─ Scan orders [o_orderkey, o_orderpriority]  "
    "shards=explicit_splits\n"
    "└─ Scan line_counts [l_orderkey, lines]  "
    "shards=explicit_splits\n";

  auto inner = join(orders.get(), lines.get(), SIRIUS_JOIN_INNER).second;
  REQUIRE(inner != nullptr);
  CHECK(columns_of(inner.get()) ==
        "o_orderkey Int64?, o_orderpriority String?, l_orderkey Int64?, l_shipmode String?");
  CHECK(described(inner) == "HashJoin inner [o_orderkey] = [l_orderkey] build=right\n" +
                              order_lines +
                              "Output: \"o_orderkey\": Int64?, \"o_orderpriority\": String?, "
                              "\"l_orderkey\": Int64?, \"l_shipmode\": String?\n");

  // The orders that have a line: left's columns, as left declares them, so right's names may
  // be left's.
  auto semi = join(orders.get(), lines.get(), SIRIUS_JOIN_LEFT_SEMI).second;
  REQUIRE(semi != nullptr);
  CHECK(sirius_plan_node_get_kind(semi.get()) == SIRIUS_NODE_HASH_JOIN);
  CHECK(sirius_plan_node_input(semi.get()) == orders.get());
  CHECK(sirius_plan_node_right_input(semi.get()) == lines.get());
  CHECK(columns_of(semi.get()) == "o_orderkey Int64?, o_orderpriority String?");
  CHECK(described(semi) == "HashJoin left_semi [o_orderkey] = [l_orderkey] build=right\n" +
                             order_lines +
                             "Output: \"o_orderkey\": Int64?, \"o_orderpriority\": String?\n");
  CHECK(join(orders.get(), orders.get(), SIRIUS_JOIN_INNER).first == SIRIUS_INVALID_ARGUMENT);
  CHECK(join(orders.get(), orders.get(), SIRIUS_JOIN_LEFT_SEMI).first == SIRIUS_SUCCESS);

  // Every order, with the count of its lines or a NULL: right's columns are nullable in the
  // output, whatever right declares.
  auto outer = join(orders.get(), counts.get(), SIRIUS_JOIN_LEFT).second;
  REQUIRE(outer != nullptr);
  CHECK(columns_of(outer.get()) ==
        "o_orderkey Int64?, o_orderpriority String?, l_orderkey Int64?, lines Int64?");
  CHECK(columns_of(counts.get()) == "l_orderkey Int64, lines Int64");
  CHECK(described(outer) == "HashJoin left [o_orderkey] = [l_orderkey] build=right\n" +
                              order_counts +
                              "Output: \"o_orderkey\": Int64?, \"o_orderpriority\": String?, "
                              "\"l_orderkey\": Int64?, \"lines\": Int64?\n");
  CHECK(join(orders.get(), orders.get(), SIRIUS_JOIN_LEFT).first == SIRIUS_INVALID_ARGUMENT);

  // The line counts of the orders there are, and of the orders there are not: right's columns,
  // as right declares them, so left's names may be right's.
  for (const auto& [type, name] : {std::pair{SIRIUS_JOIN_RIGHT_SEMI, "right_semi"},
                                   std::pair{SIRIUS_JOIN_RIGHT_ANTI, "right_anti"}}) {
    auto right = join(orders.get(), counts.get(), type).second;
    REQUIRE(right != nullptr);
    CHECK(sirius_plan_node_input(right.get()) == orders.get());
    CHECK(sirius_plan_node_right_input(right.get()) == counts.get());
    CHECK(columns_of(right.get()) == "l_orderkey Int64, lines Int64");
    CHECK(described(right) == std::string("HashJoin ") + name +
                                " [o_orderkey] = [l_orderkey] build=right\n" + order_counts +
                                "Output: \"l_orderkey\": Int64, \"lines\": Int64\n");
    CHECK(join(orders.get(), orders.get(), type).first == SIRIUS_SUCCESS);
  }

  // The orders whose key is NOT IN the lines': left's columns, as left declares them.
  auto anti = join(orders.get(), lines.get(), SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI).second;
  REQUIRE(anti != nullptr);
  CHECK(sirius_plan_node_input(anti.get()) == orders.get());
  CHECK(sirius_plan_node_right_input(anti.get()) == lines.get());
  CHECK(columns_of(anti.get()) == "o_orderkey Int64?, o_orderpriority String?");
  CHECK(described(anti) ==
        "HashJoin null_aware_left_anti [o_orderkey] = [l_orderkey] build=right\n" + order_lines +
          "Output: \"o_orderkey\": Int64?, \"o_orderpriority\": String?\n");
  CHECK(join(orders.get(), orders.get(), SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI).first == SIRIUS_SUCCESS);
  // It has one key: NOT IN over a row of keys is not stated.
  {
    const size_t both[]   = {0, 1};
    sirius_plan_node* out = nullptr;
    sirius_error* error   = nullptr;
    CHECK(sirius_plan_hash_join(orders.get(),
                                lines.get(),
                                SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI,
                                SIRIUS_JOIN_BUILD_RIGHT,
                                both,
                                both,
                                2,
                                &out,
                                &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    CHECK(message_of(error) == "A null-aware left anti join has one key");
  }

  // Every order, with the count of its lines or a NULL, where the counts are the left input:
  // left's columns are nullable in the output, whatever left declares, and right's stay as
  // right declares them.
  auto right_join = join(counts.get(), orders.get(), SIRIUS_JOIN_RIGHT).second;
  REQUIRE(right_join != nullptr);
  CHECK(sirius_plan_node_input(right_join.get()) == counts.get());
  CHECK(sirius_plan_node_right_input(right_join.get()) == orders.get());
  CHECK(columns_of(right_join.get()) ==
        "l_orderkey Int64?, lines Int64?, o_orderkey Int64?, o_orderpriority String?");
  CHECK(described(right_join) ==
        "HashJoin right [l_orderkey] = [o_orderkey] build=right\n"
        "├─ Scan line_counts [l_orderkey, lines]  shards=explicit_splits\n"
        "└─ Scan orders [o_orderkey, o_orderpriority]  shards=explicit_splits\n"
        "Output: \"l_orderkey\": Int64?, \"lines\": Int64?, \"o_orderkey\": Int64?, "
        "\"o_orderpriority\": String?\n");
  CHECK(columns_of(join(orders.get(), counts.get(), SIRIUS_JOIN_RIGHT).second.get()) ==
        "o_orderkey Int64?, o_orderpriority String?, l_orderkey Int64, lines Int64");
  CHECK(join(orders.get(), orders.get(), SIRIUS_JOIN_RIGHT).first == SIRIUS_INVALID_ARGUMENT);

  for (sirius_join_type unknown : {0u, SIRIUS_JOIN_RIGHT + 1u}) {
    sirius_error* error = nullptr;
    CHECK(join(orders.get(), lines.get(), unknown, &error).first == SIRIUS_INVALID_ARGUMENT);
    CHECK(message_of(error) == "Unknown join type");
  }
}

TEST_CASE(
  "C nested-loop joins over split scans pair their inputs, and a filter over one is its "
  "condition",
  "[public_plan][plan]")
{
  auto sums = split_scan(
    "sums",
    schema_of({{"ps_partkey", 10, SIRIUS_TYPE_INT64, 1}, {"value", 5, SIRIUS_TYPE_FLOAT64, 1}})
      .get());
  auto total = split_scan("total", schema_of({{"total", 5, SIRIUS_TYPE_FLOAT64, 0}}).get());

  // Every pair of a sum and the total: left's columns, then right's, as each input declares
  // them.
  sirius_plan_node* out = nullptr;
  REQUIRE(sirius_plan_nested_loop_join(
            sums.get(), total.get(), SIRIUS_JOIN_BUILD_RIGHT, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle pairs(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(pairs.get()) == SIRIUS_NODE_NESTED_LOOP_JOIN);
  CHECK(sirius_plan_node_input(pairs.get()) == sums.get());
  CHECK(sirius_plan_node_right_input(pairs.get()) == total.get());
  CHECK(columns_of(pairs.get()) == "ps_partkey Int64?, value Float64?, total Float64");
  CHECK(std::string(sirius_plan_describe(plan(pairs.get()).get())) ==
        "NestedLoopJoin inner build=right\n"
        "├─ Scan sums [ps_partkey, value]  shards=explicit_splits\n"
        "└─ Scan total [total]  shards=explicit_splits\n"
        "Output: \"ps_partkey\": Int64?, \"value\": Float64?, \"total\": Float64\n");

  // The sums above the total: the join's condition is a filter over it, whose predicate reads
  // a column of each input.
  auto value                   = column(pairs.get(), 1);
  auto limit                   = column(pairs.get(), 2);
  sirius_expression* raw_above = nullptr;
  REQUIRE(sirius_expression_compare(
            value.get(), SIRIUS_COMPARISON_GREATER, limit.get(), &raw_above, nullptr) ==
          SIRIUS_SUCCESS);
  expression_handle above(raw_above, sirius_expression_release);
  auto kept = filter(pairs.get(), above.get());
  CHECK(sirius_plan_node_schema(kept.get()) == sirius_plan_node_schema(pairs.get()));
  CHECK(std::string(sirius_plan_describe(plan(kept.get()).get())) ==
        "e1 = $1\n"
        "e2 = $2\n"
        "e0 = e1 > e2\n"
        "Filter(e0)\n"
        "└─ NestedLoopJoin inner build=right\n"
        "   ├─ Scan sums [ps_partkey, value]  shards=explicit_splits\n"
        "   └─ Scan total [total]  shards=explicit_splits\n"
        "Output: \"ps_partkey\": Int64?, \"value\": Float64?, \"total\": Float64\n");
  // A column of one input is not a column of the pairs.
  auto of_left  = column(sums.get(), 1);
  auto of_right = column(total.get(), 0);
  CHECK(sirius_expression_compare(
          of_left.get(), SIRIUS_COMPARISON_GREATER, of_right.get(), &raw_above, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);

  // A terminal as either input.
  REQUIRE(sirius_plan_output(total.get(), "result", 6, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle result(out, sirius_plan_node_release);
  for (auto [left, right] :
       {std::pair{sums.get(), result.get()}, std::pair{result.get(), sums.get()}}) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_nested_loop_join(left, right, SIRIUS_JOIN_BUILD_RIGHT, &out, &error) ==
          SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    CHECK(message_of(error) == "A terminal node cannot be an input");
  }
}

TEST_CASE("C exchange sinks and sources state the contract of their edge", "[public_plan][plan]")
{
  sirius_plan_node* out = nullptr;
  // Reads the node a factory wrote to `out`; a call's status is its only argument, so the
  // factory has returned by then.
  auto owned = [&out](sirius_status status) {
    REQUIRE(status == SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto described = [](const node_handle& node) {
    return std::string(sirius_plan_describe(plan(node.get()).get()));
  };
  auto weather     = schema_of({{"RainToday", 9, SIRIUS_TYPE_STRING, 1}});
  auto leaf        = split_scan("weather", weather.get());
  const size_t key = 0;

  // The rows of the scan, sent by four sinks to the two partitions their key hashes to.
  const sirius_port hashed = {1, SIRIUS_PARTITION_HASH, SIRIUS_HASH_MURMUR3, &key, 1, 2, 4};
  auto sent                = owned(sirius_plan_exchange_sink(leaf.get(), &hashed, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(sent.get()) == SIRIUS_NODE_EXCHANGE_SINK);
  CHECK(sirius_plan_node_input(sent.get()) == leaf.get());
  CHECK(sirius_plan_node_schema(sent.get()) == weather.get());
  auto sending = plan(sent.get());
  CHECK(sirius_plan_root(sending.get()) == sent.get());
  CHECK(std::string(sirius_plan_describe(sending.get())) ==
        "ExchangeSink edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4\n"
        "└─ Scan weather [RainToday]  shards=explicit_splits\n"
        "Output: \"RainToday\": String?\n");

  // The second of those partitions, counted, and sent by two sinks to one partition.
  auto arrived = owned(sirius_plan_exchange_source(weather.get(), &hashed, 1, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(arrived.get()) == SIRIUS_NODE_EXCHANGE_SOURCE);
  CHECK(sirius_plan_node_input(arrived.get()) == nullptr);
  CHECK(sirius_plan_node_schema(arrived.get()) == weather.get());
  const sirius_measure count = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "cnt", 3};
  auto counted               = owned(sirius_plan_aggregate(
    arrived.get(), SIRIUS_AGGREGATE_SINGLE, &key, 1, &count, 1, &out, nullptr));
  const sirius_port single   = {2, SIRIUS_PARTITION_SINGLE, 0, nullptr, 0, 1, 2};
  auto merged = owned(sirius_plan_exchange_sink(counted.get(), &single, &out, nullptr));
  CHECK(sirius_plan_node_schema(merged.get()) == sirius_plan_node_schema(counted.get()));
  CHECK(described(merged) ==
        "ExchangeSink edge=2 single partitions=1 senders=2\n"
        "└─ Aggregate single keys=[RainToday] measures=[cnt := count(*)]\n"
        "   └─ ExchangeSource edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4 "
        "partition=1\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");

  // That partition, given as the result.
  auto* counts  = sirius_plan_node_schema(counted.get());
  auto gathered = owned(sirius_plan_exchange_source(counts, &single, 0, &out, nullptr));
  auto result   = owned(sirius_plan_output(gathered.get(), "result", 6, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(result.get()) == SIRIUS_NODE_OUTPUT);
  CHECK(sirius_plan_node_input(result.get()) == gathered.get());
  CHECK(sirius_plan_node_schema(result.get()) == counts);
  CHECK(described(result) ==
        "Output(name=\"result\")\n"
        "└─ ExchangeSource edge=2 single partitions=1 senders=2 partition=0\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");

  // A broadcast gives each of its partitions every row, and the keys of a hash are printed in
  // their order.
  const sirius_port broadcast = {7, SIRIUS_PARTITION_BROADCAST, 0, nullptr, 0, 3, 1};
  auto copies = owned(sirius_plan_exchange_source(counts, &broadcast, 2, &out, nullptr));
  CHECK(described(copies) ==
        "ExchangeSource edge=7 broadcast partitions=3 senders=1 partition=2\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");
  const size_t both[]       = {1, 0};
  const sirius_port by_both = {8, SIRIUS_PARTITION_HASH, SIRIUS_HASH_MURMUR3, both, 2, 4, 4};
  auto spread = owned(sirius_plan_exchange_source(counts, &by_both, 3, &out, nullptr));
  CHECK(described(spread) ==
        "ExchangeSource edge=8 hash=murmur3 keys=[cnt, RainToday] partitions=4 senders=4 "
        "partition=3\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64\n");
  // A port copies its keys.
  size_t moving              = 0;
  const sirius_port borrowed = {9, SIRIUS_PARTITION_HASH, SIRIUS_HASH_MURMUR3, &moving, 1, 2, 1};
  auto copied = owned(sirius_plan_exchange_sink(counted.get(), &borrowed, &out, nullptr));
  moving      = 1;
  CHECK(described(copied).starts_with(
    "ExchangeSink edge=9 hash=murmur3 keys=[RainToday] partitions=2 senders=1\n"));

  // The plan keeps its nodes after every other reference is gone.
  sent.reset();
  leaf.reset();
  weather.reset();
  auto* retained_sink = sirius_plan_root(sending.get());
  CHECK(sirius_plan_node_get_kind(retained_sink) == SIRIUS_NODE_EXCHANGE_SINK);
  auto* retained_scan = sirius_plan_node_input(retained_sink);
  CHECK(sirius_plan_node_get_kind(retained_scan) == SIRIUS_NODE_PARQUET_SPLIT_SCAN);
  CHECK(columns_of(retained_scan) == "RainToday String?");

  // A sink and a source refuse the same ports: a scheme that is none of the three, a hash
  // without a function, with an unknown one, without a key, or on a column that does not cross
  // the edge or crosses it twice, a key or a function of another scheme, no partition, a single
  // scheme of two, and no sender.
  const size_t outside                                = 2;
  const size_t twice[]                                = {0, 0};
  const auto hash                                     = SIRIUS_PARTITION_HASH;
  const auto murmur3                                  = SIRIUS_HASH_MURMUR3;
  const std::pair<sirius_port, const char*> refused[] = {
    {{3, 0, 0, nullptr, 0, 1, 1}, "Unknown partition scheme"},
    {{3, SIRIUS_PARTITION_BROADCAST + 1, 0, nullptr, 0, 1, 1}, "Unknown partition scheme"},
    {{3, hash, 0, &key, 1, 2, 1}, "A hash port states its hash function"},
    {{3, hash, murmur3 + 1, &key, 1, 2, 1}, "Unknown hash function"},
    {{3, hash, murmur3, nullptr, 1, 2, 1}, "A hash port needs a key"},
    {{3, hash, murmur3, &key, 0, 2, 1}, "A hash port needs a key"},
    {{3, hash, murmur3, &outside, 1, 2, 1}, "Key column is out of range"},
    {{3, hash, murmur3, twice, 2, 2, 1}, "Duplicate key column"},
    {{3, SIRIUS_PARTITION_SINGLE, 0, &key, 1, 1, 1}, "Only a hash port takes keys"},
    {{3, SIRIUS_PARTITION_BROADCAST, 0, &key, 1, 2, 1}, "Only a hash port takes keys"},
    {{3, SIRIUS_PARTITION_SINGLE, murmur3, nullptr, 0, 1, 1},
     "Only a hash port takes a hash function"},
    {{3, SIRIUS_PARTITION_BROADCAST, murmur3, nullptr, 0, 2, 1},
     "Only a hash port takes a hash function"},
    {{3, hash, murmur3, &key, 1, 0, 1}, "A port has at least one partition"},
    {{3, SIRIUS_PARTITION_BROADCAST, 0, nullptr, 0, 0, 1}, "A port has at least one partition"},
    {{3, SIRIUS_PARTITION_SINGLE, 0, nullptr, 0, 2, 1}, "A single port has one partition"},
    {{3, hash, murmur3, &key, 1, 2, 0}, "A port has at least one sender"},
    {{3, SIRIUS_PARTITION_SINGLE, 0, nullptr, 0, 1, 0}, "A port has at least one sender"}};
  for (const auto& [port, message] : refused) {
    CAPTURE(message);
    sirius_error* error = nullptr;
    CHECK(sirius_plan_exchange_sink(counted.get(), &port, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    CHECK(message_of(error) == message);
    CHECK(sirius_plan_exchange_source(counts, &port, 0, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    CHECK(message_of(error) == message);
  }
  // A source receives one of the partitions of its edge.
  sirius_error* error = nullptr;
  CHECK(sirius_plan_exchange_source(counts, &by_both, 4, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Partition is out of range");
  CHECK(sirius_plan_exchange_source(counts, &single, 1, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Partition is out of range");

  CHECK(sirius_plan_exchange_sink(nullptr, &single, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Sink input or port is NULL");
  CHECK(sirius_plan_exchange_sink(counted.get(), nullptr, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Sink input or port is NULL");
  CHECK(sirius_plan_exchange_sink(counted.get(), &single, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_exchange_source(nullptr, &single, 0, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Source schema or port is NULL");
  CHECK(sirius_plan_exchange_source(counts, nullptr, 0, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Source schema or port is NULL");
  CHECK(sirius_plan_exchange_source(counts, &single, 0, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_output(nullptr, "result", 6, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Output input is NULL");
  CHECK(sirius_plan_output(gathered.get(), "", 0, &out, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_output(gathered.get(), "\xff", 1, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Output name is not UTF-8");
  CHECK(sirius_plan_output(gathered.get(), "result", 6, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
}

TEST_CASE("C partial and final aggregates over a file scan give each phase its columns",
          "[public_plan][plan]")
{
  auto columns          = schema_of({{"flag", 4, SIRIUS_TYPE_STRING, 1},
                                     {"price", 5, SIRIUS_TYPE_FLOAT64, 0},
                                     {"units", 5, SIRIUS_TYPE_INT64, 1}});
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
    return message_of(error);
  };
  const sirius_measure average = {SIRIUS_AGGREGATE_AVG, 1, "avg", 3};
  const sirius_measure rows    = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "rows", 4};
  const sirius_measure sold    = {SIRIUS_AGGREGATE_COUNT, 2, "sold", 4};
  const sirius_measure most    = {SIRIUS_AGGREGATE_MAX, 2, "most", 4};

  // The state of an average is its sum and its count, and any other state is one column.
  auto partial = aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0}, {average, rows, sold, most});
  CHECK(sirius_plan_node_get_kind(partial.get()) == SIRIUS_NODE_AGGREGATE);
  CHECK(sirius_plan_node_input(partial.get()) == leaf.get());
  CHECK(columns_of(partial.get()) ==
        "flag String?, avg Float64?, avg[count] Int64, rows Int64, sold Int64, most Int64?");
  const sirius_measure merged_average = {SIRIUS_AGGREGATE_AVG, 1, "avg", 3};
  const sirius_measure merged_rows    = {SIRIUS_AGGREGATE_COUNT_STAR, 3, "rows", 4};
  const sirius_measure merged_sold    = {SIRIUS_AGGREGATE_COUNT, 4, "sold", 4};
  const sirius_measure merged_most    = {SIRIUS_AGGREGATE_MAX, 5, "most", 4};
  // The final phase reads each state at its first column, and gives the columns of one phase.
  auto final_rows = aggregate(partial.get(),
                              SIRIUS_AGGREGATE_FINAL,
                              {0},
                              {merged_average, merged_rows, merged_sold, merged_most});
  CHECK(sirius_plan_node_input(final_rows.get()) == partial.get());
  CHECK(columns_of(final_rows.get()) ==
        "flag String?, avg Float64?, rows Int64, sold Int64, most Int64?");
  CHECK(std::string(sirius_plan_describe(plan(final_rows.get()).get())) ==
        "Aggregate final keys=[flag] measures=[avg := avg(avg), rows := count(*), "
        "sold := count(sold), most := max(most)]\n"
        "└─ Aggregate partial keys=[flag] measures=[avg := avg(price), rows := count(*), "
        "sold := count(units), most := max(units)]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"flag\": String?, \"avg\": Float64?, \"rows\": Int64, \"sold\": Int64, "
        "\"most\": Int64?\n");
  auto single = aggregate(leaf.get(), SIRIUS_AGGREGATE_SINGLE, {0}, {average, rows, sold, most});
  CHECK(columns_of(single.get()) == columns_of(final_rows.get()));

  // Keys and no measure are the distinct keys in every phase: the keys are the state, and a
  // final aggregate without a measure merges the rows of an input without states on all its
  // columns.
  auto distinct = aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {2, 0}, {});
  CHECK(columns_of(distinct.get()) == "units Int64?, flag String?");
  auto merged_keys = aggregate(distinct.get(), SIRIUS_AGGREGATE_FINAL, {0, 1}, {});
  CHECK(columns_of(merged_keys.get()) == "units Int64?, flag String?");
  CHECK(std::string(sirius_plan_describe(plan(merged_keys.get()).get())) ==
        "Aggregate final keys=[units, flag] measures=[]\n"
        "└─ Aggregate partial keys=[units, flag] measures=[]\n"
        "   └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"units\": Int64?, \"flag\": String?\n");
  CHECK(columns_of(aggregate(leaf.get(), SIRIUS_AGGREGATE_FINAL, {0, 1, 2}, {}).get()) ==
        "flag String?, price Float64, units Int64?");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_FINAL, {0, 1}, {}) ==
        "A final aggregate keeps the key columns of its input in order");

  // A final aggregate reads states: a scan has none, and neither has a filter over a partial
  // aggregate.
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_FINAL, {0}, {rows}) ==
        "Final aggregate input has no states");
  auto kept = filter(partial.get(), truth().get());
  CHECK(refusal(kept.get(), SIRIUS_AGGREGATE_FINAL, {0}, {merged_average}) ==
        "Final aggregate input has no states");
  // Its keys are the key columns of its input, in their order.
  auto by_both = aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {0, 2}, {rows});
  const sirius_measure rows_of_both = {SIRIUS_AGGREGATE_COUNT_STAR, 2, "rows", 4};
  CHECK(
    columns_of(aggregate(by_both.get(), SIRIUS_AGGREGATE_FINAL, {0, 1}, {rows_of_both}).get()) ==
    "flag String?, units Int64?, rows Int64");
  for (const auto& keys :
       std::initializer_list<std::vector<size_t>>{{1, 0}, {0}, {}, {0, 2}, {0, 1, 2}}) {
    CHECK(refusal(by_both.get(), SIRIUS_AGGREGATE_FINAL, keys, {rows_of_both}) ==
          "A final aggregate keeps the key columns of its input in order");
  }
  // Its measures are the states of its input, in their order, each read at its first column.
  CHECK(refusal(
          partial.get(), SIRIUS_AGGREGATE_FINAL, {0}, {merged_average, merged_rows, merged_sold}) ==
        "A final aggregate has one measure per state of its input");
  CHECK(refusal(partial.get(), SIRIUS_AGGREGATE_FINAL, {0}, {}) ==
        "A final aggregate has one measure per state of its input");
  CHECK(refusal(partial.get(),
                SIRIUS_AGGREGATE_FINAL,
                {0},
                {merged_average, merged_sold, merged_rows, merged_most}) ==
        "A final measure differs from the state of its input");
  CHECK(refusal(partial.get(),
                SIRIUS_AGGREGATE_FINAL,
                {0},
                {{SIRIUS_AGGREGATE_SUM, 1, "avg", 3}, merged_rows, merged_sold, merged_most}) ==
        "A final measure differs from the state of its input");
  CHECK(refusal(partial.get(),
                SIRIUS_AGGREGATE_FINAL,
                {0},
                {{SIRIUS_AGGREGATE_AVG, 2, "avg", 3}, merged_rows, merged_sold, merged_most}) ==
        "A final measure reads the first column of its state");
  CHECK(refusal(partial.get(),
                SIRIUS_AGGREGATE_FINAL,
                {0},
                {merged_average, rows, merged_sold, merged_most}) ==
        "A final measure reads the first column of its state");

  // A partial measure reads its input as a one-phase measure does. The state of an average of
  // an Int64 is an Int64 sum and a count, and the count has a name of its own.
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {{SIRIUS_AGGREGATE_SUM, 0, "s", 1}}) ==
        "Sum column is not a number");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {{SIRIUS_AGGREGATE_AVG, 0, "a", 1}}) ==
        "Average column is not a number");
  CHECK(columns_of(
          aggregate(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {{SIRIUS_AGGREGATE_AVG, 2, "a", 1}})
            .get()) == "a Int64?, a[count] Int64");
  CHECK(refusal(leaf.get(),
                SIRIUS_AGGREGATE_PARTIAL,
                {},
                {average, {SIRIUS_AGGREGATE_COUNT_STAR, 0, "avg[count]", 10}}) ==
        "Duplicate output column name");
  CHECK(refusal(leaf.get(), SIRIUS_AGGREGATE_PARTIAL, {}, {}) ==
        "Expected at least one key or measure");
}

TEST_CASE("C min and max measures have their column's type, and their state is one column",
          "[public_plan][plan]")
{
  auto columns = schema_of({{"part", 4, SIRIUS_TYPE_INT64, 1},
                            {"cost", 4, SIRIUS_TYPE_FLOAT64, 0},
                            {"size", 4, SIRIUS_TYPE_INT32, 1}});
  auto leaf    = split_scan("partsupp", columns.get());

  // A group without a value has none, whatever its column declares.
  const size_t key                = 0;
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_MIN, 1, "least", 5},
                                     {SIRIUS_AGGREGATE_MAX, 0, "last", 4}};
  sirius_plan_node* out           = nullptr;
  REQUIRE(sirius_plan_aggregate(
            leaf.get(), SIRIUS_AGGREGATE_PARTIAL, &key, 1, measures, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle partial(out, sirius_plan_node_release);
  CHECK(columns_of(partial.get()) == "part Int64?, least Float64?, last Int64?");

  // The final phase takes the least of the least values and the greatest of the greatest.
  const sirius_measure merged[] = {{SIRIUS_AGGREGATE_MIN, 1, "least", 5},
                                   {SIRIUS_AGGREGATE_MAX, 2, "last", 4}};
  REQUIRE(sirius_plan_aggregate(
            partial.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, merged, 2, &out, nullptr) ==
          SIRIUS_SUCCESS);
  node_handle final(out, sirius_plan_node_release);
  CHECK(columns_of(final.get()) == columns_of(partial.get()));
  CHECK(std::string(sirius_plan_describe(plan(final.get()).get())) ==
        "Aggregate final keys=[part] measures=[least := min(least), last := max(last)]\n"
        "└─ Aggregate partial keys=[part] measures=[least := min(cost), last := max(part)]\n"
        "   └─ Scan partsupp [part, cost, size]  shards=explicit_splits\n"
        "Output: \"part\": Int64?, \"least\": Float64?, \"last\": Int64?\n");

  // The state of a minimum or a maximum of an Int32 is an Int32.
  for (sirius_aggregate_function function : {SIRIUS_AGGREGATE_MIN, SIRIUS_AGGREGATE_MAX}) {
    const sirius_measure of_int32 = {function, 2, "m", 1};
    REQUIRE(sirius_plan_aggregate(
              leaf.get(), SIRIUS_AGGREGATE_PARTIAL, nullptr, 0, &of_int32, 1, &out, nullptr) ==
            SIRIUS_SUCCESS);
    node_handle state(out, sirius_plan_node_release);
    CHECK(columns_of(state.get()) == "m Int32?");
  }
}

TEST_CASE(
  "C partial measures state their state columns over every input type, and a final "
  "measure the type of one phase",
  "[public_plan][plan]")
{
  auto columns = schema_of({{"b", 1, SIRIUS_TYPE_BOOLEAN, 0},
                            {"i", 1, SIRIUS_TYPE_INT32, 0},
                            {"l", 1, SIRIUS_TYPE_INT64, 0},
                            {"d", 1, SIRIUS_TYPE_FLOAT64, 0},
                            {"s", 1, SIRIUS_TYPE_STRING, 0},
                            {"t", 1, SIRIUS_TYPE_DATE32, 0}});
  auto leaf    = scan(columns.get());
  // The state columns of a measure over the input column, then the column a final aggregate
  // over them gives; or why the partial aggregate is refused.
  auto phases = [&](sirius_aggregate_function function, size_t column) {
    const sirius_measure measure = {function, column, "m", 1};
    sirius_plan_node* out        = nullptr;
    sirius_error* error          = nullptr;
    auto status                  = sirius_plan_aggregate(
      leaf.get(), SIRIUS_AGGREGATE_PARTIAL, nullptr, 0, &measure, 1, &out, &error);
    node_handle partial(out, sirius_plan_node_release);
    if (status != SIRIUS_SUCCESS) {
      CHECK(status == SIRIUS_INVALID_ARGUMENT);
      return message_of(error);
    }
    const sirius_measure merged = {function, 0, "m", 1};
    REQUIRE(sirius_plan_aggregate(
              partial.get(), SIRIUS_AGGREGATE_FINAL, nullptr, 0, &merged, 1, &out, nullptr) ==
            SIRIUS_SUCCESS);
    node_handle final(out, sirius_plan_node_release);
    return columns_of(partial.get()) + " -> " + columns_of(final.get());
  };
  // Over a Boolean, an Int32, an Int64, a Float64, a String and a Date32, in that order.
  struct row {
    sirius_aggregate_function function;
    const char* over[6];
  };
  const char* count      = "m Int64 -> m Int64";
  const char* no_sum     = "Sum column is not a number";
  const char* no_average = "Average column is not a number";
  const char* of_integer = "m Int64?, m[count] Int64 -> m Float64?";
  const row expected[] = {{SIRIUS_AGGREGATE_COUNT_STAR, {count, count, count, count, count, count}},
                          {SIRIUS_AGGREGATE_COUNT, {count, count, count, count, count, count}},
                          {SIRIUS_AGGREGATE_MIN,
                           {"m Boolean? -> m Boolean?",
                            "m Int32? -> m Int32?",
                            "m Int64? -> m Int64?",
                            "m Float64? -> m Float64?",
                            "m String? -> m String?",
                            "m Date32? -> m Date32?"}},
                          {SIRIUS_AGGREGATE_MAX,
                           {"m Boolean? -> m Boolean?",
                            "m Int32? -> m Int32?",
                            "m Int64? -> m Int64?",
                            "m Float64? -> m Float64?",
                            "m String? -> m String?",
                            "m Date32? -> m Date32?"}},
                          {SIRIUS_AGGREGATE_SUM,
                           {no_sum,
                            "m Int64? -> m Int64?",
                            "m Int64? -> m Int64?",
                            "m Float64? -> m Float64?",
                            no_sum,
                            no_sum}},
                          {SIRIUS_AGGREGATE_AVG,
                           {no_average,
                            of_integer,
                            of_integer,
                            "m Float64?, m[count] Int64 -> m Float64?",
                            no_average,
                            no_average}}};
  for (const auto& [function, over] : expected) {
    for (size_t column = 0; column < 6; ++column) {
      CAPTURE(function, column);
      CHECK(phases(function, column) == over[column]);
    }
  }
}

TEST_CASE("C exchange ports carry the states of a partial aggregate to a final one",
          "[public_plan][plan]")
{
  sirius_plan_node* out = nullptr;
  // Reads the node a factory wrote to `out`; a call's status is its only argument, so the
  // factory has returned by then.
  auto owned = [&out](sirius_status status) {
    REQUIRE(status == SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto described = [](const node_handle& node) {
    return std::string(sirius_plan_describe(plan(node.get()).get()));
  };
  auto weather                    = schema_of({{"RainToday", 9, SIRIUS_TYPE_STRING, 1},
                                               {"MinTemp", 7, SIRIUS_TYPE_INT64, 1},
                                               {"Rainfall", 8, SIRIUS_TYPE_FLOAT64, 1}});
  auto leaf                       = split_scan("weather", weather.get());
  const size_t key                = 0;
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_COUNT_STAR, 0, "cnt", 3},
                                     {SIRIUS_AGGREGATE_SUM, 1, "total", 5},
                                     {SIRIUS_AGGREGATE_AVG, 2, "rain", 4}};
  auto partial                    = owned(sirius_plan_aggregate(
    leaf.get(), SIRIUS_AGGREGATE_PARTIAL, &key, 1, measures, 3, &out, nullptr));
  auto* state_columns             = sirius_plan_node_schema(partial.get());
  CHECK(columns_of(partial.get()) ==
        "RainToday String?, cnt Int64, total Int64?, rain Float64?, rain[count] Int64");

  // A sink over a partial aggregate sends its states, whether its port names none or the same.
  const sirius_aggregate_state states[] = {{SIRIUS_AGGREGATE_COUNT_STAR, 0},
                                           {SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_INT64},
                                           {SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_FLOAT64}};
  const auto hash                       = SIRIUS_PARTITION_HASH;
  const auto murmur3                    = SIRIUS_HASH_MURMUR3;
  const sirius_port unstated            = {1, hash, murmur3, &key, 1, 2, 4, nullptr, 0};
  const sirius_port stated              = {1, hash, murmur3, &key, 1, 2, 4, states, 3};
  const std::string sink_text =
    "ExchangeSink edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4 "
    "states=[count(*), sum(Int64), avg(Float64)]\n"
    "└─ Aggregate partial keys=[RainToday] measures=[cnt := count(*), total := sum(MinTemp), "
    "rain := avg(Rainfall)]\n"
    "   └─ Scan weather [RainToday, MinTemp, Rainfall]  shards=explicit_splits\n"
    "Output: \"RainToday\": String?, \"cnt\": Int64, \"total\": Int64?, \"rain\": Float64?, "
    "\"rain[count]\": Int64\n";
  auto sent = owned(sirius_plan_exchange_sink(partial.get(), &unstated, &out, nullptr));
  CHECK(described(sent) == sink_text);
  CHECK(described(owned(sirius_plan_exchange_sink(partial.get(), &stated, &out, nullptr))) ==
        sink_text);

  // A source declares the states that arrive in its last columns, and a final aggregate over
  // it merges them: the columns of one phase over the scan.
  auto arrived = owned(sirius_plan_exchange_source(state_columns, &stated, 1, &out, nullptr));
  CHECK(sirius_plan_node_schema(arrived.get()) == state_columns);
  const sirius_measure merged[] = {{SIRIUS_AGGREGATE_COUNT_STAR, 1, "cnt", 3},
                                   {SIRIUS_AGGREGATE_SUM, 2, "total", 5},
                                   {SIRIUS_AGGREGATE_AVG, 3, "rain", 4}};
  auto final                    = owned(sirius_plan_aggregate(
    arrived.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, merged, 3, &out, nullptr));
  CHECK(columns_of(final.get()) == "RainToday String?, cnt Int64, total Int64?, rain Float64?");
  auto single = owned(sirius_plan_aggregate(
    leaf.get(), SIRIUS_AGGREGATE_SINGLE, &key, 1, measures, 3, &out, nullptr));
  CHECK(columns_of(final.get()) == columns_of(single.get()));
  // A final aggregate has no states, so the sink over it sends none.
  const sirius_port gather = {2, SIRIUS_PARTITION_SINGLE, 0, nullptr, 0, 1, 2, nullptr, 0};
  auto merged_sink         = owned(sirius_plan_exchange_sink(final.get(), &gather, &out, nullptr));
  CHECK(described(merged_sink) ==
        "ExchangeSink edge=2 single partitions=1 senders=2\n"
        "└─ Aggregate final keys=[RainToday] measures=[cnt := count(*), total := sum(total), "
        "rain := avg(rain)]\n"
        "   └─ ExchangeSource edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4 "
        "states=[count(*), sum(Int64), avg(Float64)] partition=1\n"
        "Output: \"RainToday\": String?, \"cnt\": Int64, \"total\": Int64?, \"rain\": Float64?\n");

  // The states without a key column, and a count of values, whose state is an Int64 whatever
  // it counts.
  const sirius_measure counted[]        = {{SIRIUS_AGGREGATE_COUNT, 2, "wet", 3}};
  const sirius_aggregate_state counts[] = {{SIRIUS_AGGREGATE_COUNT, SIRIUS_TYPE_FLOAT64}};
  const sirius_port gathered = {3, SIRIUS_PARTITION_SINGLE, 0, nullptr, 0, 1, 4, counts, 1};
  auto all                   = owned(sirius_plan_aggregate(
    leaf.get(), SIRIUS_AGGREGATE_PARTIAL, nullptr, 0, counted, 1, &out, nullptr));
  CHECK(
    described(owned(sirius_plan_exchange_sink(all.get(), &gathered, &out, nullptr)))
      .starts_with("ExchangeSink edge=3 single partitions=1 senders=4 states=[count(Float64)]\n"));
  auto one = owned(
    sirius_plan_exchange_source(sirius_plan_node_schema(all.get()), &gathered, 0, &out, nullptr));
  const sirius_measure merged_count = {SIRIUS_AGGREGATE_COUNT, 0, "wet", 3};
  CHECK(columns_of(
          owned(sirius_plan_aggregate(
                  one.get(), SIRIUS_AGGREGATE_FINAL, nullptr, 0, &merged_count, 1, &out, nullptr))
            .get()) == "wet Int64");

  auto refused_sink = [&](const sirius_plan_node* input, sirius_port port) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_exchange_sink(input, &port, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    return message_of(error);
  };
  auto refused_source = [&](const sirius_schema* schema, sirius_port port) {
    sirius_error* error = nullptr;
    CHECK(sirius_plan_exchange_source(schema, &port, 0, &out, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(out == nullptr);
    return message_of(error);
  };
  auto with_states = [&](const sirius_aggregate_state* items, size_t count) {
    auto port        = unstated;
    port.states      = items;
    port.state_count = count;
    return port;
  };
  // A sink states the states of its input and no other: not another function or input type,
  // fewer or more, and none over an input that has no states, as a scan or a filter over a
  // partial aggregate.
  const sirius_aggregate_state other_function[] = {{SIRIUS_AGGREGATE_COUNT_STAR, 0},
                                                   {SIRIUS_AGGREGATE_MAX, SIRIUS_TYPE_INT64},
                                                   {SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_FLOAT64}};
  const sirius_aggregate_state other_input[]    = {{SIRIUS_AGGREGATE_COUNT_STAR, 0},
                                                   {SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_FLOAT64},
                                                   {SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_FLOAT64}};
  const sirius_aggregate_state one_more[]       = {{SIRIUS_AGGREGATE_COUNT_STAR, 0},
                                                   {SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_INT64},
                                                   {SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_FLOAT64},
                                                   {SIRIUS_AGGREGATE_COUNT_STAR, 0}};
  const char* not_the_inputs = "The states of a sink's port are those of its input";
  CHECK(refused_sink(partial.get(), with_states(other_function, 3)) == not_the_inputs);
  CHECK(refused_sink(partial.get(), with_states(other_input, 3)) == not_the_inputs);
  CHECK(refused_sink(partial.get(), with_states(states, 2)) == not_the_inputs);
  CHECK(refused_sink(partial.get(), with_states(one_more, 4)) == not_the_inputs);
  CHECK(refused_sink(leaf.get(), with_states(states, 1)) == not_the_inputs);
  CHECK(refused_sink(final.get(), with_states(states, 3)) == not_the_inputs);
  auto kept = filter(partial.get(), truth().get());
  CHECK(refused_sink(kept.get(), stated) == not_the_inputs);
  CHECK(
    described(owned(sirius_plan_exchange_sink(kept.get(), &unstated, &out, nullptr)))
      .starts_with("e0 = true\n"
                   "ExchangeSink edge=1 hash=murmur3 keys=[RainToday] partitions=2 senders=4\n"));

  // The states of a source fit its schema: its last columns have the types of the state
  // columns, in order.
  const char* no_fit = "Port states do not fit the schema";
  CHECK(refused_source(weather.get(), stated) == no_fit);
  auto* final_columns                            = sirius_plan_node_schema(final.get());
  const sirius_aggregate_state average[]         = {{SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_FLOAT64}};
  const sirius_aggregate_state sum_of_float64[]  = {{SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_FLOAT64}};
  const sirius_aggregate_state sums_of_float64[] = {{SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_FLOAT64},
                                                    {SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_FLOAT64}};
  CHECK(refused_source(final_columns, with_states(average, 1)) == no_fit);
  CHECK(refused_source(final_columns, with_states(sums_of_float64, 2)) == no_fit);
  CHECK(refused_source(state_columns, with_states(states, 2)) == no_fit);
  CHECK(refused_source(state_columns, with_states(one_more, 4)) == no_fit);
  // A column name is free: the Float64 that ends the final columns is the state of a sum.
  auto port_of_sum = with_states(sum_of_float64, 1);
  auto sums = owned(sirius_plan_exchange_source(final_columns, &port_of_sum, 0, &out, nullptr));
  const size_t three_keys[]      = {0, 1, 2};
  const sirius_measure total_sum = {SIRIUS_AGGREGATE_SUM, 3, "sum", 3};
  CHECK(columns_of(
          owned(sirius_plan_aggregate(
                  sums.get(), SIRIUS_AGGREGATE_FINAL, three_keys, 3, &total_sum, 1, &out, nullptr))
            .get()) == "RainToday String?, cnt Int64, total Int64?, sum Float64?");

  // A port copies its states.
  sirius_aggregate_state moving[] = {{SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_FLOAT64}};
  auto borrowed                   = with_states(moving, 1);
  auto copied = owned(sirius_plan_exchange_source(final_columns, &borrowed, 0, &out, nullptr));
  moving[0]   = {SIRIUS_AGGREGATE_MAX, SIRIUS_TYPE_FLOAT64};
  CHECK(described(copied).ends_with(
    "states=[sum(Float64)] partition=0\n"
    "Output: \"RainToday\": String?, \"cnt\": Int64, \"total\": Int64?, \"rain\": Float64?\n"));

  // A state names a known function and an input type that function reads.
  const std::pair<sirius_aggregate_state, const char*> descriptors[] = {
    {{0, SIRIUS_TYPE_INT64}, "Unknown aggregate function"},
    {{SIRIUS_AGGREGATE_COUNT + 1, SIRIUS_TYPE_INT64}, "Unknown aggregate function"},
    {{SIRIUS_AGGREGATE_COUNT_STAR, SIRIUS_TYPE_INT64},
     "State input type does not fit its function"},
    {{SIRIUS_AGGREGATE_SUM, 0}, "State input type does not fit its function"},
    {{SIRIUS_AGGREGATE_SUM, SIRIUS_TYPE_STRING}, "State input type does not fit its function"},
    {{SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_DATE32}, "State input type does not fit its function"},
    {{SIRIUS_AGGREGATE_MIN, 2}, "State input type does not fit its function"},
    {{SIRIUS_AGGREGATE_COUNT, UINT32_MAX}, "State input type does not fit its function"}};
  for (const auto& [state, message] : descriptors) {
    CAPTURE(state.function, state.input);
    CHECK(refused_source(state_columns, with_states(&state, 1)) == message);
    CHECK(refused_sink(partial.get(), with_states(&state, 1)) == message);
  }
  CHECK(refused_source(state_columns, with_states(nullptr, 1)) == "Port states are NULL");
  CHECK(refused_sink(partial.get(), with_states(nullptr, 1)) == "Port states are NULL");
  // A state has the type of its measure, not of its input: a minimum of a String is a String,
  // a count of an Int32 an Int64, and an average of an Int64 an Int64 sum and an Int64 count.
  const sirius_aggregate_state typed[] = {{SIRIUS_AGGREGATE_MIN, SIRIUS_TYPE_STRING},
                                          {SIRIUS_AGGREGATE_COUNT, SIRIUS_TYPE_INT32},
                                          {SIRIUS_AGGREGATE_AVG, SIRIUS_TYPE_INT64}};
  auto typed_columns                   = schema_of({{"first", 5, SIRIUS_TYPE_STRING, 1},
                                                    {"sizes", 5, SIRIUS_TYPE_INT64, 0},
                                                    {"mean", 4, SIRIUS_TYPE_INT64, 1},
                                                    {"values", 6, SIRIUS_TYPE_INT64, 0}});
  auto port_of_typed                   = with_states(typed, 3);
  auto typed_source =
    owned(sirius_plan_exchange_source(typed_columns.get(), &port_of_typed, 0, &out, nullptr));
  CHECK(described(typed_source).find("states=[min(String), count(Int32), avg(Int64)]") !=
        std::string::npos);
  const sirius_measure typed_merged[] = {{SIRIUS_AGGREGATE_MIN, 0, "first", 5},
                                         {SIRIUS_AGGREGATE_COUNT, 1, "sizes", 5},
                                         {SIRIUS_AGGREGATE_AVG, 2, "mean", 4}};
  CHECK(
    columns_of(
      owned(
        sirius_plan_aggregate(
          typed_source.get(), SIRIUS_AGGREGATE_FINAL, nullptr, 0, typed_merged, 3, &out, nullptr))
        .get()) == "first String?, sizes Int64, mean Float64?");
  // A Float64 sum is not the state of an average of an Int64.
  auto float_sum = schema_of({{"first", 5, SIRIUS_TYPE_STRING, 1},
                              {"sizes", 5, SIRIUS_TYPE_INT64, 0},
                              {"mean", 4, SIRIUS_TYPE_FLOAT64, 1},
                              {"values", 6, SIRIUS_TYPE_INT64, 0}});
  CHECK(refused_source(float_sum.get(), port_of_typed) == no_fit);

  // A source whose port names no states has none: a final aggregate with a measure does not
  // read it.
  auto plain = owned(sirius_plan_exchange_source(state_columns, &unstated, 0, &out, nullptr));
  sirius_error* error = nullptr;
  CHECK(
    sirius_plan_aggregate(plain.get(), SIRIUS_AGGREGATE_FINAL, &key, 1, merged, 3, &out, &error) ==
    SIRIUS_INVALID_ARGUMENT);
  CHECK(out == nullptr);
  CHECK(message_of(error) == "Final aggregate input has no states");
}

TEST_CASE("C runtime filter sinks and sources name a filter and a column of their input",
          "[public_plan][plan]")
{
  sirius_plan_node* out = nullptr;
  // Reads the node a factory wrote to `out`; a call's status is its only argument, so the
  // factory has returned by then.
  auto owned = [&out](sirius_status status) {
    REQUIRE(status == SIRIUS_SUCCESS);
    return node_handle(out, sirius_plan_node_release);
  };
  auto line_columns =
    schema_of({{"l_orderkey", 10, SIRIUS_TYPE_INT64, 1}, {"l_suppkey", 9, SIRIUS_TYPE_INT64, 1}});
  auto order_columns =
    schema_of({{"o_orderkey", 10, SIRIUS_TYPE_INT64, 1}, {"o_custkey", 9, SIRIUS_TYPE_INT64, 1}});
  auto lines  = split_scan("lineitem", line_columns.get());
  auto orders = split_scan("orders", order_columns.get());

  // Two sources over one scan, each of another filter. A source keeps the columns of its input.
  auto waited = owned(
    sirius_plan_runtime_filter_source(lines.get(), 2, 1, SIRIUS_FILTER_WAIT_BUILD, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(waited.get()) == SIRIUS_NODE_RUNTIME_FILTER_SOURCE);
  CHECK(sirius_plan_node_input(waited.get()) == lines.get());
  CHECK(sirius_plan_node_schema(waited.get()) == line_columns.get());
  auto nested = owned(
    sirius_plan_runtime_filter_source(waited.get(), 5, 0, SIRIUS_FILTER_WAIT_NEVER, &out, nullptr));
  CHECK(sirius_plan_node_input(nested.get()) == waited.get());
  CHECK(sirius_plan_node_schema(nested.get()) == line_columns.get());

  // The sink of filter 5 lets its rows pass, with their columns, to the join that reads them.
  auto held = owned(sirius_plan_runtime_filter_sink(orders.get(), 5, 0, &out, nullptr));
  CHECK(sirius_plan_node_get_kind(held.get()) == SIRIUS_NODE_RUNTIME_FILTER_SINK);
  CHECK(sirius_plan_node_input(held.get()) == orders.get());
  CHECK(sirius_plan_node_schema(held.get()) == order_columns.get());
  CHECK(sirius_plan_node_right_input(held.get()) == nullptr);
  const size_t key = 0;
  auto joined      = owned(sirius_plan_hash_join(nested.get(),
                                            held.get(),
                                            SIRIUS_JOIN_INNER,
                                            SIRIUS_JOIN_BUILD_RIGHT,
                                            &key,
                                            &key,
                                            1,
                                            &out,
                                            nullptr));
  CHECK(columns_of(joined.get()) ==
        "l_orderkey Int64?, l_suppkey Int64?, o_orderkey Int64?, o_custkey Int64?");
  CHECK(std::string(sirius_plan_describe(plan(joined.get()).get())) ==
        "HashJoin inner [l_orderkey] = [o_orderkey] build=right\n"
        "├─ RuntimeFilterSource filter=5 column=l_orderkey wait=never\n"
        "│  └─ RuntimeFilterSource filter=2 column=l_suppkey wait=build\n"
        "│     └─ Scan lineitem [l_orderkey, l_suppkey]  shards=explicit_splits\n"
        "└─ RuntimeFilterSink filter=5 column=o_orderkey\n"
        "   └─ Scan orders [o_orderkey, o_custkey]  shards=explicit_splits\n"
        "Output: \"l_orderkey\": Int64?, \"l_suppkey\": Int64?, \"o_orderkey\": Int64?, "
        "\"o_custkey\": Int64?\n");

  // Either node is an input as any other, over any node: a plan can hold a source and no sink
  // of its filter, and a source and a sink of one filter whose columns have two types.
  auto fields   = schema();
  auto leaf     = scan(fields.get());
  auto of_flags = owned(
    sirius_plan_runtime_filter_source(leaf.get(), 5, 1, SIRIUS_FILTER_WAIT_BUILD, &out, nullptr));
  auto kept = filter(of_flags.get(), column(of_flags.get(), 1).get());
  auto both = owned(sirius_plan_runtime_filter_sink(kept.get(), 5, 0, &out, nullptr));
  CHECK(columns_of(both.get()) == "id Int64?, active Boolean");
  CHECK(std::string(sirius_plan_describe(plan(both.get()).get())) ==
        "e0 = $1\n"
        "RuntimeFilterSink filter=5 column=id\n"
        "└─ Filter(e0)\n"
        "   └─ RuntimeFilterSource filter=5 column=active wait=build\n"
        "      └─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"id\": Int64?, \"active\": Boolean\n");

  // No input, a column the input has not, a wait that is neither of the two, a terminal as
  // the input, and no output slot.
  sirius_error* error = nullptr;
  const auto never    = SIRIUS_FILTER_WAIT_NEVER;
  CHECK(sirius_plan_runtime_filter_sink(nullptr, 5, 0, &out, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Runtime filter input is NULL");
  CHECK(sirius_plan_runtime_filter_source(nullptr, 5, 0, never, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Runtime filter input is NULL");
  CHECK(sirius_plan_runtime_filter_sink(orders.get(), 5, 2, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Runtime filter column is out of range");
  CHECK(sirius_plan_runtime_filter_source(lines.get(), 5, 2, never, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Runtime filter column is out of range");
  CHECK(sirius_plan_runtime_filter_source(
          lines.get(), 5, 0, SIRIUS_FILTER_WAIT_BUILD + 1, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "Unknown runtime filter wait");
  auto result = owned(sirius_plan_output(joined.get(), "result", 6, &out, nullptr));
  CHECK(sirius_plan_runtime_filter_sink(result.get(), 5, 0, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "A terminal node cannot be an input");
  CHECK(sirius_plan_runtime_filter_source(result.get(), 5, 0, never, &out, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(message_of(error) == "A terminal node cannot be an input");
  CHECK(out == nullptr);
  CHECK(sirius_plan_runtime_filter_sink(orders.get(), 5, 0, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_runtime_filter_source(lines.get(), 5, 0, never, nullptr, nullptr) ==
        SIRIUS_INVALID_ARGUMENT);
}

TEST_CASE("C terminals are the input of no node", "[public_plan][plan]")
{
  auto fields              = schema();
  auto leaf                = scan(fields.get());
  const sirius_port single = {1, SIRIUS_PARTITION_SINGLE, 0, nullptr, 0, 1, 1};
  sirius_plan_node* out    = nullptr;
  REQUIRE(sirius_plan_exchange_sink(leaf.get(), &single, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle sink(out, sirius_plan_node_release);
  REQUIRE(sirius_plan_output(leaf.get(), "result", 6, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle result(out, sirius_plan_node_release);
  // An expression of a terminal's columns can be made, but no node reads it.
  auto yes                               = truth();
  const size_t key                       = 0;
  const sirius_sort_key order            = {0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST};
  const sirius_measure count             = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "cnt", 3};
  const sirius_named_expression column[] = {{yes.get(), "yes", 3}};
  const auto build                       = SIRIUS_JOIN_BUILD_RIGHT;
  for (const auto* terminal : {sink.get(), result.get()}) {
    sirius_error* error                                    = nullptr;
    const std::pair<const char*, sirius_status> refusals[] = {
      {"filter", sirius_plan_filter(terminal, yes.get(), &out, nullptr)},
      {"project", sirius_plan_project(terminal, column, 1, &out, nullptr)},
      {"aggregate",
       sirius_plan_aggregate(terminal, SIRIUS_AGGREGATE_SINGLE, &key, 1, &count, 1, &out, nullptr)},
      {"sort", sirius_plan_sort(terminal, &order, 1, &out, nullptr)},
      {"top-N", sirius_plan_top_n(terminal, 10, &order, 1, &out, nullptr)},
      {"left of a hash join",
       sirius_plan_hash_join(
         terminal, leaf.get(), SIRIUS_JOIN_LEFT_SEMI, build, &key, &key, 1, &out, nullptr)},
      {"right of a hash join",
       sirius_plan_hash_join(
         leaf.get(), terminal, SIRIUS_JOIN_LEFT_SEMI, build, &key, &key, 1, &out, nullptr)},
      {"exchange sink", sirius_plan_exchange_sink(terminal, &single, &out, nullptr)},
      {"output", sirius_plan_output(terminal, "again", 5, &out, &error)}};
    for (const auto& [factory, status] : refusals) {
      CAPTURE(factory);
      CHECK(status == SIRIUS_INVALID_ARGUMENT);
    }
    CHECK(out == nullptr);
    CHECK(message_of(error) == "A terminal node cannot be an input");
  }
}

TEST_CASE("C top-N nodes print their limit and keys and refuse no rows or keys",
          "[public_plan][plan]")
{
  auto fields                  = schema();
  auto leaf                    = scan(fields.get());
  const sirius_sort_key keys[] = {{0, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_LAST},
                                  {1, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_FIRST}};
  sirius_plan_node* out        = nullptr;
  REQUIRE(sirius_plan_top_n(leaf.get(), 100, keys, 2, &out, nullptr) == SIRIUS_SUCCESS);
  node_handle first(out, sirius_plan_node_release);
  CHECK(sirius_plan_node_get_kind(first.get()) == SIRIUS_NODE_TOP_N);
  CHECK(sirius_plan_node_input(first.get()) == leaf.get());
  CHECK(sirius_plan_node_schema(first.get()) == fields.get());
  CHECK(std::string(sirius_plan_describe(plan(first.get()).get())) ==
        "TopN 100 [id desc, active asc nulls first]\n"
        "└─ ParquetScan(path=\"missing.parquet\")\n"
        "Output: \"id\": Int64?, \"active\": Boolean\n");

  // No row to keep, no key, a key twice, a key outside the schema, an unknown direction, and
  // no input.
  const sirius_sort_key twice[]   = {{0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST},
                                     {0, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_LAST}};
  const sirius_sort_key outside[] = {{2, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
  const sirius_sort_key unknown[] = {{0, 2, SIRIUS_NULLS_LAST}};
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
