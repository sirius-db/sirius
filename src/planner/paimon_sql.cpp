// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/paimon_sql.hpp"

#include "yyjson.hpp"

#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/planner/operator/logical_get.hpp>

#include <algorithm>
#include <string_view>

namespace sirius::planner {
namespace {
struct unsupported_field {};
struct field {
  int32_t id;
  std::string name;
};
[[noreturn]] void mismatch()
{
  throw duckdb::InvalidInputException("Paimon read does not match the bound scan");
}

[[noreturn]] void unsupported() { throw unsupported_field{}; }

std::string_view text(duckdb_yyjson::yyjson_val* value)
{
  using namespace duckdb_yyjson;
  if (!yyjson_is_str(value)) unsupported();
  return {yyjson_get_str(value), yyjson_get_len(value)};
}

std::vector<int32_t> project(duckdb::LogicalGet const& scan, std::string& json)
{
  using namespace duckdb_yyjson;
  // The provider bounded the combined metadata before copying. Bound the parser too.
  if (scan.names.empty() || scan.names.size() > 64 ||
      scan.names.size() != scan.returned_types.size() || scan.GetColumnIds().empty() ||
      scan.GetColumnIds().size() > scan.names.size())
    unsupported();
  auto bytes = yyjson_read_max_memory_usage(json.size(), 0);
  if (!bytes) unsupported();
  auto storage = std::make_unique<char[]>(bytes);
  yyjson_alc pool{};
  if (!yyjson_alc_pool_init(&pool, storage.get(), bytes)) unsupported();
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
    yyjson_read_opts(json.data(), json.size(), 0, &pool, nullptr), yyjson_doc_free);
  if (!doc) mismatch();
  auto root   = yyjson_doc_get_root(doc.get());
  auto fields = yyjson_obj_get(root, "fields");
  if (yyjson_arr_size(fields) != scan.names.size()) mismatch();
  std::vector<field> all;
  for (size_t i = 0; i < scan.names.size(); ++i) {
    auto field = yyjson_arr_get(fields, i);
    auto id    = yyjson_obj_get(field, "id");
    if (!yyjson_is_int(id) || yyjson_get_uint(id) > INT32_MAX) mismatch();
    auto number = static_cast<int32_t>(yyjson_get_uint(id));
    auto name   = text(yyjson_obj_get(field, "name"));
    if (std::any_of(
          all.begin(), all.end(), [&](auto const& f) { return f.id == number || f.name == name; }))
      mismatch();
    // The binder may replace display names with SQL aliases. Storage IDs and
    // names come only from the authenticated schema, in physical column order.
    auto type     = text(yyjson_obj_get(field, "type"));
    bool nullable = !type.ends_with(" NOT NULL");
    if (!nullable) type.remove_suffix(9);
    if (type != "BIGINT" && type != "DECIMAL(12, 2)") unsupported();
    auto expected = type == "BIGINT" ? duckdb::LogicalType(duckdb::LogicalType::BIGINT)
                                     : duckdb::LogicalType::DECIMAL(12, 2);
    if (scan.returned_types[i] != expected) mismatch();
    all.push_back({number, std::string(name)});
  }
  std::vector<int32_t> result;
  for (auto const& column : scan.GetColumnIds()) {
    if (!column.HasPrimaryIndex() || column.HasChildren() || column.GetPrimaryIndex() >= all.size())
      unsupported();
    auto& field = all[column.GetPrimaryIndex()];
    if (std::any_of(
          result.begin(), result.end(), [&](auto const& item) { return item == field.id; }))
      unsupported();
    result.push_back(field.id);
  }
  for (auto index : scan.projection_ids)
    if (index.GetIndex() >= result.size()) mismatch();
  return result;
}
template <class F>
void each_scan(duckdb::LogicalOperator const& op, F const& visit)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto const& scan = op.Cast<duckdb::LogicalGet>();
    if (scan.function.GetName() == "paimon_scan") visit(scan);
  }
  for (auto const& child : op.children)
    each_scan(*child, visit);
}
}  // namespace

void register_paimon_option(duckdb::DBConfig& config)
{
  config.AddExtensionOption(
    "enable_paimon_gpu",
    "Request Paimon GPU planning. Every input must qualify independently.",
    duckdb::LogicalType::BOOLEAN,
    duckdb::Value::BOOLEAN(false),
    [](duckdb::ClientContext&, duckdb::SetScope scope, duckdb::Value& value) {
      if (scope == duckdb::SetScope::GLOBAL || value.IsNull())
        throw duckdb::InvalidInputException("enable_paimon_gpu requires a session boolean");
    });
}

void paimon_sql_request::capture(duckdb::LogicalOperator const& plan,
                                 duckdb::ClientContext& context,
                                 std::unique_ptr<paimon_metadata_provider const>& provider)
{
  duckdb::Value enabled;
  if (!context.TryGetCurrentSetting("enable_paimon_gpu", enabled) || enabled.IsNull() ||
      !duckdb::BooleanValue::Get(enabled))
    return;
  if (!provider)
    provider =
      paimon_metadata_provider::from_loaded(duckdb::DatabaseInstance::GetDatabase(context));
  each_scan(plan, [&](duckdb::LogicalGet const& scan) {
    auto read =
      provider ? provider->capture(scan.function, scan.bind_data.get(), context) : std::nullopt;
    auto reason = read ? "no optimized binding" : "unverified provider or binding";
    inputs.push_back({scan.table_index.index, std::move(read), {}, reason});
  });
}

void paimon_sql_request::check_optimized(duckdb::LogicalOperator const& plan,
                                         duckdb::ClientContext& context,
                                         paimon_metadata_provider const* provider)
{
  if (inputs.empty()) return;
  // Table indices belong to this planning attempt. Never pair by path or by traversal order.
  each_scan(plan, [&](duckdb::LogicalGet const& scan) {
    auto found = std::find_if(inputs.begin(), inputs.end(), [&](auto const& in) {
      return in.table_index == scan.table_index.index;
    });
    // DuckDB can inline a CTE by rebinding its table function. The resulting
    // CPU plan may already refer to a newer snapshot. Do not execute it.
    if (found == inputs.end()) mismatch();
    // A busy loader can make provider checks unavailable on the first bind.
    // That cannot waive the correspondence check above.
    if (!found->binding) return;
    if (!provider) mismatch();
    auto current = provider->capture(scan.function, scan.bind_data.get(), context);
    if (!current || current != found->binding || !found->field_ids.empty()) mismatch();
    try {
      found->field_ids = project(scan, current->schema_json);
      // There is no authoritative independent-append verdict yet. Do not open a
      // filesystem, plan a split, call the decoder or copy the original get.
      found->refusal = current->snapshot_id ? "missing split eligibility" : "empty at bind";
    } catch (unsupported_field const&) {
      found->refusal = "unsupported projection or field type";
    }
  });
}

std::string paimon_sql_request::diagnostic() const
{
  std::string result;
  for (size_t i = 0; i < inputs.size(); ++i)
    result += " [input " + std::to_string(i) + ": " + inputs[i].refusal + "]";
  return result;
}
}  // namespace sirius::planner
