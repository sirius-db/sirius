// Registers from_substrait(BLOB) on top of the Substrait -> DuckDB reader Sirius embeds, so the
// CPU differential runs translator plans through the same reader as the GPU path. Built by
// scripts/build-duckdb-substrait.sh; see CMakeLists.txt next to this file.

#include "duckdb.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "from_substrait.hpp"

namespace {

duckdb::unique_ptr<duckdb::TableRef> FromSubstraitBindReplace(duckdb::ClientContext& context,
                                                              duckdb::TableFunctionBindInput& input)
{
  if (input.inputs[0].IsNull()) {
    throw duckdb::BinderException("from_substrait cannot be called with a NULL parameter");
  }
  auto const serialized = input.inputs[0].GetValueUnsafe<std::string>();
  // The reader binds each relation it builds, and this bind holds the caller's context, so the
  // reader works on a connection of its own (as the upstream extension does).
  duckdb::Connection con(*context.db);
  duckdb::SubstraitToDuckDB transformer(con.context, serialized, /*json=*/false);
  auto relation = transformer.TransformPlan();
  if (!relation->IsReadOnly()) {
    throw duckdb::BinderException("from_substrait only runs read-only plans");
  }
  return relation->GetTableRef();
}

}  // namespace

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(substrait, loader)
{
  duckdb::TableFunction from_substrait("from_substrait", {duckdb::LogicalType::BLOB}, nullptr);
  from_substrait.bind_replace = FromSubstraitBindReplace;
  loader.RegisterFunction(std::move(from_substrait));
}
}
