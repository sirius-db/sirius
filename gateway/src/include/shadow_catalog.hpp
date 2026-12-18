#pragma once

#include "duckdb.hpp"
#include "gateway_state.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sirius_gateway {

/// A statement as the gateway bound it, before any worker ran it.
struct bound_statement {
  duckdb::vector<duckdb::LogicalType> types;
  std::vector<std::string> names;
  /// Whether the bind found nothing that the statement modifies.
  bool read_only = false;
  /// Whether its result is rows, not a count of changes or nothing.
  bool returns_rows = false;
};

/// How a bind ended: with the bound statement, or with the error.
struct bind_result {
  std::optional<bound_statement> bound;
  std::optional<duckdb::ErrorData> error;
  /// The error is the statement's own (its syntax, a column, a type), so every worker would
  /// refuse it too. Otherwise it names something the gateway does not keep, such as a table.
  bool refuses = false;
};

/// The gateway's own copy of what a statement needs to bind: the views, macros, types, sequences,
/// schemas, variables and search path of the workers, in a DuckDB instance of its own. It is made
/// from the DDL log, and from the workers' init SQL before it. Tables are not kept, and no file is
/// read: a statement over either does not bind here. Nor does one that names a table of the log:
/// on the workers that table can stand in front of a view of its name.
class shadow_catalog {
 public:
  /// Applies what @p log has that the copy has not; starts over if the log's generation is new, or
  /// the workers' init SQL is not the one the copy was started with.
  /// @return The log position the copy now stands at.
  log_position sync(gateway_state::log_view const& log);
  log_position at() const { return at_; }
  /// Binds and plans @p sql against the copy. Nothing runs.
  bind_result bind(std::string const& sql);

 private:
  void start_over(std::string const& worker_init);
  /// Runs the statements of @p sql that define, change or drop something the copy keeps.
  void apply(std::string const& sql);
  /// The first identifier of @p sql that is one of @p names, if any.
  std::optional<std::string> names_one_of(std::set<std::string> const& names,
                                          std::string const& sql) const;

  std::unique_ptr<duckdb::DuckDB> db_;
  std::unique_ptr<duckdb::Connection> session_;
  log_position at_;
  /// The workers' init SQL that the copy was started with.
  std::string init_;
  /// The unqualified names, in lower case, of the tables that the applied statements created. A
  /// dropped table keeps its name here: a statement that names it is then only not bound.
  std::set<std::string> tables_;
  bool started_ = false;
  /// The names, in lower case, of the databases that the applied statements attached. A
  /// statement that names one is the workers' to bind.
  std::set<std::string> databases_;
  /// The names, in lower case, of the variables and of the settings whose last SET failed on the
  /// copy, so they are reset here and set on the workers. A bind error of a statement that has
  /// such a variable's name in its text, and any bind error while such a setting stands,
  /// refuses no statement.
  std::set<std::string> unknown_variables_;
  std::set<std::string> unset_settings_;
  /// Whether an applied statement loaded an extension, or attached a database without a name:
  /// a bind error may then be for what the copy lacks, so it refuses no statement.
  bool lacks_ = false;
};

}  // namespace sirius_gateway
