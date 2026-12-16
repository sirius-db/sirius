#pragma once

#include <string>

namespace sirius_gateway {

/// Rewrites a Quack client's SQL so each statement runs on every worker through
/// `sirius_gateway_run`, except reads of the gateway itself (`sirius_gateway_status`,
/// `sirius_gateway_log`), which run on the gateway.
/// With @p allow_join (`sirius_gateway_allow_join`), `sirius_gateway_add_worker` and
/// `sirius_gateway_drop_worker` also run on the gateway, so that a worker's node can register it.
/// @throws duckdb::InvalidInputException for settings the gateway owns, and for the other
/// `sirius_gateway_*` and `quack_*` functions, which only the gateway's console may call, and
/// for a function that runs SQL from a string (`query`, `query_table`,
/// `json_execute_serialized_sql`), which the router does not read.
std::string route(std::string const& sql, bool allow_join = false);

}  // namespace sirius_gateway
