/*
 * Copyright 2026, Sirius Contributors.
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

#pragma once

namespace duckdb {
class DatabaseInstance;
}

namespace sirius::exchange {

/// Registers the functions a distributed gateway uses to restart a worker it did not start, to
/// watch it, and to cancel a query on it:
/// - `sirius_worker_info()`: this process's pid; its boot id, a random id made once per process, so
///   the gateway can tell a restarted worker from the one it asked to exit; whether it joined
///   a set of workers (note_exchange_joined), since only a process that has must restart to join
///   another; and the distributed query it runs now, NULL while it runs none, for a gateway
///   that watches its workers;
/// - `CALL sirius_worker_exit()`: replies, then shuts Sirius down and ends the process, for the
///   worker's launcher to start it again. The exchange's peers are fixed once it connects, so
///   joining a new set of workers takes a new process. Refused in a process that has not joined;
/// - `CALL sirius_worker_cancel(K)`: interrupts the statement that runs under the gateway's
///   number K (`sirius_distributed_query_id`) now, and fails distributed query K on every worker.
///   That statement is the first one, other than a SET, to begin on a connection after its number
///   became K, from its start (so while it binds and plans, before query K is numbered or has an
///   execution window) to its end; or the one whose execution window runs distributed query K.
///   Called on another connection than the one that runs the statement. Once the statement has
///   ended nothing runs under K, though the connection's setting is K still: a cancel that comes
///   late answers false and does not end the next statement;
/// - `sirius_worker_describe(sql)`: the decisions of the distributed plan of `sql`, as the calling
///   connection would plan it for its workers, in one BLOB (`planner::plan_description`). Nothing
///   runs, and no query is numbered;
/// - `sirius_worker_explain(sql)`: that description as rows, for a person or a SQL test to read:
///   one for each exchange (how it routes, its keys and their order, its target), hash join
///   (whether its build is broadcast, what becomes of its filters), range-exchanged sort (its
///   sample size) and scan (how many files, and their size), in that order. A column of another
///   kind of record is NULL;
/// - `CALL sirius_worker_use_plan(K, description)`: keeps such a description for distributed
///   query K. The planner of K then builds what it says and decides nothing: no all-gather of
///   descriptions. A gateway describes a query on one worker and gives every worker the answer.
void register_worker_control_functions(duckdb::DatabaseInstance& instance);

/// Records that this process's exchange connected to its peers, or that it was set up as a
/// gateway's only worker: it cannot serve another set of workers after.
void note_exchange_joined() noexcept;

}  // namespace sirius::exchange
