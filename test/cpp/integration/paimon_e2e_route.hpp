// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "paimon_evidence.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace paimon_q {
namespace {
std::uint64_t route_number(std::string_view text, char const* field)
{
  std::uint64_t value{};
  auto const end          = text.data() + text.size();
  auto const [ptr, error] = std::from_chars(text.data(), end, value);
  if (error == std::errc::result_out_of_range)
    throw std::runtime_error(std::string(field) + " exceeds uint64");
  if (error != std::errc{} || ptr != end || (text.size() > 1 && text.front() == '0'))
    throw std::runtime_error(std::string("Noncanonical ") + field);
  return value;
}

std::string uuid_text(std::string const& text)
{
  if (text.size() != 36) throw std::runtime_error("Quent UUID malformed");
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (i == 8 || i == 13 || i == 18 || i == 23) {
      if (text[i] != '-') throw std::runtime_error("Quent UUID malformed");
    } else if (!((text[i] >= '0' && text[i] <= '9') || (text[i] >= 'a' && text[i] <= 'f')))
      throw std::runtime_error("Quent UUID malformed");
  }
  if (text == "00000000-0000-0000-0000-000000000000")
    throw std::runtime_error("Quent nil identity");
  return text;
}

std::string qref(qjson::yyjson_val* value) { return uuid_text(qstring(qfield(value, "target"))); }

struct quent_event {
  std::shared_ptr<qjson::yyjson_doc> document;
  std::string entity, id, kind;
  std::uint64_t timestamp;
  qjson::yyjson_val* body;
};

std::vector<quent_event> parse_quent(std::map<std::string, std::string> const& streams)
{
  std::vector<quent_event> events;
  for (auto const& [entity, bytes] : streams) {
    if (bytes.empty() || bytes.back() != '\n') throw std::runtime_error("Incomplete Quent stream");
    std::size_t begin = 0;
    while (begin < bytes.size()) {
      auto const end = bytes.find('\n', begin);
      auto document  = std::shared_ptr<qjson::yyjson_doc>(
        qjson::yyjson_read(bytes.data() + begin, end - begin, 0), qjson::yyjson_doc_free);
      if (!document) throw std::runtime_error("Invalid Quent JSON");
      auto* root = qjson::yyjson_doc_get_root(document.get());
      unique_json_keys(root);
      auto* data = qfield(root, "data");
      if (!qjson::yyjson_is_obj(data) || qjson::yyjson_obj_size(data) != 1)
        throw std::runtime_error("Quent enum payload missing");
      auto iterator = qjson::yyjson_obj_iter_with(data);
      auto* key     = qjson::yyjson_obj_iter_next(&iterator);
      events.push_back({document,
                        entity,
                        uuid_text(qstring(qfield(root, "id"))),
                        qstring(key),
                        quint(qfield(root, "timestamp")),
                        qjson::yyjson_obj_iter_get_val(key)});
      begin = end + 1;
    }
  }
  return events;
}

std::set<std::uint64_t> require_successful_gpu_work(std::vector<quent_event> const& events,
                                                    std::string const& query,
                                                    std::string const& pipeline,
                                                    std::uint64_t scan_operator,
                                                    std::uint64_t result_collector,
                                                    std::uint64_t executing,
                                                    std::uint64_t finished,
                                                    std::set<std::uint64_t> const& pool_devices,
                                                    std::uint64_t expected_task_starts,
                                                    std::uint64_t process_id)
{
  uuid_text(query);
  uuid_text(pipeline);
  auto one = [&](
               char const* entity, std::string const& id, char const* kind) -> quent_event const& {
    quent_event const* found = nullptr;
    for (auto const& e : events) {
      if (e.entity != entity || e.id != id || e.kind != kind) continue;
      if (found) throw std::runtime_error("Ambiguous Quent owner declaration");
      found = &e;
    }
    if (!found) throw std::runtime_error("Quent owner declaration missing");
    return *found;
  };
  auto const& init = one("Query", query, "Init");
  auto const& query_group =
    one("QueryGroup", qref(qfield(init.body, "query_group_id")), "Declaration");
  if (query_group.timestamp > init.timestamp)
    throw std::runtime_error("Quent query group declared after measured Query Init");
  auto const& engine = one("Engine", qref(qfield(query_group.body, "engine_id")), "Init");
  if (engine.timestamp > query_group.timestamp)
    throw std::runtime_error("Quent engine declared after its measured Query group");
  auto const& op   = one("Operator", pipeline, "Declaration");
  auto const& plan = one("Plan", qref(qfield(op.body, "plan_id")), "Declaration");
  if (qref(qfield(plan.body, "query_id")) != query)
    throw std::runtime_error("Quent pipeline belongs to another query");
  if (op.timestamp < executing || plan.timestamp < executing || op.timestamp > finished ||
      plan.timestamp > finished)
    throw std::runtime_error("Quent plan or pipeline outside measured Query execution");
  auto const plan_worker = qref(qfield(plan.body, "worker_id"));
  std::map<std::string, std::vector<quent_event const*>> tasks;
  for (auto const& e : events)
    if (e.entity == "Task") tasks[e.id].push_back(&e);
  std::map<std::string, std::uint64_t> batch_births, batch_deaths;
  std::map<std::uint64_t, quent_event const*> constructed_batches;
  for (auto const& event : events) {
    if (event.entity != "DataBatch") continue;
    if (event.kind == "Destructed") {
      if (!batch_deaths.emplace(event.id, event.timestamp).second)
        throw std::runtime_error("Duplicate batch destruction");
      continue;
    }
    if (event.kind != "Constructed") continue;
    if (!batch_births.emplace(event.id, event.timestamp).second)
      throw std::runtime_error("Duplicate batch creation");
    if (qref(qfield(event.body, "producer_pipeline_id")) != pipeline)
      throw std::runtime_error("Another data batch producer in isolated telemetry");
    auto const id = quint(qfield(event.body, "data_batch_id"));
    if (quint(qfield(event.body, "seq")) != 0 || !constructed_batches.emplace(id, &event).second)
      throw std::runtime_error("Ambiguous measured pipeline data batch");
  }
  if (batch_births.size() != batch_deaths.size())
    throw std::runtime_error("Unbalanced batch lifetime");
  for (auto const& [id, birth] : batch_births) {
    auto death = batch_deaths.find(id);
    if (death == batch_deaths.end() || death->second < birth || death->second > finished)
      throw std::runtime_error("Invalid batch lifetime");
  }
  std::size_t observed_tasks = 0;
  std::set<std::uint64_t> scan_devices, collected_batches;
  // Public model.yaml FSM. Unknown/invalid transitions fail closed.
  std::map<std::string, std::set<std::string>> const transitions{
    {"Created", {"Queued", "Finalizing"}},
    {"Queued", {"Routing", "Reserving", "Finalizing"}},
    {"Routing", {"Queued", "Reserving", "Finalizing"}},
    {"Reserving", {"Downgrading", "Preparing", "Finalizing"}},
    {"Downgrading", {"Preparing", "Finalizing"}},
    {"Preparing", {"Computing", "Finalizing"}},
    {"Computing", {"Computing", "Finalizing"}}};
  for (auto const& [id, task] : tasks) {
    auto const& created = *task.front();
    if (created.kind != "Created") throw std::runtime_error("Quent task creation missing");
    if (qref(qfield(created.body, "pipeline_uuid")) != pipeline)
      throw std::runtime_error("Quent Task belongs to another pipeline");
    if (created.timestamp < op.timestamp || created.timestamp < plan.timestamp ||
        task.back()->timestamp > finished)
      throw std::runtime_error("Quent Task outside measured Query execution");
    ++observed_tasks;
    bool finalized     = false;
    bool collected     = false;
    std::uint64_t next = 0, previous = created.timestamp;
    std::optional<std::uint64_t> scan_computing;
    std::string previous_state, scan_executor;
    for (auto const* e : task) {
      if (finalized || quint(qfield(e->body, "seq")) != next++ || next > 65536 ||
          e->timestamp < previous || (next > 1 && e->kind == "Created"))
        throw std::runtime_error("Quent task sequence incomplete or ambiguous");
      if (!previous_state.empty() && (!transitions.contains(previous_state) ||
                                      !transitions.at(previous_state).contains(e->kind)))
        throw std::runtime_error("Invalid Quent task transition");
      previous_state = e->kind;
      previous       = e->timestamp;
      if (e->kind == "Finalizing") {
        auto* success = qfield(e->body, "success");
        if (!qjson::yyjson_is_bool(success) || !qjson::yyjson_get_bool(success))
          throw std::runtime_error("Quent task finalization failed");
        finalized = true;
      } else if (e->kind == "Queued") {
        auto* queue = qfield(e->body, "queue");
        qref(queue);
        quint(qfield(qfield(queue, "data"), "entries"));
      } else if (e->kind == "Preparing") {
        if (qstring(qfield(e->body, "target_tier")) != "GPU")
          throw std::runtime_error("Measured GPU task prepared for another tier");
        if (qstring(qfield(e->body, "origin_tier")) != "SOURCE")
          throw std::runtime_error("Fresh GPU scan must prepare from SOURCE");
        scan_executor = qref(qfield(e->body, "executor_thread"));
      } else if (e->kind == "Computing") {
        quint(qfield(e->body, "input_bytes"));
        quint(qfield(e->body, "peak_allocated_bytes"));
        auto* batches = qfield(e->body, "input_batch_ids");
        if (!qjson::yyjson_is_arr(batches))
          throw std::runtime_error("Quent input batch list missing");
        auto const operator_id = quint(qfield(e->body, "current_operator_id"));
        if (operator_id != scan_operator && operator_id != result_collector)
          throw std::runtime_error("Unexpected measured pipeline operator");
        if (operator_id == scan_operator) {
          if (qjson::yyjson_arr_size(batches) != 0)
            throw std::runtime_error("Fresh GPU scan has upstream input batch");
        } else {
          if (!scan_computing || collected || qjson::yyjson_arr_size(batches) != 1)
            throw std::runtime_error("Result Collector lacks completed scan input");
          auto const batch  = quint(qjson::yyjson_arr_get(batches, 0));
          auto const source = constructed_batches.find(batch);
          if (source == constructed_batches.end() || source->second->timestamp > e->timestamp ||
              source->second->timestamp < *scan_computing ||
              batch_deaths.at(source->second->id) < e->timestamp)
            throw std::runtime_error("Result-collector batch lacks measured pipeline provenance");
          if (!collected_batches.emplace(batch).second)
            throw std::runtime_error("Duplicate result-collector input batch");
        }
        auto* reservation = qfield(e->body, "reservation");
        qref(reservation);
        quint(qfield(qfield(reservation, "data"), "bytes"));
        auto const executor = qref(qfield(e->body, "executor_thread"));
        if (!scan_executor.empty() && executor != scan_executor)
          throw std::runtime_error("Quent Task operators report different executors");
        if (operator_id == result_collector) {
          collected = true;
          continue;
        }
        if (scan_computing) throw std::runtime_error("Repeated measured scan Computing");
        auto const& thread = one("ExecutorThread", executor, "Spawned");
        auto const& group =
          one("ThreadGroup", qref(qfield(thread.body, "group_id")), "Declaration");
        auto const& gpu =
          one("GpuDevice", qref(qfield(group.body, "gpu_device_id")), "Declaration");
        auto const device  = quint(qfield(gpu.body, "ordinal"));
        auto const& worker = one("Worker", qref(qfield(gpu.body, "worker_id")), "Init");
        if (worker.id != plan_worker || worker.id != qref(qfield(group.body, "worker_id")) ||
            qref(qfield(worker.body, "parent_engine_id")) != engine.id ||
            qstring(qfield(worker.body, "process_id")) != std::to_string(process_id) ||
            worker.timestamp < engine.timestamp || worker.timestamp > plan.timestamp ||
            device >= std::numeric_limits<std::uint32_t>::max() ||
            thread.timestamp > e->timestamp || group.timestamp > e->timestamp ||
            gpu.timestamp > e->timestamp)
          throw std::runtime_error("Quent GPU executor attribution invalid");
        scan_devices.emplace(device);
        scan_executor  = executor;
        scan_computing = e->timestamp;
      }
    }
    if (!finalized || !scan_computing || !collected)
      throw std::runtime_error("Quent Computing/finalization missing");
  }
  if (observed_tasks == 0 || observed_tasks != expected_task_starts)
    throw std::runtime_error("Quent Task count does not match independent executor starts");
  if (collected_batches.empty()) throw std::runtime_error("Result-collector inputs missing");
  if (scan_devices != pool_devices) throw std::runtime_error("GPU pool and scan devices differ");
  return collected_batches;
}

struct isolated_query_observation {
  std::uint64_t connection_id;
  std::uint64_t query_ordinal;
  std::uint64_t planning_generation;
  std::uint64_t task_starts;
  std::uint64_t process_id;
  bool authenticated_cpu_delegation;
};

using stream_reader = std::function<std::string(std::string const&)>;

class cpu_route_rejection final : public std::runtime_error {
 public:
  cpu_route_rejection()
    : std::runtime_error("Observed authenticated CPU delegation without GPU work")
  {
  }
};

struct gpu_window {
  std::uint64_t device;
  std::uint64_t execution;
  std::set<std::uint64_t> batches;
};

gpu_window require_gpu(std::string const& log,
                       std::string const& sql,
                       stream_reader const& read,
                       isolated_query_observation const& observation)
{
  std::istringstream input(log);
  std::string line, instance, connection, ordinal, window, query;
  std::string physical_pipeline_id, physical_scan, physical_collector;
  bool ended = false;
  std::optional<std::uint64_t> pool_device;
  bool pool_end = false;
  static const std::regex begin{
    R"(^QueryBegin: instance=([^ ]+) connection=([0-9]+) query=([0-9]+) SQL: (.+)$)"};
  static const std::regex window_begin{
    R"(^\[window\] begin instance=([^ ]+) connection=([0-9]+) window=([0-9]+) query=([0-9]+) outcome=-$)"};
  static const std::regex engine_query{R"(^query ([0-9]+) telemetry_query=([a-f0-9]{32})$)"};
  static const std::regex gpu_pool{
    R"(^\[gpu_pool\] GPU:([0-9]+) (QueryBegin|QueryEnd) instance=([^ ]+) connection=([0-9]+) window=([0-9]+) query=([0-9]+) allocated=([0-9]+) bytes peak=([0-9]+) bytes reserved=([0-9]+) bytes$)"};
  static const std::regex physical_pipeline{
    R"(^Pipeline #([0-9]+): GPU_SCAN \(id=([0-9]+)\) -> RESULT_COLLECTOR \(id=([0-9]+)\)$)"};
  while (std::getline(input, line)) {
    std::smatch match;
    if (std::regex_match(line, match, begin)) {
      if (match[4] == sql || match[4] == sql + ";") {
        if (!ordinal.empty()) throw std::runtime_error("Ambiguous measured SQL QueryBegin");
        if (match[2] != std::to_string(observation.connection_id) ||
            match[3] != std::to_string(observation.query_ordinal))
          throw std::runtime_error(
            "Observed connection or query ordinal differs from measured SQL");
        instance   = match[1];
        connection = match[2];
        ordinal    = match[3];
      } else {
        throw std::runtime_error("Different QueryBegin in isolated SQL capture");
      }
      continue;
    }
    if (line.starts_with("QueryBegin: instance="))
      throw std::runtime_error("Malformed measured QueryBegin");
    const bool window_record =
      line.starts_with("[window] ") || line.starts_with("[gpu_pool] GPU:") ||
      line.starts_with("Pipeline #") ||
      (line.starts_with("query ") && line.find(" telemetry_query=") != std::string::npos);
    if (line.starts_with("Native Arrow import") || line.starts_with("Paimon reader") ||
        line.starts_with("Native Arrow driver"))
      throw std::runtime_error("Host reader or Arrow import in direct SQL");
    if (ordinal.empty() || ended) {
      if (window_record) throw std::runtime_error("GPU window outside measured SQL execution");
      continue;
    }
    if (std::regex_match(line, match, window_begin)) {
      if (!window.empty() || match[1] != instance || match[2] != connection || match[4] != ordinal)
        throw std::runtime_error("Measured SQL window owner mismatch");
      window = match[3];
    } else if (std::regex_match(line, match, engine_query)) {
      if (window.empty() || match[1] != window || !query.empty() || pool_end ||
          physical_pipeline_id.empty())
        throw std::runtime_error("Numeric-to-Quent query mapping mismatch");
      auto const hex = match[2].str();
      query = uuid_text(hex.substr(0, 8) + '-' + hex.substr(8, 4) + '-' + hex.substr(12, 4) + '-' +
                        hex.substr(16, 4) + '-' + hex.substr(20));
    } else if (std::regex_match(line, match, gpu_pool)) {
      if (window.empty() || match[3] != instance || match[4] != connection || match[5] != window ||
          match[6] != ordinal)
        throw std::runtime_error("Production pool record belongs to another window");
      auto const device = route_number(match[1].str(), "GPU pool device");
      route_number(match[7].str(), "GPU pool allocated");
      route_number(match[8].str(), "GPU pool peak");
      route_number(match[9].str(), "GPU pool reserved");
      if (match[2] == "QueryBegin") {
        if (!query.empty() || pool_device)
          throw std::runtime_error("GPU pool begin is out of order or duplicated");
        pool_device = device;
      } else {
        if (query.empty() || pool_end || pool_device != device)
          throw std::runtime_error("GPU pool end lacks a matching begin");
        if (match[7] != "0" || match[9] != "0")
          throw std::runtime_error("Unreleased GPU pool bytes at QueryEnd");
        if (match[8] == "0") throw std::runtime_error("Zero GPU pool peak bytes at QueryEnd");
        pool_end = true;
      }
    } else if (std::regex_match(line, match, physical_pipeline)) {
      if (window.empty() || !pool_device || !query.empty() || pool_end ||
          !physical_pipeline_id.empty())
        throw std::runtime_error("Expected one production GPU scan pipeline");
      physical_pipeline_id = match[1].str();
      physical_scan        = match[2].str();
      physical_collector   = match[3].str();
    } else if (line.starts_with("[window] end ")) {
      auto const expected = "[window] end instance=" + instance + " connection=" + connection +
                            " window=" + window + " query=" + ordinal + " outcome=ok";
      if (window.empty() || line != expected)
        throw std::runtime_error("Measured GPU window did not end successfully");
      ended = true;
    } else if (window_record) {
      throw std::runtime_error("Malformed measured GPU window or Quent mapping");
    }
  }
  if (observation.authenticated_cpu_delegation) {
    if (ordinal.empty()) throw std::runtime_error("Missing measured SQL for CPU delegation");
    if (!window.empty() || observation.task_starts != 0 || !read("Query").empty() ||
        !read("Task").empty() || !read("DataBatch").empty())
      throw std::runtime_error("CPU delegation conflicts with GPU evidence");
    throw cpu_route_rejection();
  }
  if (query.empty() || !ended || !pool_device || !pool_end)
    throw std::runtime_error("Incomplete measured GPU window");
  std::map<std::string, std::string> streams;
  for (auto const* name : {"Query",
                           "Plan",
                           "Operator",
                           "Task",
                           "ExecutorThread",
                           "ThreadGroup",
                           "GpuDevice",
                           "QueryGroup",
                           "Worker",
                           "Engine",
                           "DataBatch"}) {
    streams.emplace(name, read(name));
  }
  auto const events = parse_quent(streams);
  std::vector<quent_event const*> lifecycle;
  std::string plan;
  for (auto const& event : events) {
    if (event.entity == "Query") {
      if (event.id != query) throw std::runtime_error("Another Query in isolated telemetry");
      lifecycle.push_back(&event);
    }
    if (event.entity == "Plan" && event.kind == "Declaration") {
      if (!plan.empty() || qref(qfield(event.body, "query_id")) != query)
        throw std::runtime_error("Expected one Plan owned by the measured Query");
      plan = event.id;
    }
  }
  std::array<std::string_view, 4> const phase{"Init", "Planning", "Executing", "Finished"};
  if (lifecycle.size() != phase.size() || plan.empty())
    throw std::runtime_error("Incomplete measured Query lifecycle or plan");
  for (std::size_t i = 0; i < phase.size(); ++i) {
    if (lifecycle[i]->kind != phase[i] || quint(qfield(lifecycle[i]->body, "seq")) != i ||
        (i > 0 && lifecycle[i - 1]->timestamp > lifecycle[i]->timestamp))
      throw std::runtime_error("Malformed measured Query lifecycle");
  }
  std::string pipeline;
  std::uint64_t scan_index = 0, collector_index = 0;
  static const std::regex scan{R"(^GPU_SCAN\(([0-9]+)\) -> RESULT_COLLECTOR\(([0-9]+)\)$)"};
  for (auto const& event : events) {
    if (event.entity != "Operator" || event.kind != "Declaration") continue;
    if (!pipeline.empty() || qref(qfield(event.body, "plan_id")) != plan)
      throw std::runtime_error("Expected one pipeline owned by the measured Plan");
    auto const label = qstring(qfield(event.body, "label"));
    std::smatch match;
    if (!std::regex_match(label, match, scan))
      throw std::runtime_error("Expected GPU_SCAN to RESULT_COLLECTOR pipeline");
    if (physical_pipeline_id.empty() ||
        qstring(qfield(event.body, "type_name")) != "Pipeline Id " + physical_pipeline_id ||
        match[1] != physical_scan || match[2] != physical_collector)
      throw std::runtime_error("Quent operators differ from the production GPU pipeline");
    pipeline        = event.id;
    scan_index      = route_number(match[1].str(), "scan index");
    collector_index = route_number(match[2].str(), "collector index");
  }
  if (pipeline.empty() || scan_index == collector_index)
    throw std::runtime_error("Measured Query GPU scan pipeline missing");
  auto batches = require_successful_gpu_work(events,
                                             query,
                                             pipeline,
                                             scan_index,
                                             collector_index,
                                             lifecycle[2]->timestamp,
                                             lifecycle[3]->timestamp,
                                             {*pool_device},
                                             observation.task_starts,
                                             observation.process_id);
  return {*pool_device, route_number(window, "execution window"), std::move(batches)};
}

}  // namespace
}  // namespace paimon_q
