// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "transparent/paimon_trace.hpp"

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/paimon/append_scan.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/table_scan/owned_arrow_scan.hpp"
#include "transparent/read_view_registry.hpp"
#include "yyjson.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace sirius::transparent {
namespace {
using namespace duckdb_yyjson;
template <class Add>
void write(char const* event, uint64_t query, Add add)
{
  auto path = std::getenv("SIRIUS_PAIMON_TRACE");
  if (!path || !*path) return;
  std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> doc(yyjson_mut_doc_new(nullptr),
                                                                      yyjson_mut_doc_free);
  auto d    = doc.get();
  auto root = yyjson_mut_obj(d);
  yyjson_mut_doc_set_root(d, root);
  if (!yyjson_mut_obj_add_str(d, root, "event", event) ||
      !yyjson_mut_obj_add_uint(d, root, "pid", static_cast<uint64_t>(::getpid())) ||
      !yyjson_mut_obj_add_uint(d, root, "query_id", query) || !add(d, root))
    throw std::bad_alloc();
  std::unique_ptr<char, decltype(&std::free)> line(yyjson_mut_write(d, 0, nullptr), std::free);
  paimon_trace::append(path, line.get());
}
}  // namespace
void paimon_trace::append(char const* path, char const* line)
{
  if (!line) throw std::bad_alloc();
  // Append JSON and its delimiter together, including for records larger
  // than an iostream buffer. Retrying a short write could split a record.
  auto size     = std::strlen(line);
  char newline  = '\n';
  iovec parts[] = {{const_cast<char*>(line), size}, {&newline, 1}};
  // A FIFO must not wait for a reader during query execution or teardown.
  auto fd = ::open(
    path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW | O_NOCTTY, 0600);
  if (fd < 0) throw std::runtime_error("Cannot open Paimon execution trace");
  struct stat status{};
  if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
    ::close(fd);
    throw std::runtime_error("Paimon execution trace requires a regular file");
  }
  ssize_t written;
  do {
    written = ::writev(fd, parts, 2);
  } while (written < 0 && errno == EINTR);
  if (::close(fd) || written < 0 || static_cast<size_t>(written) != size + 1)
    throw std::runtime_error("Cannot write Paimon execution trace");
}
void paimon_trace::flush_binds()
{
  if (pending_binds.empty()) return;
  auto path = std::getenv("SIRIUS_PAIMON_TRACE");
  if (path && *path) {
    for (auto const& line : pending_binds)
      append(path, line.c_str());
  }
  pending_binds.clear();
}
std::shared_ptr<paimon_trace> trace_of(op::sirius_physical_operator const& root)
{
  if (auto scan = dynamic_cast<op::scan::sirius_gpu_scan_operator const*>(&root)) {
    if (auto const& registry = scan->read_views()) return registry->paimon_events;
  }
  for (auto const& child : root.children)
    if (child)
      if (auto found = trace_of(*child)) return found;
  return {};
}
void paimon_trace::consume(op::scan::gpu_ingestible const& source,
                           op::scan::scan_info const* input,
                           uint64_t rows,
                           uint64_t batch_id)
{
  using namespace op::scan;
  auto identity = paimon_parquet::append_scan_identity(source);
  if (dynamic_cast<owned_arrow_scan_info const*>(input)) ++arrow;
  if (dynamic_cast<duckdb_native_ingestible_table_info const*>(&source.table_info())) ++native;
  auto group = input ? paimon_parquet::append_identity(*input) : std::nullopt;
  if (!identity || !group || group->snapshot_id != identity->second ||
      group->scan_id != identity->first || (group->raw_dv && group->merge) || rows > group->rows) {
    ++other;
    return;
  }
  // RAW selection precedes cuDF filtering. Only the decoded group proves
  // how many rows this batch must deliver, including a fully pruned group.
  if (!group->raw_dv && !group->merge && paimon_parquet::take_raw_decoded_rows(*input) != rows) {
    ++other;
    return;
  }
  ++raw;
  write("consume", query, [&](auto doc, auto root) {
    return yyjson_mut_obj_add_uint(doc, root, "scan_id", identity->first) &&
           yyjson_mut_obj_add_sint(doc, root, "snapshot_id", identity->second) &&
           yyjson_mut_obj_add_uint(doc, root, "split_index", group->split_index) &&
           yyjson_mut_obj_add_uint(doc, root, "first_file", group->first_file) &&
           yyjson_mut_obj_add_uint(doc, root, "files", group->files) &&
           yyjson_mut_obj_add_uint(doc, root, "contract", group->contract) &&
           yyjson_mut_obj_add_uint(doc, root, "unit", group->unit) &&
           yyjson_mut_obj_add_uint(doc, root, "batch_id", batch_id) &&
           yyjson_mut_obj_add_str(doc, root, "operator", "GPU_SCAN") &&
           yyjson_mut_obj_add_str(doc, root, "input", "scheduled_group") &&
           yyjson_mut_obj_add_uint(doc, root, "rows", rows);
  });
}
void paimon_trace::complete(std::string const& sql, uint64_t rows, bool replayed) const
{
  write("complete", query, [&](auto doc, auto root) {
    auto array = yyjson_mut_obj_add_arr(doc, root, "budgets");
    if (!array) return false;
    for (auto const& observe : budgets)
      if (!observe(doc, array)) return false;
    return yyjson_mut_obj_add_uint(doc, root, "execution_id", execution) &&
           yyjson_mut_obj_add_str(doc, root, "sql", sql.c_str()) &&
           yyjson_mut_obj_add_bool(doc, root, "gpu", !replayed && raw.load() > 0) &&
           yyjson_mut_obj_add_uint(doc, root, "rows", rows) &&
           yyjson_mut_obj_add_uint(doc, root, "fallbacks", static_cast<uint64_t>(replayed)) &&
           yyjson_mut_obj_add_uint(
             doc, root, "cpu_scans", native.load() + static_cast<uint64_t>(replayed)) &&
           yyjson_mut_obj_add_uint(doc, root, "raw_batches", raw.load()) &&
           yyjson_mut_obj_add_uint(doc, root, "non_raw_batches", other.load()) &&
           yyjson_mut_obj_add_uint(doc, root, "arrow_imports", arrow.load());
  });
}
}  // namespace sirius::transparent
#endif
