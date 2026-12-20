// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "utils/parquet_fixture_utils.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::test::lake_peer {

// Private 0700 directory outside scratch_dir that retains each peer's complete live event stream,
// startup metadata, checked final quiescence cut and backend log-characterization receipts across
// both normal completion and stack unwinding. Set SIRIUS_L3_TRANSCRIPT_DIR to collect under OUT.
inline std::filesystem::path const& transcript_archive_dir()
{
  static std::filesystem::path const root = [] {
    std::filesystem::path chosen;
    if (auto const* env = std::getenv("SIRIUS_L3_TRANSCRIPT_DIR"); env != nullptr && *env != '\0') {
      chosen = std::filesystem::path(env);
    } else {
      chosen = std::filesystem::temp_directory_path() /
               ("sirius_l3_peer_transcripts_" + std::to_string(::getpid()));
    }
    std::error_code ec;
    std::filesystem::create_directories(chosen, ec);
    if (ec || !std::filesystem::is_directory(chosen)) {
      throw std::runtime_error("failed to create peer transcript archive directory: " +
                               chosen.string());
    }
    if (::chmod(chosen.c_str(), S_IRWXU) != 0) {
      throw std::runtime_error("failed to chmod 0700 peer transcript archive directory: " +
                               chosen.string());
    }
    return chosen;
  }();
  return root;
}

struct paired_exchange {
  std::uint64_t id         = 0;
  std::uint64_t generation = 0;
  std::string method;
  std::string kind;
  std::string path;
  std::string range;
  std::string if_match;
  std::string object_tag;
  std::string response_tag;
  bool tag_mutated = false;
  std::string content_range;
  std::size_t content_length = 0;
  std::size_t object_bytes   = 0;
  int status                 = 0;
  std::size_t expected_bytes = 0;
  std::size_t sent_bytes     = 0;
  bool bytes_exact           = false;
  bool complete              = false;
  bool disconnected          = false;
  std::string error;
};

struct transcript_snapshot {
  std::uint64_t synced_last_id    = 0;
  std::size_t synced_events_bytes = 0;
  std::string metadata_json;
  std::filesystem::path archived_meta;
  std::filesystem::path archived_events;
  std::filesystem::path archived_final;
  std::vector<paired_exchange> exchanges;
};

namespace detail {

// Full-token unsigned decimal parser (no leading sign, no whitespace, no trailing characters).
template <std::unsigned_integral UInt>
inline UInt parse_exact_uint(std::string_view token, char const* label = "numeric field")
{
  if (token.empty()) { throw std::runtime_error(std::string("empty ") + label); }
  for (char const c : token) {
    if (c < '0' || c > '9') {
      throw std::runtime_error(std::string("non-digit character in ") + label + ": " +
                               std::string(token));
    }
  }
  UInt value           = 0;
  auto const [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value, 10);
  if (ec != std::errc{} || ptr != token.data() + token.size()) {
    throw std::runtime_error(std::string("invalid or overflowing ") + label + ": " +
                             std::string(token));
  }
  return value;
}

inline int parse_exact_http_status(std::string_view token)
{
  auto const code = parse_exact_uint<unsigned>(token, "HTTP status");
  if (code < 100u || code > 599u) {
    throw std::runtime_error("out-of-range HTTP status: " + std::string(token));
  }
  return static_cast<int>(code);
}

inline std::map<std::string, std::string> parse_flat_json_object(std::string_view line)
{
  auto skip_ws = [&](std::size_t& i) {
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])) != 0) {
      ++i;
    }
  };
  auto parse_string = [&](std::size_t& i) -> std::string {
    if (i >= line.size() || line[i] != '"') {
      throw std::runtime_error("peer event JSON expected string");
    }
    ++i;
    std::string out;
    while (i < line.size()) {
      char const c = line[i++];
      if (c == '"') return out;
      if (c == '\\') {
        if (i >= line.size()) throw std::runtime_error("peer event JSON truncated escape");
        char const e = line[i++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: throw std::runtime_error("peer event JSON unsupported escape");
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("peer event JSON unterminated string");
  };

  std::size_t i = 0;
  skip_ws(i);
  if (i >= line.size() || line[i] != '{') {
    throw std::runtime_error("peer event JSON expected '{'");
  }
  ++i;
  std::map<std::string, std::string> fields;
  skip_ws(i);
  if (i < line.size() && line[i] == '}') {
    ++i;
    skip_ws(i);
    if (i != line.size()) throw std::runtime_error("peer event JSON trailing bytes");
    return fields;
  }
  while (i < line.size()) {
    skip_ws(i);
    auto key = parse_string(i);
    skip_ws(i);
    if (i >= line.size() || line[i] != ':') {
      throw std::runtime_error("peer event JSON expected ':'");
    }
    ++i;
    skip_ws(i);
    if (i >= line.size()) throw std::runtime_error("peer event JSON missing value");
    std::string val;
    if (line[i] == '"') {
      val = parse_string(i);
    } else {
      std::size_t const start = i;
      while (i < line.size() && line[i] != ',' && line[i] != '}' &&
             std::isspace(static_cast<unsigned char>(line[i])) == 0) {
        ++i;
      }
      if (i == start) throw std::runtime_error("peer event JSON empty primitive");
      val.assign(line.substr(start, i - start));
    }
    if (!fields.emplace(std::move(key), std::move(val)).second) {
      throw std::runtime_error("peer event JSON duplicate field");
    }
    skip_ws(i);
    if (i < line.size() && line[i] == ',') {
      ++i;
      continue;
    }
    if (i < line.size() && line[i] == '}') {
      ++i;
      skip_ws(i);
      if (i != line.size()) throw std::runtime_error("peer event JSON trailing bytes");
      return fields;
    }
    throw std::runtime_error("peer event JSON expected ',' or '}'");
  }
  throw std::runtime_error("peer event JSON unterminated object");
}

inline std::string const& require_field(std::map<std::string, std::string> const& fields,
                                        char const* key)
{
  auto const it = fields.find(key);
  if (it == fields.end()) {
    throw std::runtime_error(std::string("peer event missing required field: ") + key);
  }
  return it->second;
}

inline bool parse_bool_token(std::string const& token)
{
  if (token == "true") return true;
  if (token == "false") return false;
  throw std::runtime_error("peer event invalid boolean: " + token);
}

inline int remaining_timeout_ms(std::chrono::steady_clock::time_point deadline)
{
  auto const now = std::chrono::steady_clock::now();
  if (now >= deadline) return 0;
  auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
  return static_cast<int>(std::min<long long>(ms, 6000));
}

inline std::string read_file_checked(std::filesystem::path const& path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("missing required peer archive file: " + path.string());
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  if (in.bad()) { throw std::runtime_error("failed reading peer archive file: " + path.string()); }
  return buf.str();
}

inline void write_private_file_checked(std::filesystem::path const& path, std::string_view text)
{
  int const fd =
    ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, static_cast<mode_t>(S_IRUSR | S_IWUSR));
  if (fd < 0) {
    throw std::runtime_error("failed to create exclusive private peer file: " + path.string());
  }
  std::size_t written = 0;
  while (written < text.size()) {
    auto const n = ::write(fd, text.data() + written, text.size() - written);
    if (n < 0) {
      if (errno == EINTR) continue;
      int const saved = errno;
      (void)::close(fd);
      throw std::runtime_error("failed writing private peer file (" + std::to_string(saved) +
                               "): " + path.string());
    }
    if (n == 0) {
      (void)::close(fd);
      throw std::runtime_error("short write on private peer file: " + path.string());
    }
    written += static_cast<std::size_t>(n);
  }
  if (::fsync(fd) != 0) {
    int const saved = errno;
    (void)::close(fd);
    throw std::runtime_error("failed fsync on private peer file (" + std::to_string(saved) +
                             "): " + path.string());
  }
  if (::close(fd) != 0) {
    throw std::runtime_error("failed closing private peer file: " + path.string());
  }
}

}  // namespace detail

class server {
 public:
  struct startup_test_options {
    std::filesystem::path archive_prefix;
    unsigned instance_id = 0;
    int poll_timeout_ms  = 10000;
    std::string python_snippet;
    void (*after_port_parsed)() = nullptr;
    pid_t* spawned_pid_out      = nullptr;
  };

  server(std::string const& file, std::string const& tag, std::string extra_path = {})
    : extra_path_(std::move(extra_path)),
      instance_id_(next_instance_id()),
      archive_prefix_(transcript_archive_dir() /
                      ("peer-" + std::to_string(::getpid()) + "-" + std::to_string(instance_id_)))
  {
    start_process(file, tag, startup_test_options{});
  }

  server(std::string const& file,
         std::string const& tag,
         startup_test_options opts,
         std::string extra_path = {})
    : extra_path_(std::move(extra_path)),
      instance_id_(opts.instance_id),
      archive_prefix_(opts.archive_prefix)
  {
    if (archive_prefix_.empty()) {
      throw std::invalid_argument("startup_test_options requires a private archive_prefix");
    }
    start_process(file, tag, opts);
  }

  ~server() noexcept { stop_best_effort(); }
  server(server const&)            = delete;
  server& operator=(server const&) = delete;

  std::string const& endpoint() const noexcept { return endpoint_; }
  std::string const& authority() const noexcept { return authority_; }
  std::uint64_t generation() const noexcept { return generation_; }

  // Synchronizes via bounded /__peer_sync__ to obtain a stable (last_id, events_bytes) cut, then
  // reads and validates ONLY the committed [0, events_bytes) prefix (never reading live bytes past
  // the cut). If already finalized, returns the verified final snapshot.
  transcript_snapshot snapshot() const
  {
    if (finalized_) return final_snapshot_;
    auto const cut = sync_inflight_handlers();
    return parse_committed_prefix(cut.last_id, cut.events_bytes, /*require_exact_eof=*/false);
  }

  // Bounded completion barrier for a fresh, otherwise idle REST pool's asynchronous warm-up LISTs
  // before the first object open: waits until at least expected_warmups new exchanges and
  // target_total_warmups warm-ups have settled with inflight==0, then validates that the slice
  // (prev_cut_id, synced_last_id] consists of exact expected_warmups complete, non-disconnected
  // warm-up LISTs against expected_bucket_path.
  transcript_snapshot wait_for_warmups_since(std::uint64_t prev_cut_id,
                                             std::size_t expected_warmups,
                                             std::size_t target_total_warmups,
                                             std::string_view expected_bucket_path) const
  {
    if (finalized_) { throw std::runtime_error("cannot wait for warmups on a finalized peer"); }
    if (expected_warmups == 0) { throw std::invalid_argument("expected_warmups must be positive"); }
    auto const min_last_id = prev_cut_id + static_cast<std::uint64_t>(expected_warmups);
    auto const cut         = sync_inflight_handlers(min_last_id, target_total_warmups);
    auto snap = parse_committed_prefix(cut.last_id, cut.events_bytes, /*require_exact_eof=*/false);
    if (snap.synced_last_id != min_last_id) {
      throw std::runtime_error("unexpected pre-open traffic during warmup barrier: expected cut " +
                               std::to_string(min_last_id) + ", got " +
                               std::to_string(snap.synced_last_id));
    }
    for (std::size_t idx = static_cast<std::size_t>(prev_cut_id); idx < snap.exchanges.size();
         ++idx) {
      auto const& ex = snap.exchanges[idx];
      if (ex.kind != "warmup" || ex.method != "GET" || ex.path != expected_bucket_path ||
          !ex.range.empty() || !ex.if_match.empty() || ex.status != 200 || ex.expected_bytes == 0 ||
          ex.content_length != ex.expected_bytes || ex.sent_bytes != ex.expected_bytes ||
          !ex.bytes_exact || !ex.complete || ex.disconnected || !ex.error.empty()) {
        throw std::runtime_error("invalid or incomplete warmup exchange at id " +
                                 std::to_string(ex.id) + " (kind=" + ex.kind +
                                 ", status=" + std::to_string(ex.status) +
                                 ", complete=" + (ex.complete ? "1" : "0") +
                                 ", disconnected=" + (ex.disconnected ? "1" : "0") + ")");
      }
    }
    return snap;
  }

  // Checked normal-completion boundary for every peer user: quiesces handlers, reaps the child,
  // verifies the reaped events.jsonl file size equals the last committed byte extent (zero lost or
  // unparsed tail), writes an exclusive 0600 .final.json receipt, and reads it back.
  transcript_snapshot const& finalize()
  {
    if (finalized_) return final_snapshot_;
    if (child_ <= 0) { throw std::runtime_error("peer child is not running at finalize()"); }
    auto const cut        = sync_inflight_handlers();
    bool const clean_reap = terminate_and_reap_child();
    if (!clean_reap) { throw std::runtime_error("peer child required SIGKILL during finalize()"); }
    auto verified =
      parse_committed_prefix(cut.last_id, cut.events_bytes, /*require_exact_eof=*/true);

    std::ostringstream js;
    js << "{\"instance_id\":" << instance_id_ << ",\"synced_cleanly\":true"
       << ",\"reaped_cleanly\":true"
       << ",\"final_last_id\":" << cut.last_id << ",\"events_bytes\":" << cut.events_bytes << "}\n";
    auto const final_p = archived_final_path();
    detail::write_private_file_checked(final_p, js.str());

    // Read back and verify the written .final.json receipt against the confirmed IDs and extent.
    auto const final_raw    = detail::read_file_checked(final_p);
    auto const final_fields = detail::parse_flat_json_object(final_raw);
    if (detail::parse_exact_uint<unsigned>(detail::require_field(final_fields, "instance_id"),
                                           "instance_id") != instance_id_ ||
        !detail::parse_bool_token(detail::require_field(final_fields, "synced_cleanly")) ||
        !detail::parse_bool_token(detail::require_field(final_fields, "reaped_cleanly")) ||
        detail::parse_exact_uint<std::uint64_t>(
          detail::require_field(final_fields, "final_last_id"), "final_last_id") != cut.last_id ||
        detail::parse_exact_uint<std::size_t>(detail::require_field(final_fields, "events_bytes"),
                                              "events_bytes") != cut.events_bytes) {
      throw std::runtime_error("peer final.json readback mismatch: " + final_p.string());
    }

    final_snapshot_ = std::move(verified);
    finalized_      = true;
    return final_snapshot_;
  }

  std::uint64_t max_completed_id() const { return snapshot().synced_last_id; }

  std::size_t probes() const
  {
    auto const snap = snapshot();
    std::size_t n   = 0;
    for (auto const& ex : snap.exchanges) {
      if (ex.kind == "probe") ++n;
    }
    return n;
  }

  bool body_get(std::string const& match, std::string const& observed, int status) const
  {
    auto const snap = snapshot();
    for (auto const& row : snap.exchanges) {
      if (row.kind == "data" && row.if_match == match && row.object_tag == observed &&
          row.status == status && row.range.starts_with("bytes=") && row.complete &&
          row.bytes_exact && !row.disconnected) {
        return true;
      }
    }
    return false;
  }

  void publish(std::string const& file, std::string const& tag, int body_status = 206)
  {
    write_manifest(file, tag, body_status, "inherit", "", true, false);
  }

  void publish_response_tag_omitted(std::string const& file, std::string const& tag)
  {
    write_manifest(file, tag, 206, "omit", "", true, false);
  }

  void publish_response_tag_replaced(std::string const& file,
                                     std::string const& tag,
                                     std::string const& response_tag)
  {
    write_manifest(file, tag, 206, "replace", response_tag, true, false);
  }

  void publish_retry_once(std::string const& file, std::string const& tag)
  {
    write_manifest(file, tag, 206, "inherit", "", true, true);
  }

 private:
  struct sync_cut {
    std::uint64_t last_id    = 0;
    std::size_t events_bytes = 0;
  };

  static unsigned next_instance_id() noexcept
  {
    static std::atomic<unsigned> seq{0};
    return seq.fetch_add(1, std::memory_order_relaxed) + 1;
  }

  std::filesystem::path archived_meta_path() const
  {
    return std::filesystem::path(archive_prefix_.string() + ".meta.json");
  }

  std::filesystem::path archived_events_path() const
  {
    return std::filesystem::path(archive_prefix_.string() + ".events.jsonl");
  }

  std::filesystem::path archived_final_path() const
  {
    return std::filesystem::path(archive_prefix_.string() + ".final.json");
  }

  transcript_snapshot parse_committed_prefix(std::uint64_t synced_cut,
                                             std::size_t committed_bytes,
                                             bool require_exact_eof) const
  {
    transcript_snapshot out;
    out.synced_last_id      = synced_cut;
    out.synced_events_bytes = committed_bytes;
    out.archived_meta       = archived_meta_path();
    out.archived_events     = archived_events_path();
    out.archived_final      = archived_final_path();

    out.metadata_json      = detail::read_file_checked(out.archived_meta);
    auto const meta_fields = detail::parse_flat_json_object(out.metadata_json);
    if (detail::parse_exact_uint<unsigned>(detail::require_field(meta_fields, "backlog_requested"),
                                           "backlog_requested") != 4096u) {
      throw std::runtime_error("peer meta.json did not record backlog_requested=4096");
    }

    std::error_code size_ec;
    auto const actual_file_bytes = std::filesystem::file_size(out.archived_events, size_ec);
    if (size_ec) {
      throw std::runtime_error("failed stating archived peer events.jsonl: " +
                               out.archived_events.string());
    }
    if (actual_file_bytes < committed_bytes) {
      throw std::runtime_error("archived peer events.jsonl shorter than committed byte extent");
    }
    if (require_exact_eof && actual_file_bytes != committed_bytes) {
      throw std::runtime_error("archived peer events.jsonl has unconfirmed tail bytes after reap");
    }
    if ((synced_cut == 0) != (committed_bytes == 0)) {
      throw std::runtime_error("inconsistent (last_id, events_bytes) cut on peer snapshot");
    }

    std::string prefix_buf(committed_bytes, '\0');
    if (committed_bytes > 0) {
      std::ifstream in(out.archived_events, std::ios::binary);
      if (!in.is_open()) { throw std::runtime_error("missing archived peer events.jsonl"); }
      in.read(prefix_buf.data(), static_cast<std::streamsize>(committed_bytes));
      if (in.bad() || static_cast<std::size_t>(in.gcount()) != committed_bytes) {
        throw std::runtime_error("short read of committed prefix from peer events.jsonl");
      }
      if (prefix_buf.back() != '\n') {
        throw std::runtime_error("committed prefix of peer events.jsonl does not end at newline");
      }
    }

    struct partial_pair {
      bool has_start = false;
      bool has_done  = false;
      paired_exchange record;
    };
    std::map<std::uint64_t, partial_pair> by_id;
    std::size_t cursor = 0;
    while (cursor < prefix_buf.size()) {
      auto const nl = prefix_buf.find('\n', cursor);
      if (nl == std::string::npos) {
        throw std::runtime_error("unterminated line in committed peer events prefix");
      }
      std::string_view line(prefix_buf.data() + cursor, nl - cursor);
      cursor = nl + 1;
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      if (line.empty()) throw std::runtime_error("blank line in archived peer events.jsonl");

      auto const fields = detail::parse_flat_json_object(line);
      auto const id =
        detail::parse_exact_uint<std::uint64_t>(detail::require_field(fields, "id"), "id");
      if (id == 0 || id > synced_cut) {
        throw std::runtime_error("out-of-bounds request id inside committed events prefix");
      }
      auto const& phase = detail::require_field(fields, "phase");
      auto& slot        = by_id[id];
      if (phase == "start") {
        if (slot.has_start) throw std::runtime_error("duplicate start event for request id");
        slot.has_start         = true;
        slot.record.id         = id;
        slot.record.generation = detail::parse_exact_uint<std::uint64_t>(
          detail::require_field(fields, "generation"), "generation");
        slot.record.method     = detail::require_field(fields, "method");
        slot.record.kind       = detail::require_field(fields, "kind");
        slot.record.path       = detail::require_field(fields, "path");
        slot.record.range      = detail::require_field(fields, "range");
        slot.record.if_match   = detail::require_field(fields, "if_match");
        slot.record.object_tag = detail::require_field(fields, "object_tag");
      } else if (phase == "done") {
        if (!slot.has_start) throw std::runtime_error("done event preceded start event");
        if (slot.has_done) throw std::runtime_error("duplicate done event for request id");
        slot.has_done       = true;
        auto const done_gen = detail::parse_exact_uint<std::uint64_t>(
          detail::require_field(fields, "generation"), "generation");
        if (done_gen != slot.record.generation ||
            slot.record.method != detail::require_field(fields, "method") ||
            slot.record.kind != detail::require_field(fields, "kind") ||
            slot.record.path != detail::require_field(fields, "path") ||
            slot.record.range != detail::require_field(fields, "range") ||
            slot.record.if_match != detail::require_field(fields, "if_match") ||
            slot.record.object_tag != detail::require_field(fields, "object_tag")) {
          throw std::runtime_error("mismatched start/done envelope fields for request id");
        }
        slot.record.response_tag = detail::require_field(fields, "response_tag");
        slot.record.tag_mutated =
          detail::parse_bool_token(detail::require_field(fields, "tag_mutated"));
        slot.record.content_range  = detail::require_field(fields, "content_range");
        slot.record.content_length = detail::parse_exact_uint<std::size_t>(
          detail::require_field(fields, "content_length"), "content_length");
        slot.record.object_bytes = detail::parse_exact_uint<std::size_t>(
          detail::require_field(fields, "object_bytes"), "object_bytes");
        slot.record.status =
          detail::parse_exact_http_status(detail::require_field(fields, "status"));
        slot.record.expected_bytes = detail::parse_exact_uint<std::size_t>(
          detail::require_field(fields, "expected_bytes"), "expected_bytes");
        slot.record.sent_bytes = detail::parse_exact_uint<std::size_t>(
          detail::require_field(fields, "sent_bytes"), "sent_bytes");
        slot.record.bytes_exact =
          detail::parse_bool_token(detail::require_field(fields, "bytes_exact"));
        slot.record.complete = detail::parse_bool_token(detail::require_field(fields, "complete"));
        slot.record.disconnected =
          detail::parse_bool_token(detail::require_field(fields, "disconnected"));
        slot.record.error = detail::require_field(fields, "error");
        if (slot.record.complete &&
            (!slot.record.bytes_exact || slot.record.disconnected || !slot.record.error.empty() ||
             slot.record.sent_bytes != slot.record.expected_bytes)) {
          throw std::runtime_error("inconsistent complete flag on peer done record");
        }
        if ((slot.record.disconnected || !slot.record.error.empty()) && slot.record.bytes_exact) {
          throw std::runtime_error("failed or disconnected peer send claimed bytes_exact=true");
        }
      } else {
        throw std::runtime_error("unknown phase in peer events.jsonl: " + phase);
      }
    }

    if (by_id.size() != synced_cut) {
      throw std::runtime_error("archived peer events missing contiguous request IDs through cut");
    }
    out.exchanges.reserve(synced_cut);
    for (std::uint64_t expected_id = 1; expected_id <= synced_cut; ++expected_id) {
      auto const it = by_id.find(expected_id);
      if (it == by_id.end() || !it->second.has_start || !it->second.has_done) {
        throw std::runtime_error("unpaired or non-contiguous request id in archived events.jsonl");
      }
      out.exchanges.push_back(std::move(it->second.record));
    }
    return out;
  }

  // Bounds the entire sync exchange (non-blocking connect, request send, and response read) by one
  // monotonic deadline and returns the synchronized (last_id, events_bytes) cut once inflight==0,
  // last_id >= min_last_id, and completed_warmups >= min_warmups.
  sync_cut sync_inflight_handlers(std::uint64_t min_last_id = 0, std::size_t min_warmups = 0) const
  {
    if (child_ <= 0 || port_ == 0) {
      throw std::runtime_error("cannot synchronize an inactive range peer");
    }
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    int const sock      = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) throw std::runtime_error("peer sync socket failed");
    struct close_fd {
      int fd;
      ~close_fd() { ::close(fd); }
    } guard{sock};

    int const flags = ::fcntl(sock, F_GETFL, 0);
    if (flags < 0 || ::fcntl(sock, F_SETFL, flags | O_NONBLOCK) != 0) {
      throw std::runtime_error("peer sync nonblocking fcntl failed");
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port_);
    if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
      throw std::runtime_error("peer sync inet_pton failed");
    }
    if (::connect(sock, reinterpret_cast<sockaddr const*>(&addr), sizeof(addr)) != 0) {
      if (errno != EINPROGRESS) throw std::runtime_error("peer sync connect failed");
      while (true) {
        int const tmo = detail::remaining_timeout_ms(deadline);
        if (tmo <= 0) throw std::runtime_error("peer sync connect timed out");
        pollfd pfd{sock, POLLOUT, 0};
        int const ready = ::poll(&pfd, 1, tmo);
        if (ready < 0) {
          if (errno == EINTR) continue;
          throw std::runtime_error("peer sync connect poll failed");
        }
        if (ready == 0) throw std::runtime_error("peer sync connect timed out");
        int so_err        = 0;
        socklen_t err_len = sizeof(so_err);
        if (::getsockopt(sock, SOL_SOCKET, SO_ERROR, &so_err, &err_len) != 0 || so_err != 0) {
          throw std::runtime_error("peer sync async connect error");
        }
        break;
      }
    }

    std::string const req = "GET /__peer_sync__?min_id=" + std::to_string(min_last_id) +
                            "&min_warmups=" + std::to_string(min_warmups) +
                            " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    std::size_t written = 0;
    while (written < req.size()) {
      int const tmo = detail::remaining_timeout_ms(deadline);
      if (tmo <= 0) throw std::runtime_error("peer sync write timed out");
      pollfd pfd{sock, POLLOUT, 0};
      int const ready = ::poll(&pfd, 1, tmo);
      if (ready < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("peer sync write poll failed");
      }
      if (ready == 0) throw std::runtime_error("peer sync write timed out");
      auto const n = ::write(sock, req.data() + written, req.size() - written);
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        throw std::runtime_error("peer sync write failed");
      }
      if (n == 0) throw std::runtime_error("peer sync short write");
      written += static_cast<std::size_t>(n);
    }

    std::string response;
    while (true) {
      int const tmo = detail::remaining_timeout_ms(deadline);
      if (tmo <= 0) throw std::runtime_error("peer sync response timed out");
      pollfd pfd{sock, POLLIN, 0};
      int const ready = ::poll(&pfd, 1, tmo);
      if (ready < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("peer sync read poll failed");
      }
      if (ready == 0) throw std::runtime_error("peer sync response timed out");
      char chunk[256];
      auto const r = ::read(sock, chunk, sizeof(chunk));
      if (r < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        throw std::runtime_error("peer sync read failed");
      }
      if (r == 0) break;
      response.append(chunk, static_cast<std::size_t>(r));
    }

    if (!response.starts_with("HTTP/1.1 200")) {
      throw std::runtime_error("peer handlers did not quiesce at requested cut before snapshot");
    }
    auto const body_sep = response.find("\r\n\r\n");
    if (body_sep == std::string::npos) {
      throw std::runtime_error("malformed peer sync HTTP response");
    }
    auto const fields =
      detail::parse_flat_json_object(std::string_view(response).substr(body_sep + 4));
    if (!detail::parse_bool_token(detail::require_field(fields, "synced")) ||
        detail::parse_exact_uint<std::uint64_t>(detail::require_field(fields, "inflight"),
                                                "inflight") != 0) {
      throw std::runtime_error("peer sync reported non-zero inflight handlers");
    }
    auto const synced_last =
      detail::parse_exact_uint<std::uint64_t>(detail::require_field(fields, "last_id"), "last_id");
    auto const synced_warm = detail::parse_exact_uint<std::size_t>(
      detail::require_field(fields, "completed_warmups"), "completed_warmups");
    if (synced_last < min_last_id || synced_warm < min_warmups) {
      throw std::runtime_error("peer sync returned cut below requested minimum");
    }
    return {
      .last_id      = synced_last,
      .events_bytes = detail::parse_exact_uint<std::size_t>(
        detail::require_field(fields, "events_bytes"), "events_bytes"),
    };
  }

  void start_process(std::string const& file,
                     std::string const& tag,
                     startup_test_options const& opts)
  {
    if (std::filesystem::exists(archived_meta_path()) ||
        std::filesystem::exists(archived_events_path()) ||
        std::filesystem::exists(archived_final_path())) {
      throw std::runtime_error("peer archive path collision: " + archive_prefix_.string());
    }
    publish(file, tag);
    std::string const script =
      std::string(SIRIUS_PROJECT_ROOT) + "/test/cpp/utils/lake_range_peer.py";
    std::string const prefix = archive_prefix_.string();

    struct pipe_guard {
      int fds[2]{-1, -1};
      void close_at(int idx) noexcept
      {
        if (fds[idx] >= 0) {
          ::close(fds[idx]);
          fds[idx] = -1;
        }
      }
      ~pipe_guard() noexcept
      {
        close_at(0);
        close_at(1);
      }
    } pipe_fds;

    if (::pipe(pipe_fds.fds) != 0) throw std::runtime_error("peer pipe");
    child_ = ::fork();
    if (child_ == 0) {
      pipe_fds.close_at(0);
      if (::dup2(pipe_fds.fds[1], STDOUT_FILENO) < 0) ::_exit(126);
      pipe_fds.close_at(1);
      if (opts.python_snippet.empty()) {
        ::execlp("python3",
                 "python3",
                 "-B",
                 script.c_str(),
                 manifest_.c_str(),
                 prefix.c_str(),
                 static_cast<char*>(nullptr));
      } else {
        ::execlp("python3",
                 "python3",
                 "-B",
                 "-c",
                 opts.python_snippet.c_str(),
                 static_cast<char*>(nullptr));
      }
      ::_exit(127);
    }
    pipe_fds.close_at(1);
    if (child_ < 0) { throw std::runtime_error("peer fork"); }
    if (opts.spawned_pid_out != nullptr) { *opts.spawned_pid_out = child_; }

    struct startup_child_guard {
      server* self;
      bool armed = true;
      ~startup_child_guard() noexcept
      {
        if (armed && self->child_ > 0) { (void)self->terminate_and_reap_child(); }
      }
    } child_guard{this};

    pollfd wait{pipe_fds.fds[0], POLLIN, 0};
    int const poll_rc = ::poll(&wait, 1, opts.poll_timeout_ms);
    if (poll_rc < 0) {
      pipe_fds.close_at(0);
      throw std::runtime_error("range peer startup poll failed");
    }
    if (poll_rc == 0) {
      pipe_fds.close_at(0);
      throw std::runtime_error("range peer timed out before announcing its port");
    }
    char buf[32]{};
    auto const n = ::read(pipe_fds.fds[0], buf, sizeof(buf) - 1);
    pipe_fds.close_at(0);
    if (n < 2 || buf[n - 1] != '\n') {
      throw std::runtime_error("range peer closed stdout before announcing its port");
    }
    std::string const port_str(buf, static_cast<std::size_t>(n - 1));
    auto const parsed_port = detail::parse_exact_uint<unsigned>(port_str, "peer port");
    if (parsed_port == 0 || parsed_port > 65535u) {
      throw std::runtime_error("range peer announced invalid TCP port");
    }
    if (opts.after_port_parsed != nullptr) { opts.after_port_parsed(); }
    port_             = static_cast<std::uint16_t>(parsed_port);
    authority_        = "127.0.0.1:" + port_str;
    endpoint_         = "http://" + authority_;
    child_guard.armed = false;
  }

  void write_manifest(std::string const& file,
                      std::string const& tag,
                      int body_status,
                      std::string_view body_tag_mode,
                      std::string const& body_tag,
                      bool body_tag_once,
                      bool retry_once)
  {
    auto const next_gen = ++generation_;
    auto tmp            = manifest_ + ".next";
    {
      std::ofstream out(tmp);
      out.exceptions(std::ios::badbit | std::ios::failbit);
      out << "{\"generation\":" << next_gen << ",\"file\":" << std::quoted(file)
          << ",\"tag\":" << std::quoted(tag) << ",\"body_status\":" << body_status
          << ",\"body_tag_mode\":" << std::quoted(body_tag_mode)
          << ",\"body_tag\":" << std::quoted(body_tag)
          << ",\"body_tag_once\":" << (body_tag_once ? "true" : "false")
          << ",\"retry_once\":" << (retry_once ? "true" : "false")
          << ",\"paths\":[\"/lake-peer/object\",\"/lake-peer/second\"";
      if (!extra_path_.empty()) out << ',' << std::quoted(extra_path_);
      out << "]}\n";
      out.close();
    }
    std::filesystem::rename(tmp, manifest_);
  }

  // Returns true when reaped via SIGTERM within 5s, false if SIGKILL fallback was needed.
  bool terminate_and_reap_child() noexcept
  {
    if (child_ <= 0) return true;
    ::kill(child_, SIGTERM);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool reaped         = false;
    while (std::chrono::steady_clock::now() < deadline) {
      auto const waited = ::waitpid(child_, nullptr, WNOHANG);
      if (waited == child_ || (waited < 0 && errno != EINTR)) {
        reaped = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    bool clean = reaped;
    if (!reaped) {
      ::kill(child_, SIGKILL);
      while (::waitpid(child_, nullptr, 0) < 0 && errno == EINTR) {}
      clean = false;
    }
    child_ = -1;
    return clean;
  }

  // Best-effort nonthrowing destructor path used ONLY when stack unwinding skips finalize();
  // preserves first-failure evidence in .final.json with synced_cleanly=false/true.
  void stop_best_effort() noexcept
  {
    if (finalized_ || child_ <= 0) return;
    bool synced_cleanly = false;
    sync_cut cut{};
    try {
      cut            = sync_inflight_handlers();
      synced_cleanly = true;
    } catch (...) {
    }
    bool const reaped_cleanly = terminate_and_reap_child();
    try {
      std::error_code ec;
      auto const events_p = archived_events_path();
      auto const bytes =
        std::filesystem::exists(events_p, ec) ? std::filesystem::file_size(events_p, ec) : 0ULL;
      std::ostringstream js;
      js << "{\"instance_id\":" << instance_id_
         << ",\"synced_cleanly\":" << (synced_cleanly ? "true" : "false")
         << ",\"reaped_cleanly\":" << (reaped_cleanly ? "true" : "false")
         << ",\"final_last_id\":" << cut.last_id
         << ",\"events_bytes\":" << (ec ? 0ULL : static_cast<unsigned long long>(bytes)) << "}\n";
      detail::write_private_file_checked(archived_final_path(), js.str());
    } catch (...) {
    }
  }

  std::string extra_path_;
  unsigned instance_id_ = 0;
  std::filesystem::path archive_prefix_;
  std::uint16_t port_       = 0;
  std::uint64_t generation_ = 0;
  scratch_dir dir_{"lake_range_peer"};
  std::string manifest_{dir_.file("state.json")}, authority_, endpoint_;
  pid_t child_    = -1;
  bool finalized_ = false;
  transcript_snapshot final_snapshot_;
};

class gate {
 public:
  void arrive()
  {
    std::unique_lock lock(mutex_);
    arrived_ = true;
    cv_.notify_all();
    if (!cv_.wait_for(lock, std::chrono::seconds(15), [&] { return released_ || aborted_; }))
      throw std::runtime_error("lake test gate release timed out");
    if (aborted_) throw std::runtime_error("lake test gate aborted");
  }
  bool wait()
  {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(10), [&] { return arrived_ || aborted_; }) &&
           arrived_;
  }
  void release() noexcept
  {
    std::lock_guard lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }
  void abort() noexcept
  {
    std::lock_guard lock(mutex_);
    aborted_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool arrived_ = false, released_ = false, aborted_ = false;
};

struct release_guard {
  gate& g;
  ~release_guard() { g.release(); }
};

}  // namespace sirius::test::lake_peer
