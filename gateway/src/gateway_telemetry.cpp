#include "gateway_telemetry.hpp"

#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "telemetry-bridge/gen/quent.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <utility>

namespace sirius_gateway {
namespace {

constexpr auto QUERY_GROUP_KEY    = "sirius_gateway_query_group";
constexpr auto REPLAY_GROUP_LABEL = "ddl-replay";

// DuckDB owns the handle so it disappears with the client connection.
struct client_query_group final : duckdb::ClientContextState {
  client_query_group(quent::Context const& context,
                     quent::engine::EngineId engine_id,
                     duckdb::connection_t connection_id)
    : handle(context.query_group_observer()->handle())
  {
    handle.declaration(
      {.label = std::format("connection-{}", connection_id), .engine_id = engine_id});
  }

  quent::Handle<quent::QueryGroup> handle;
};

constexpr auto ENABLE_QUENT_ENV         = "SIRIUS_GATEWAY_TELEMETRY_ENABLE_QUENT";
constexpr auto EXPORTER_ENV             = "SIRIUS_GATEWAY_TELEMETRY_EXPORTER";
constexpr auto TARGET_ENV               = "SIRIUS_GATEWAY_TELEMETRY_TARGET";
constexpr auto ENGINE_NAME_ENV          = "SIRIUS_GATEWAY_TELEMETRY_ENGINE_NAME";
constexpr auto DEFAULT_OUTPUT_DIRECTORY = "telemetry_data";

bool has_telemetry_settings()
{
  // Include misspelled settings so a typo cannot silently disable telemetry.
  for (auto entry = environ; *entry != nullptr; ++entry) {
    if (std::string_view(*entry).starts_with(TELEMETRY_ENV_PREFIX)) { return true; }
  }
  return false;
}

bool quent_enabled()
{
  auto const* value = std::getenv(ENABLE_QUENT_ENV);
  if (value == nullptr && !has_telemetry_settings()) { return false; }

  std::string_view const flag = value ? value : "";
  if (flag == "true" || flag == "1") { return true; }
  if (flag == "false" || flag == "0") { return false; }

  std::fprintf(stderr,
               "sirius_gateway: warning: %s is %s. No gateway telemetry will be emitted. "
               "Set %s to true or 1 to enable Quent.\n",
               ENABLE_QUENT_ENV,
               value ? "invalid" : "missing",
               ENABLE_QUENT_ENV);
  return false;
}

}  // namespace

telemetry_config telemetry_config::from_env()
{
  telemetry_config config;
  config.enable_quent = quent_enabled();
  if (auto const* name = std::getenv(ENGINE_NAME_ENV)) { config.engine_name = name; }
  if (auto const* target = std::getenv(TARGET_ENV)) { config.target = target; }

  auto const* exporter = std::getenv(EXPORTER_ENV);
  if (exporter == nullptr || std::string_view(exporter) == "ndjson") {
    // Match Sirius's default directory without using it as a collector address.
    if (config.enable_quent && config.target.empty()) { config.target = DEFAULT_OUTPUT_DIRECTORY; }
    return config;
  }

  if (std::string_view(exporter) == "collector") {
    config.exporter = telemetry_exporter::collector;
    if (config.enable_quent && config.target.empty()) {
      throw std::invalid_argument(std::string(TARGET_ENV) + " is required for collector");
    }
    return config;
  }

  if (config.enable_quent) {
    throw std::invalid_argument(std::string(EXPORTER_ENV) + " must be ndjson or collector");
  }
  return config;
}

struct telemetry_context::Impl {
  explicit Impl(telemetry_config const& config)
    : context(config.exporter == telemetry_exporter::ndjson
                ? quent::Context::ndjson(config.target)
                : quent::Context::collector(config.target)),
      engine(context.engine_observer()->handle())
  {
    engine.init({.label = std::format("{}-{}", config.engine_name, getpid())});
  }

  quent::Context context;
  quent::Handle<quent::Engine> engine;
  std::optional<quent::Handle<quent::QueryGroup>> replay_group;
};

std::shared_ptr<const telemetry_context> telemetry_context::create()
{
  return std::shared_ptr<const telemetry_context>(
    new telemetry_context(telemetry_config::from_env()));
}

telemetry_context::telemetry_context(telemetry_config config) : config_(std::move(config)) {}

telemetry_context::Impl& telemetry_context::instance() const
{
  // The shadow catalog loads the extension too, but never starts a gateway.
  std::call_once(initialized_, [this] { impl_.emplace(std::make_unique<Impl>(config_)); });
  return **impl_;
}

std::string telemetry_context::engine_id() const
{
  if (!enabled()) { return {}; }
  return quent::to_string(instance().engine.id().raw());
}

struct query_telemetry::Impl {
  Impl(quent::Context const& context,
       quent::query_group::QueryGroupId group,
       std::string_view label)
    : query(context.query_observer()
              ->handle()
              .received({.instance_name = std::string(label), .query_group_id = group})
              .into_dynamic()),
      attempts(context.query_attempt_observer())
  {
  }

  quent::DynamicFsmHandle<quent::Query> query;
  std::shared_ptr<quent::query_attempt::QueryAttemptObserver> attempts;
  std::optional<quent::DynamicFsmHandle<quent::QueryAttempt>> attempt;
};

query_telemetry::query_telemetry() = default;
query_telemetry::query_telemetry(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

// Leave the source disengaged so its destructor cannot finish the transferred query.
query_telemetry::query_telemetry(query_telemetry&& other) noexcept
  : impl_(std::exchange(other.impl_, std::nullopt))
{
}

query_telemetry& query_telemetry::operator=(query_telemetry&& other) noexcept
{
  if (this == &other) { return *this; }
  finished(false);
  impl_ = std::exchange(other.impl_, std::nullopt);
  return *this;
}

query_telemetry::~query_telemetry() { finished(false); }

void query_telemetry::bound()
{
  if (impl_) { (*impl_)->query.bound(); }
}

void query_telemetry::queued()
{
  if (impl_) { (*impl_)->query.queued(); }
}

void query_telemetry::running()
{
  if (impl_) { (*impl_)->query.running(); }
}

void query_telemetry::finished(bool success) noexcept
{
  if (!impl_) { return; }
  finish_attempt(success);
  try {
    (*impl_)->query.finished({.success = success});
  } catch (...) {
    std::fprintf(stderr, "sirius_gateway: failed to finish query telemetry\n");
  }
  impl_.reset();
}

void query_telemetry::begin_attempt(std::uint64_t execution_number, std::uint32_t attempt_number)
{
  if (!impl_) { return; }
  auto& impl = **impl_;
  // A retry supersedes the previous attempt without ending the logical query.
  finish_attempt(false);
  impl.attempt.emplace(impl.attempts->handle()
                         .created({.query_id         = impl.query.id(),
                                   .execution_number = execution_number,
                                   .attempt_number   = attempt_number})
                         .into_dynamic());
}

void query_telemetry::describing_plan()
{
  if (impl_ && (*impl_)->attempt) { (*impl_)->attempt->describing_plan(); }
}

void query_telemetry::sharing_plan()
{
  if (impl_ && (*impl_)->attempt) { (*impl_)->attempt->sharing_plan(); }
}

void query_telemetry::executing()
{
  if (impl_ && (*impl_)->attempt) { (*impl_)->attempt->executing(); }
}

void query_telemetry::streaming()
{
  if (impl_ && (*impl_)->attempt) { (*impl_)->attempt->streaming(); }
}

void query_telemetry::finish_attempt(bool success) noexcept
{
  if (!impl_ || !(*impl_)->attempt) { return; }
  auto& attempt = (*impl_)->attempt;
  try {
    attempt->finished({.success = success});
  } catch (...) {
    std::fprintf(stderr, "sirius_gateway: failed to finish query attempt telemetry\n");
  }
  attempt.reset();
}

std::string query_telemetry::query_uuid() const
{
  if (!impl_) { return {}; }
  return quent::to_string((*impl_)->query.id().raw());
}

std::string query_telemetry::attempt_uuid() const
{
  if (!impl_ || !(*impl_)->attempt) { return {}; }
  return quent::to_string((*impl_)->attempt->id().raw());
}

query_telemetry telemetry_context::begin_query(duckdb::ClientContext& client,
                                               std::string_view label) const
{
  if (!enabled()) { return {}; }

  auto const& impl = instance();
  auto group       = client.registered_state->GetOrCreate<client_query_group>(
    QUERY_GROUP_KEY, impl.context, impl.engine.id(), client.GetConnectionId());
  return query_telemetry(
    std::make_unique<query_telemetry::Impl>(impl.context, group->handle.id(), label));
}

query_telemetry telemetry_context::begin_replay(std::string_view label) const
{
  if (!enabled()) { return {}; }

  // The gateway FIFO serializes recovery. Declare the group only on the first replay.
  auto& impl = instance();
  if (!impl.replay_group) {
    auto group = impl.context.query_group_observer()->handle();
    group.declaration({.label = REPLAY_GROUP_LABEL, .engine_id = impl.engine.id()});
    impl.replay_group.emplace(std::move(group));
  }

  return query_telemetry(
    std::make_unique<query_telemetry::Impl>(impl.context, impl.replay_group->id(), label));
}

telemetry_context::~telemetry_context() = default;

}  // namespace sirius_gateway
