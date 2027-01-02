#include "sirius-ffi/src/shim.hpp"

#include "sirius-ffi/src/bridge.rs.h"  // ObjectStoreConfigArgs (cxx-generated shared struct)

#include <chrono>
#include <limits>
#include <utility>

namespace sirius::ffi {
namespace {
std::chrono::steady_clock::time_point native_deadline(std::int64_t ns) noexcept
{
  using clock = std::chrono::steady_clock;
  if (ns == std::numeric_limits<std::int64_t>::max()) return clock::time_point::max();
  return clock::time_point(
    std::chrono::duration_cast<clock::duration>(std::chrono::nanoseconds(ns)));
}
}  // namespace

std::unique_ptr<SharedAttempt> make_shared_attempt(const FragmentFactory& factory,
                                                   std::uint64_t hi,
                                                   std::uint64_t lo,
                                                   std::uint64_t attempt,
                                                   std::int64_t deadline_ns)
{
  return factory.shared_attempt({hi, lo, attempt}, native_deadline(deadline_ns));
}

std::int64_t steady_now_ns() noexcept
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
           std::chrono::steady_clock::now().time_since_epoch())
    .count();
}

void tighten_shared_deadline(const SharedAttempt& attempt, std::int64_t deadline_ns) noexcept
{
  attempt.tighten_deadline(native_deadline(deadline_ns));
}

std::shared_ptr<ObjectStoreConfig> make_object_store_config(const ObjectStoreConfigArgs& args)
{
  return std::make_shared<ObjectStoreConfig>(
    ObjectStoreConfig{.endpoint       = std::string(args.endpoint),
                      .region         = std::string(args.region),
                      .access_key     = std::string(args.access_key),
                      .secret_key     = std::string(args.secret_key),
                      .session_token  = std::string(args.session_token),
                      .transport      = args.transport,
                      .signing_mode   = args.signing_mode,
                      .ca_bundle_path = std::string(args.ca_bundle_path),
                      .uri_prefix     = std::string(args.uri_prefix)});
}

std::unique_ptr<Context> make_context_from_config_with_object_store(
  const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg)
{
  return make_context_from_config(config_path, std::move(cfg));
}

void drop_object_store_prefix(const Context& ctx, const std::string& uri_prefix)
{
  ctx.drop_object_store(uri_prefix);
}

std::shared_ptr<ObjectStoreConfig> object_store_config_for_uri(const Context& ctx,
                                                               const std::string& uri)
{
  return ctx.object_store_config_for(uri);
}

}  // namespace sirius::ffi
