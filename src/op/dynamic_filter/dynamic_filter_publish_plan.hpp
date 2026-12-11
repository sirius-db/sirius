/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/dynamic_filter/config.hpp"
#include "op/dynamic_filter/cross_worker_filter_merge.hpp"
#include "op/dynamic_filter/dynamic_filter_replica_space.hpp"
#include "op/dynamic_filter/dynamic_filter_source_policy.hpp"

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cucascade::memory {
class memory_space;
}

namespace sirius::op {

class sirius_dynamic_filter_set;

/**
 * @brief Shape captured before computed keys are materialized
 *
 * Admission must not infer it from rewritten conditions.
 */
enum class dynamic_filter_key_shape : std::uint8_t { direct, cast, computed };

struct dynamic_filter_condition_shape {
  dynamic_filter_key_shape probe = dynamic_filter_key_shape::direct;
  dynamic_filter_key_shape build = dynamic_filter_key_shape::direct;

  [[nodiscard]] bool operator==(dynamic_filter_condition_shape const&) const = default;
};

/**
 * @brief Consumer route: scans accept zone maps; direct routes are membership-only
 *
 * Channel push ordinals are always in the target's output schema.
 */
enum class dynamic_filter_route_class : std::uint8_t { scan, direct };

struct dynamic_filter_publication_policy {
  static constexpr double k_default_inlist_max_l2_fraction = 0.125;

  bool emit_zone_map_filters = false;
  //! Give a whole-build membership filter its smallest and largest key, so a scan can skip the
  //! row groups whose statistics rule every key out. Unlike a zone map it adds no row filter.
  bool emit_key_ranges                  = false;
  double domain_coverage_threshold      = default_dynamic_filter_domain_coverage_threshold;
  double inlist_max_l2_fraction         = k_default_inlist_max_l2_fraction;
  bool enable_multi_partition           = false;
  std::uint64_t max_bloom_bytes_per_gpu = default_max_dynamic_filter_bloom_bytes_per_gpu;
  //! Membership filters are Blooms only, never IN-lists.
  bool bloom_only = false;
  //! Non-zero: this build holds one part in bloom_rows_scale of the keys its filters must cover.
  //! Every Bloom, whole-build or accumulated, is then sized for the build's rows times it, within
  //! [scaled_bloom_min_keys, scaled_bloom_max_keys], as the cap halved zero or more times
  //! (scaled_bloom_keys), and max_bloom_bytes_per_gpu does not cut it. Zero: sized from the build.
  std::size_t bloom_rows_scale      = 0;
  std::size_t scaled_bloom_min_keys = std::size_t{1} << 16;
  std::size_t scaled_bloom_max_keys = std::size_t{1} << 30;
  //! Publish even an empty build, or with every target drained, rather than skip the publication.
  bool publish_when_empty_or_drained = false;
};

/**
 * @brief Publication metadata for one hash join
 *
 * Pipeline setup may narrow replicas before execution; the plan is immutable during execution.
 */
class dynamic_filter_publish_plan final {
 public:
  struct admitted_key {
    // Original planner order; never index equality-reordered physical-join arrays with this.
    std::size_t planner_condition_index = 0;
    cudf::size_type build_key_ordinal   = 0;
    // Discovery starts here; remapping may make this differ from channel_push_ordinal.
    cudf::size_type probe_key_ordinal = 0;
    cudf::data_type storage_type{cudf::type_id::EMPTY};
    // EMPTY means the probe has no cuDF representation.
    cudf::data_type probe_storage_type{cudf::type_id::EMPTY};
    dynamic_filter_condition_shape key_shape{};
    // A zero cardinality disables coverage gating.
    dynamic_filter_domain_evidence build_key_domain{};
    /// Base-scan row bound for the keep-ratio estimate; value-preserving lineage may cross joins.
    std::size_t build_key_value_domain = 0;
    // Genuine uniqueness proof, independent of usefulness declarations.
    bool build_key_proven_unique = false;
    // NULL-safe equality: retain probe NULLs as conservative false positives.
    bool preserve_nulls = false;
    /// Non-zero when the join's only evidence is a dynamic filter expected on the scan its build
    /// consists of: that scan's row count (exact from a Parquet footer, an upper bound from the
    /// catalog). The key is skipped when the build arrives about that large, since the expected
    /// filter then removed nothing (`unreduced_build_gate_fires`).
    std::size_t expected_reduced_scan_rows = 0;

    /// Whether the domain gate may judge this key: a uniqueness proof or a backed declaration
    [[nodiscard]] bool domain_gate_eligible() const noexcept
    {
      return build_key_proven_unique || build_key_domain.has_backed_declaration();
    }

    [[nodiscard]] bool operator==(admitted_key const&) const = default;
  };

  struct key_binding {
    std::size_t admitted_key_index = 0;
    // Target consumer output ordinal.
    std::size_t channel_push_ordinal = 0;
    // EMPTY suppresses zone maps; direct routes require an exact match of a membership-supported
    // type (see membership_key_supported).
    cudf::data_type probe_storage_type{cudf::type_id::EMPTY};

    [[nodiscard]] bool operator==(key_binding const&) const = default;
  };

  struct probe_target {
    std::shared_ptr<sirius_dynamic_filter_set> filter_set;
    dynamic_filter_route_class route_class = dynamic_filter_route_class::scan;
    bool accepts_zone_map_filters          = true;
    std::vector<key_binding> key_bindings;
  };

  dynamic_filter_publish_plan() = default;

  /**
   * @brief Validates and stores publication metadata
   *
   * Replica spaces are sorted and deduplicated. Target ordinals must already be valid in the
   * consumer schema.
   *
   * @throw std::invalid_argument for invalid key, target, binding, or replica metadata
   */
  dynamic_filter_publish_plan(std::vector<admitted_key> admitted_keys,
                              std::vector<probe_target> probe_targets,
                              std::vector<dynamic_filter_replica_space> replica_spaces,
                              dynamic_filter_publication_policy policy = {});

  // A target enables the plan even when no key was admitted.
  [[nodiscard]] bool enabled() const noexcept { return !_probe_targets.empty(); }
  [[nodiscard]] std::vector<admitted_key> const& admitted_keys() const noexcept
  {
    return _admitted_keys;
  }
  [[nodiscard]] std::vector<probe_target> const& probe_targets() const noexcept
  {
    return _probe_targets;
  }
  [[nodiscard]] bool emit_zone_map_filters() const noexcept
  {
    return _policy.emit_zone_map_filters;
  }
  [[nodiscard]] std::vector<dynamic_filter_replica_space> const& replica_spaces() const noexcept
  {
    return _replica_spaces;
  }
  [[nodiscard]] bool has_replica_on_device(int gpu_device_id) const noexcept;
  [[nodiscard]] double domain_coverage_threshold() const noexcept
  {
    return _policy.domain_coverage_threshold;
  }
  [[nodiscard]] double inlist_max_l2_fraction() const noexcept
  {
    return _policy.inlist_max_l2_fraction;
  }
  [[nodiscard]] bool multi_partition_enabled() const noexcept
  {
    return _policy.enable_multi_partition && enabled();
  }
  [[nodiscard]] std::uint64_t max_bloom_bytes_per_gpu() const noexcept
  {
    return _policy.max_bloom_bytes_per_gpu;
  }
  [[nodiscard]] dynamic_filter_publication_policy const& policy() const noexcept { return _policy; }

  /**
   * @brief Retains replicas on the listed GPUs
   *
   * An empty list is a no-op. If no replicas remain, the plan is disabled and targets are cleared.
   */
  void restrict_replicas_to(std::vector<int> const& admitted_gpu_ids);

  /**
   * @brief Merges this join's filters with the same join's in other processes, under @p policy,
   * which must make every process build filters that @p merge can combine.
   *
   * Only before the plan runs: dynamic_filter_publication_session::set_cross_worker_merge() refuses
   * a sealed plan. Tests that build a plan directly call this one.
   */
  void set_cross_worker_merge(std::shared_ptr<cross_worker_filter_merge> merge,
                              dynamic_filter_publication_policy policy)
  {
    _cross_worker_merge = std::move(merge);
    _policy             = policy;
  }
  //! The merge set by set_cross_worker_merge(), or null when this process's filters stand alone.
  [[nodiscard]] cross_worker_filter_merge* cross_worker_merge() const noexcept
  {
    return _cross_worker_merge.get();
  }

 private:
  std::vector<admitted_key> _admitted_keys;
  std::vector<probe_target> _probe_targets;
  dynamic_filter_publication_policy _policy{};
  std::vector<dynamic_filter_replica_space> _replica_spaces;
  std::shared_ptr<cross_worker_filter_merge> _cross_worker_merge;
};

}  // namespace sirius::op
