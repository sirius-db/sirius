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

#include "cudf/ast_compat.hpp"
#include "op/dynamic_filter/dynamic_filter_key_domain.hpp"
#include "op/dynamic_filter/dynamic_filter_replica_space.hpp"

#include <cudf/ast/ast_operator.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sirius::op {

namespace detail {
class accumulated_bloom_builder;
struct fused_probe;
}  // namespace detail

enum class sirius_dynamic_filter_kind { ZONE_MAP, IN_LIST, BLOOM };

/**
 * @brief Runtime filter exposed through AST and/or row-mask capability interfaces
 */
class sirius_dynamic_filter {
 public:
  virtual ~sirius_dynamic_filter() = default;

  // Set only before publication; consumers see an immutable flag. Keeping all NULLs is safe
  // even when the build contains none: the exact join still evaluates the original condition.
  void set_preserve_nulls(bool value) noexcept { _preserve_nulls = value; }
  [[nodiscard]] bool preserves_nulls() const noexcept { return _preserve_nulls; }

  // Set only before publication: a static estimate of the share of probe rows the filter keeps.
  // `proven` marks a Proven Estimate: the build key is unique by proof or backed declaration and
  // its null count is known, so the estimate is the exact share of the key's value domain.
  void set_estimated_selectivity(double value, bool proven = false) noexcept
  {
    _estimated_selectivity = value;
    _estimate_proven       = proven;
  }
  [[nodiscard]] std::optional<double> estimated_selectivity() const noexcept
  {
    return _estimated_selectivity;
  }
  [[nodiscard]] bool estimate_proven() const noexcept { return _estimate_proven; }

  [[nodiscard]] virtual sirius_dynamic_filter_kind kind() const = 0;

  [[nodiscard]] virtual bool is_available_on_device(int /*device_id*/) const noexcept
  {
    return true;
  }

 private:
  bool _preserve_nulls  = false;
  bool _estimate_proven = false;
  std::optional<double> _estimated_selectivity;
};

/**
 * @brief Capability for filters that materialize device-local replicas before publication
 */
class sirius_device_replicable {
 public:
  virtual ~sirius_device_replicable() = default;

  // A failed target remains unavailable; successful replicas must be ready before publication.
  virtual void replicate_to_devices(std::span<dynamic_filter_replica_space const> spaces) = 0;
};

/**
 * @brief Capability for lowering a filter to a cuDF AST
 */
class sirius_ast_lowerable {
 public:
  virtual ~sirius_ast_lowerable() = default;

  /**
   * @brief Appends a BOOL filter expression to @p tree
   *
   * @p column_ref must already belong to @p tree. The tree owns emitted nodes; filter-owned
   * scalars must outlive it. A negative device ID selects the current device.
   */
  [[nodiscard]] virtual cudf::ast::expression const& to_ast(cudf::ast::tree& tree,
                                                            cudf::ast::expression const& column_ref,
                                                            int device_id = -1) const = 0;

  /// Calls the factory once; `tree.back()` is the returned filter root.
  [[nodiscard]] cudf::ast::tree to_standalone_ast(
    std::function<cudf::ast::expression const&(cudf::ast::tree&)> const& column_ref_factory) const;
};

struct zone_map_entry {
  std::unique_ptr<cudf::scalar> min;
  std::unique_ptr<cudf::scalar> max;
};

/**
 * @brief Keeps rows contained by any configured zone
 */
class sirius_dynamic_zone_map_filter final : public sirius_dynamic_filter,
                                             public sirius_ast_lowerable,
                                             public sirius_device_replicable {
 public:
  /**
   * @brief Builds zones for one consumer column
   *
   * @pre Every bound matches the consumer column type.
   * @throw std::invalid_argument if the zone list is empty, a bound is missing, a zone's bound
   * types differ, or supports() rejects the bound type
   */
  explicit sirius_dynamic_zone_map_filter(std::vector<zone_map_entry> zones,
                                          bool inclusive_min = true,
                                          bool inclusive_max = true);

  ~sirius_dynamic_zone_map_filter() noexcept override;

  [[nodiscard]] sirius_dynamic_filter_kind kind() const override
  {
    return sirius_dynamic_filter_kind::ZONE_MAP;
  }

  [[nodiscard]] cudf::ast::expression const& to_ast(cudf::ast::tree& tree,
                                                    cudf::ast::expression const& column_ref,
                                                    int device_id = -1) const override;

  void replicate_to_devices(std::span<dynamic_filter_replica_space const> spaces) override;
  [[nodiscard]] bool is_available_on_device(int device_id) const noexcept override;

  [[nodiscard]] std::size_t num_zones() const noexcept { return _zones.size(); }
  [[nodiscard]] std::vector<zone_map_entry> const& zones() const noexcept { return _zones; }
  [[nodiscard]] bool inclusive_min() const noexcept { return _inclusive_min; }
  [[nodiscard]] bool inclusive_max() const noexcept { return _inclusive_max; }

  /**
   * @brief True when zone maps can be built, replicated, and lowered for @p t
   *
   * Floating-point keys are excluded: the lowered AST bounds compare with IEEE semantics under
   * which NaN fails both, while the authoritative join matches NaN keys to each other (DuckDB
   * total order), so a range filter could drop matching rows. cudf::reduce min/max also has no
   * NaN-exclusion contract.
   */
  [[nodiscard]] static bool supports(cudf::data_type t) noexcept;

 private:
  std::vector<zone_map_entry> _zones;
  bool _inclusive_min;
  bool _inclusive_max;
  int _source_device = -1;

  struct device_zones;
  std::vector<std::unique_ptr<device_zones>> _replicas;
};

/**
 * @brief Capability for computing a per-row keep mask
 */
class sirius_mask_applicable {
 public:
  virtual ~sirius_mask_applicable() = default;

  /**
   * @brief Describes a device-local probe for try_fused_membership_mask
   *
   * Unlike compute_mask[_if](), this host-only operation submits no GPU work and allocates no
   * device storage. It simply describes how a fused kernel should perform a given membership test.
   * A successful descriptor borrows this filter's replica and the probe column until GPU
   * completion. False leaves `out` unchanged and does not imply that compute_mask must decline.
   *
   * A true result replaces compute_mask[_if]() for this probe: the descriptor must keep exactly the
   * rows compute_mask_if() would keep for the same probe and prior, and implies compute_mask[_if]()
   * would not decline. An override of compute_mask[_if]() must therefore also override this.
   *
   * @param probe Keys to probe
   * @param device_id Device holding the filter replica
   * @param out Destination for a supported descriptor
   * @return Whether the descriptor is ready
   */
  [[nodiscard]] virtual bool prepare_fused_probe(cudf::column_view const& /*probe*/,
                                                 int /*device_id*/,
                                                 detail::fused_probe& /*out*/) const
  {
    return false;
  }

  /**
   * @brief Returns `probe.size()` BOOL8 values (`true` keeps), or null for an incompatible probe
   *
   * The membership implementations accept any integer carrier of the key's signedness
   * (INT8..INT64 for signed keys, UINT8..UINT64 for unsigned) and, for decimal keys, any
   * fixed-point width at the key's scale (DECIMAL32/64/128), converting per element in-kernel: a
   * pinned chunk may store the key narrower than the type the filter was published with, and no
   * consumer should have to materialize a widened copy to probe it. A DATE key accepts
   * TIMESTAMP_DAYS or its INT8/INT16/INT32 storage carriers; a sub-day timestamp key accepts only
   * its own unit. String keys accept a STRING probe, fingerprinted in-kernel with the hash the
   * build side used. `membership_probe_compatible` is the one rule for what a filter accepts.
   *
   * @p prior_mask_words is packed 1 bit/row over @p probe's rows (bit `row % 32` of word
   * `row / 32`, 1 = keep), or null for no restriction: rows the prior keep-mask already killed
   * skip the probe. A pruning hint only; ignoring it is sound because every caller ANDs the
   * result with that same mask.
   *
   * The result is never nullable. NULL probe rows are rejected for ordinary equality and
   * retained for explicitly NULL-preserving membership, unless the prior mask rejected them.
   */
  [[nodiscard]] virtual std::unique_ptr<cudf::column> compute_mask(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const = 0;

  /**
   * @brief Probes with a BOOL8 hint using the same key and result semantics as compute_mask
   *
   * The default ignores the hint without validating it; the membership filters skip rejected rows
   * without packing. Callers must AND the result with the running conjunction even when the hint is
   * honored.
   *
   * @pre `prior_keep` is nonnullable BOOL8 with `probe.size()` rows in probe order. Both views may
   * be slices; their storage and this filter must outlive work submitted on `stream`.
   * @throw std::invalid_argument if an implementation that honors the hint finds `prior_keep`
   * violating the precondition
   * @param probe Keys to probe
   * @param prior_keep Running conjunction; false permits skipping a lookup
   * @param device_id Device holding the filter replica
   * @param stream Stream ordering the probe
   * @param mr Resource for the result
   * @return Nonnullable keep mask, or null when the probe or device cannot be served
   */
  [[nodiscard]] virtual std::unique_ptr<cudf::column> compute_mask_if(
    cudf::column_view const& probe,
    cudf::column_view const& prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const
  {
    return compute_mask(probe, nullptr, device_id, stream, mr);
  }

  /// The prior-free form: every implementation is the overload above with no prior mask, so the
  /// forwarder is defined once here. Implementations re-expose it with a using-declaration.
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask(cudf::column_view const& probe,
                                                           int device_id,
                                                           ::cuda::stream_ref stream,
                                                           rmm::device_async_resource_ref mr) const
  {
    return compute_mask(probe, /*prior_mask_words=*/nullptr, device_id, stream, mr);
  }
};

/**
 * @brief Hash membership filter: exact for integer keys, no false negatives for string keys
 *
 * String keys are stored as 64-bit XXHash_64 fingerprints (see `membership_key_domain`), so two
 * distinct strings sharing a fingerprint pass a probe the authoritative join then drops. The
 * backing set reserves one sentinel value it cannot store (`numeric_limits::min()` for signed
 * reps, `::max()` for unsigned and string fingerprints); probes equal to it are kept to avoid
 * false negatives. Null build keys are compacted out; NULL-safe admission instead preserves
 * NULL probe rows independently of membership.
 */
class sirius_dynamic_in_list_filter final : public sirius_dynamic_filter,
                                            public sirius_mask_applicable,
                                            public sirius_device_replicable {
 public:
  /**
   * @brief Builds a persistent set from keys of a supported type (see
   * `membership_key_supported`), excluding nulls
   *
   * The set is typed at the key's rep: a build column arriving at a narrowed carrier (INT8/INT16,
   * UINT8/UINT16, DECIMAL32 for a DECIMAL64 key) widens per element into a 32-bit set; a temporal
   * column is read through its integer storage (int32 epoch days, int64 ticks); a DECIMAL128
   * column narrows into the int64 set once `membership_build_fits_rep` has verified it; a STRING
   * build column is hashed once into a UINT64 fingerprint set. `size()` reports the valid keys
   * stored.
   *
   * @pre The backing storage for @p keys remains valid until work enqueued on @p stream completes.
   * @throw std::invalid_argument if @p keys is unsupported or its values do not fit the key rep
   * @throw std::runtime_error if the current CUDA device cannot be identified
   * @throw std::logic_error if the validated key type changes during construction
   */
  sirius_dynamic_in_list_filter(cudf::column_view const& keys,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr);

  /**
   * @brief Builds a persistent set from keys already prepared at `domain`'s rep (see
   * `prepare_build_keys`)
   *
   * @pre The storage for `prepared` remains valid until work enqueued on `stream` completes.
   * @throw std::invalid_argument if `prepared` is not a non-null column of
   * `membership_rep_type(domain)`
   * @throw std::runtime_error if the current CUDA device cannot be identified
   */
  sirius_dynamic_in_list_filter(membership_key_domain const& domain,
                                cudf::column_view const& prepared,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr);

  ~sirius_dynamic_in_list_filter() override;

  [[nodiscard]] sirius_dynamic_filter_kind kind() const override
  {
    return sirius_dynamic_filter_kind::IN_LIST;
  }

  using sirius_mask_applicable::compute_mask;
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const override;

  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask_if(
    cudf::column_view const& probe,
    cudf::column_view const& prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const override;

  [[nodiscard]] bool prepare_fused_probe(cudf::column_view const& probe,
                                         int device_id,
                                         detail::fused_probe& out) const override;

  void replicate_to_devices(std::span<dynamic_filter_replica_space const> spaces) override;
  [[nodiscard]] bool is_available_on_device(int device_id) const noexcept override;

  [[nodiscard]] std::size_t replica_count() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] bool has_persistent_set() const noexcept;
  [[nodiscard]] membership_key_domain const& domain() const noexcept { return _domain; }
  [[nodiscard]] static bool supports(cudf::column_view const& keys) noexcept;
  /**
   * @brief Whether `valid_rows` valid keys of `key_type` can be stored; any count can.
   */
  [[nodiscard]] static bool supports(cudf::data_type key_type, std::size_t valid_rows) noexcept;
  /// Baseline footprint of a set over @p num_keys keys of @p key_type, sized at the key's rep.
  [[nodiscard]] static std::size_t estimated_set_bytes(std::size_t num_keys,
                                                       cudf::data_type key_type) noexcept;
  /**
   * @brief Slots of the set built over `num_keys` keys at `capacity_factor` slots per key: the
   * constructor's capacity rounded to a valid cuco extent.
   */
  [[nodiscard]] static std::size_t set_slots(std::size_t num_keys,
                                             std::size_t capacity_factor) noexcept;
  /**
   * @brief Bytes of this filter's source set.
   */
  [[nodiscard]] std::size_t storage_bytes() const noexcept;

 private:
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask_impl(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    bool const* prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const;

  /**
   * @brief Builds the set from `prepared` at `domain`'s rep; shared by both constructors.
   */
  void construct(membership_key_domain const& domain,
                 cudf::column_view const& prepared,
                 ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr);

  membership_key_domain _domain{};
  std::size_t _num_keys = 0;

  struct set_impl;
  std::unique_ptr<set_impl> _set;
};

/**
 * @brief Linear membership over a small key set of a supported type
 *
 * Needles are stored at the key's rep (see `membership_key_domain`): integer, temporal, and
 * decimal needles compare exactly; string needles are 64-bit fingerprints compared against the
 * probe's in-kernel fingerprint, so the filter has no false negatives rather than being exact.
 * Null build keys are compacted out; `supports()` and `size()` count the valid keys.
 */
class sirius_dynamic_small_in_list_filter final : public sirius_dynamic_filter,
                                                  public sirius_mask_applicable,
                                                  public sirius_device_replicable {
 public:
  static constexpr std::size_t k_max_keys = 12;

  /**
   * @brief Copies a small build-key set into device-local storage
   *
   * @pre The backing storage for @p keys remains valid until the copy on @p stream completes.
   * @throw std::invalid_argument if @p keys is unsupported or its values do not fit the key rep
   * @throw std::runtime_error if the current CUDA device cannot be identified
   */
  sirius_dynamic_small_in_list_filter(cudf::column_view const& keys,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr);

  /**
   * @brief Copies 1 to `k_max_keys` keys already prepared at `domain`'s rep (see
   * `prepare_build_keys`) into device-local storage
   *
   * @pre The storage for `prepared` remains valid until the copy on `stream` completes.
   * @throw std::invalid_argument if `prepared` is not a non-null column of
   * `membership_rep_type(domain)` with 1 to `k_max_keys` rows
   * @throw std::runtime_error if the current CUDA device cannot be identified
   */
  sirius_dynamic_small_in_list_filter(membership_key_domain const& domain,
                                      cudf::column_view const& prepared,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr);

  ~sirius_dynamic_small_in_list_filter() override;

  sirius_dynamic_small_in_list_filter(sirius_dynamic_small_in_list_filter const&) = delete;
  sirius_dynamic_small_in_list_filter& operator=(sirius_dynamic_small_in_list_filter const&) =
    delete;
  sirius_dynamic_small_in_list_filter(sirius_dynamic_small_in_list_filter&&)            = delete;
  sirius_dynamic_small_in_list_filter& operator=(sirius_dynamic_small_in_list_filter&&) = delete;

  [[nodiscard]] sirius_dynamic_filter_kind kind() const override
  {
    return sirius_dynamic_filter_kind::IN_LIST;
  }

  using sirius_mask_applicable::compute_mask;
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const override;

  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask_if(
    cudf::column_view const& probe,
    cudf::column_view const& prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const override;

  [[nodiscard]] bool prepare_fused_probe(cudf::column_view const& probe,
                                         int device_id,
                                         detail::fused_probe& out) const override;

  void replicate_to_devices(std::span<dynamic_filter_replica_space const> spaces) override;
  [[nodiscard]] bool is_available_on_device(int device_id) const noexcept override;

  [[nodiscard]] std::size_t replica_count() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] membership_key_domain const& domain() const noexcept { return _domain; }
  [[nodiscard]] static bool supports(cudf::column_view const& keys) noexcept;
  /**
   * @brief Whether `valid_rows` valid keys of `key_type` fit: 1 to `k_max_keys` of a supported
   * type.
   */
  [[nodiscard]] static bool supports(cudf::data_type key_type, std::size_t valid_rows) noexcept;

 private:
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask_impl(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    bool const* prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const;

  /**
   * @brief Copies `prepared` into the needle store; shared by both constructors.
   */
  void construct(membership_key_domain const& domain,
                 cudf::column_view const& prepared,
                 ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr);

  membership_key_domain _domain{};

  struct needle_store;
  std::unique_ptr<needle_store> _store;
};

/**
 * @brief Probabilistic membership filter with no false negatives
 *
 * False positives pass extra rows to the authoritative join.
 */
class sirius_dynamic_bloom_filter final : public sirius_dynamic_filter,
                                          public sirius_mask_applicable,
                                          public sirius_device_replicable {
 public:
  /**
   * @brief Builds a Bloom filter from keys of a supported type (see `membership_key_supported`),
   * excluding nulls
   *
   * Unlike the IN-list column constructors, this one compacts nulls itself rather than through
   * `prepare_build_keys`, so it stays an independent reference for the prepared and accumulated
   * Bloom paths.
   *
   * @pre Key storage remains valid until work enqueued on @p stream completes.
   * @throw std::invalid_argument if @p keys is unsupported or its values do not fit the key rep
   * @throw std::runtime_error if the current CUDA device cannot be identified
   * @throw std::logic_error if the validated key type changes during construction
   */
  sirius_dynamic_bloom_filter(cudf::column_view const& keys,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr);

  /**
   * @brief Builds a Bloom filter sized for @p capacity_keys keys (0: for the non-null rows of
   * @p keys), whatever @p keys holds, so filters built apart with the same capacity can be ORed
   * together (merge_from()).
   */
  sirius_dynamic_bloom_filter(cudf::column_view const& keys,
                              std::size_t capacity_keys,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr);

  /**
   * @brief Builds a Bloom filter from keys already prepared at `domain`'s rep (see
   * `prepare_build_keys`), sized for their count
   *
   * Sets the same bits the column constructor sets for the same valid keys.
   *
   * @pre The storage for `prepared` remains valid until work enqueued on `stream` completes.
   * @throw std::invalid_argument if `prepared` is not a non-null column of
   * `membership_rep_type(domain)`
   * @throw std::runtime_error if the current CUDA device cannot be identified
   */
  sirius_dynamic_bloom_filter(membership_key_domain const& domain,
                              cudf::column_view const& prepared,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr);
  ~sirius_dynamic_bloom_filter() override;

  sirius_dynamic_bloom_filter(sirius_dynamic_bloom_filter const&)            = delete;
  sirius_dynamic_bloom_filter& operator=(sirius_dynamic_bloom_filter const&) = delete;

  [[nodiscard]] sirius_dynamic_filter_kind kind() const override
  {
    return sirius_dynamic_filter_kind::BLOOM;
  }

  using sirius_mask_applicable::compute_mask;
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const override;

  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask_if(
    cudf::column_view const& probe,
    cudf::column_view const& prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const override;

  [[nodiscard]] bool prepare_fused_probe(cudf::column_view const& probe,
                                         int device_id,
                                         detail::fused_probe& out) const override;

  void replicate_to_devices(std::span<dynamic_filter_replica_space const> spaces) override;
  [[nodiscard]] bool is_available_on_device(int device_id) const noexcept override;

  [[nodiscard]] std::size_t replica_count() const noexcept;
  [[nodiscard]] membership_key_domain const& domain() const noexcept { return _domain; }
  [[nodiscard]] static bool supports(cudf::data_type t) noexcept;
  [[nodiscard]] static std::size_t estimated_bytes(std::size_t num_keys) noexcept;

  /// The source replica's bit storage on the device: equal sizes and domains mean the same layout.
  [[nodiscard]] void const* storage() const;
  [[nodiscard]] std::size_t storage_bytes() const;

  /**
   * @brief ORs another filter's bit storage into the source replica, which then also holds that
   * filter's keys. Call before replicate_to_devices().
   *
   * @param words Device storage of a filter of this size and domain, as storage() gives it.
   * @param bytes The size of @p words; must equal storage_bytes().
   * @param stream The stream the OR runs on, after whatever wrote @p words.
   * @throw std::invalid_argument when @p bytes is not this filter's storage_bytes(), or @p words
   * is on another GPU
   * @throw std::logic_error when this filter is on more than one GPU
   */
  void merge_from(void const* words, std::size_t bytes, ::cuda::stream_ref stream);

 private:
  [[nodiscard]] std::unique_ptr<cudf::column> compute_mask_impl(
    cudf::column_view const& probe,
    std::uint32_t const* prior_mask_words,
    bool const* prior_keep,
    int device_id,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const;

  friend class detail::accumulated_bloom_builder;
  membership_key_domain _domain{};
  struct impl;
  sirius_dynamic_bloom_filter(membership_key_domain domain, std::unique_ptr<impl> completed);
  /// Wraps the replicas `detail::accumulated_bloom_builder` published for keys of @p domain.
  [[nodiscard]] static std::shared_ptr<sirius_dynamic_bloom_filter> make_accumulated(
    membership_key_domain domain, std::unique_ptr<impl> completed);
  std::unique_ptr<impl> _impl;
};

/**
 * @brief An upper bound on the device storage either IN-list over `num_keys` keys at `rep` takes
 *
 * The hash IN-list's set at the largest capacity factor it may choose, rounded to a valid cuco
 * extent exactly as its constructor rounds, plus a small IN-list's needles, each charged at the
 * allocation alignment. Never zero.
 */
[[nodiscard]] std::size_t in_list_storage_upper_bound(std::size_t num_keys,
                                                      membership_key_rep rep) noexcept;

class sirius_dynamic_filter_set;

/**
 * @brief An owning observation of one endpoint's immutable filters and producer completion
 */
class dynamic_filter_snapshot final {
 public:
  /**
   * @brief One filter and its target column in the consumer's output schema
   */
  struct entry {
    std::size_t column_index;
    std::shared_ptr<sirius_dynamic_filter const> filter;
  };

  [[nodiscard]] std::span<entry const> entries() const noexcept { return _entries; }
  /**
   * @brief The generation of the snapshot (measured by the number of filters added to the endpoint)
   */
  [[nodiscard]] std::size_t generation() const noexcept { return _entries.size(); }
  /**
   * @brief Indicates if the snapshot represents a terminal state (no more filters will be added to
   *        the endpoint)
   */
  [[nodiscard]] bool terminal() const noexcept { return _terminal; }
  /**
   * @brief Indicates if the snapshot is empty (no filters have been added to the endpoint)
   */
  [[nodiscard]] bool empty() const noexcept { return _entries.empty(); }

 private:
  friend class sirius_dynamic_filter_set;
  std::vector<entry> _entries;
  bool _terminal = false;
};

/**
 * @brief Thread-safe append-only endpoint with identified publication owners
 *
 * Register every producer before freeze_registration(). Only a producer can append filters, and its
 * terminal transition follows its last possible push. Completion never removes an already-visible
 * filter. Snapshots distinguish pending and terminal channels independently of whether filters
 * exist.
 */
class sirius_dynamic_filter_set {
  struct state;

 public:
  enum class completion { PUBLISHED, SKIPPED, FAILED, CANCELLED };

  /**
   * @brief Move-only publication right retaining its channel's state
   *
   * `producer` bundles 2 things:
   *  - The right to append filters (push_filter())
   *  - The responsibility to declare that this producer will not append more filters (finish())
   *
   * Destruction resolves an unfinished producer as skipped. push_filter() and finish() are
   * allocation-free, and finish() is idempotent; subsequent pushes are rejected. Moving or
   * destroying the right requires exclusive ownership, while push_filter() and finish() may race
   * safely.
   */
  class producer final {
   public:
    producer(producer const&)            = delete;
    producer& operator=(producer const&) = delete;
    producer(producer&&) noexcept;
    producer& operator=(producer&&) noexcept;
    ~producer();

    /**
     * @brief Appends a filter to the producer's channel, using room reserved by `register_producer`
     *
     * @param col_idx The column index to append the filter to in the target consumer's output
     *                schema
     * @param filter The filter to append
     * @return true if the filter was appended; false for a null filter, a finished producer, a
     * channel closed to new filters, an ignored column, or a column without remaining room
     */
    [[nodiscard]] bool push_filter(
      std::size_t col_idx, std::shared_ptr<sirius_dynamic_filter const> filter) const noexcept;

    /**
     * @brief Declares that the producer will not append more filters
     *
     * @param result The completion result of the producer
     */
    void finish(completion result = completion::SKIPPED) const noexcept;

   private:
    friend class sirius_dynamic_filter_set;
    producer(std::shared_ptr<state> channel, std::size_t index) noexcept;
    std::shared_ptr<state> _channel;
    std::size_t _index = 0;
  };

  sirius_dynamic_filter_set();
  sirius_dynamic_filter_set(sirius_dynamic_filter_set const&)            = delete;
  sirius_dynamic_filter_set& operator=(sirius_dynamic_filter_set const&) = delete;

  /**
   * @brief Returns a snapshot of the current state of the dynamic filter set.
   *
   * @return A snapshot of the current state of the dynamic filter set, including all filters that
   *         have been added so far.
   * @note The snapshot is valid even if new filters are added or the filter set is destroyed after
   *       the snapshot is taken (the snapshot owns its entries).
   */
  [[nodiscard]] dynamic_filter_snapshot snapshot() const;

  /**
   * @brief Rejects future pushes for these output columns; existing filters remain
   *
   * Call before publication.
   */
  void ignore_columns(std::vector<std::size_t> const& cols);

  /// Filters one key binding publishes at most: one zone map and one membership filter.
  static constexpr std::size_t FILTERS_PER_BINDING = 2;

  /**
   * @brief Registers one producer's target output columns
   *
   * Each entry of `planned_target_columns`, one per key binding, reserves room for
   * `filters_per_column` pushes to its column, so `producer::push_filter` never allocates. An empty
   * vector is unscoped: consumers must treat every column as a possible target, and the producer
   * has no room to push.
   * @return A move-only right to append filters and declare completion for the producer. The
   *         producer handle also holds a shared_ptr to the channel state, so destroying the outer
   *         channel object doesn't invalidate the survivor producer handle.
   */
  [[nodiscard]] producer register_producer(std::vector<std::size_t> planned_target_columns,
                                           std::size_t filters_per_column = FILTERS_PER_BINDING);

  /**
   * @brief Seals the producer set before execution or a manual plan's first observation
   *
   * Idempotent. Before this boundary snapshots are always pending, including an empty channel.
   */
  void freeze_registration() noexcept;

  /**
   * @brief Whether registration is frozen and every producer has finished, so no filter will be
   * added
   *
   * Lock-free and monotone: once true it stays true. Agrees with `snapshot().terminal()`.
   */
  [[nodiscard]] bool terminal() const noexcept;

  [[nodiscard]] bool has_producers() const noexcept;

  /**
   * @brief Get sorted consumer-output ordinals.
   *
   * @note Meaningful only with producers and no unscoped producer.
   */
  [[nodiscard]] std::vector<std::size_t> planned_target_columns() const;

  [[nodiscard]] bool has_unscoped_producer() const noexcept;

  void close_for_new_filters();

  [[nodiscard]] bool accepting_filters() const noexcept;

  [[nodiscard]] bool has_filters() const noexcept;

  /**
   * @brief The number of filters in the dynamic filter set
   *
   * This is a monotonic counter, allowing consumers to detect growth past a snapshot.
   */
  [[nodiscard]] std::size_t filter_count() const noexcept;

 private:
  std::shared_ptr<state> _state;
};

// Resolver results must already belong to the destination AST tree.
using column_ref_resolver_fn = std::function<cudf::ast::expression const&(std::size_t col_idx)>;

/**
 * @brief ANDs all AST-capable filters into @p tree
 *
 * Returns @p existing_root unchanged when none apply. Resolver output and the returned root belong
 * to @p tree; filter-owned scalars must outlive it.
 */
[[nodiscard]] cudf::ast::expression const& merge_ast_dynamic_filters_into_tree(
  cudf::ast::tree& tree,
  cudf::ast::expression const& existing_root,
  dynamic_filter_snapshot const& filters,
  column_ref_resolver_fn const& column_ref_resolver);

}  // namespace sirius::op
