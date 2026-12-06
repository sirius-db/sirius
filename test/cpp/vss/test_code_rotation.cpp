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

#include <cudf/utilities/default_stream.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <vss/cluster_lists.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

/// cuVS's fht_kac rotation of one row zero-padded to p components, in double: four rounds of a
/// sign flip (round r flips component e when bit r p + e of @p flips is set), a Hadamard transform
/// over t = 2^floor(log2 p) components at offset 0 (even rounds) or p - t (odd rounds) scaled by
/// 1/sqrt(t), and, when t < p, a Kac step mapping each pair (e, e + p/2) to (a + b, a - b)/sqrt 2.
std::vector<double> exact_fht_kac(float const* x,
                                  std::int64_t d,
                                  std::int64_t p,
                                  std::vector<std::uint8_t> const& flips)
{
  std::vector<double> v(static_cast<std::size_t>(p), 0.0);
  for (std::int64_t e = 0; e < d; ++e) {
    v[e] = x[e];
  }
  std::int64_t t = 1;
  while (2 * t <= p) {
    t *= 2;
  }
  for (std::int64_t r = 0; r < 4; ++r) {
    for (std::int64_t e = 0; e < p; ++e) {
      auto const bit = r * p + e;
      if ((flips[bit / 8] >> (bit % 8)) & 1) { v[e] = -v[e]; }
    }
    auto const base = (r % 2 == 1) ? p - t : 0;
    for (std::int64_t s = 1; s < t; s *= 2) {
      for (std::int64_t i = 0; i < t; ++i) {
        if ((i & s) != 0) { continue; }
        auto const a = v[base + i], b = v[base + i + s];
        v[base + i]     = a + b;
        v[base + i + s] = a - b;
      }
    }
    for (std::int64_t i = 0; i < t; ++i) {
      v[base + i] /= std::sqrt(static_cast<double>(t));
    }
    if (t < p) {
      for (std::int64_t i = 0; i < p / 2; ++i) {
        auto const a = v[i], b = v[i + p / 2];
        v[i]         = (a + b) / std::sqrt(2.0);
        v[i + p / 2] = (a - b) / std::sqrt(2.0);
      }
    }
  }
  return v;
}

/// The [p x p] matmul rotation Q of one row zero-padded to p components, in double: Q x.
std::vector<double> exact_matmul(float const* x,
                                 std::int64_t d,
                                 std::int64_t p,
                                 std::vector<float> const& q)
{
  std::vector<double> v(static_cast<std::size_t>(p), 0.0);
  for (std::int64_t i = 0; i < p; ++i) {
    for (std::int64_t k = 0; k < d; ++k) {
      v[i] += static_cast<double>(q[i * p + k]) * x[k];
    }
  }
  return v;
}

}  // namespace

// The int8 bounds take a rotated row to be within rotation_slack |x| of an exact rotation.
// rotate_rows over make_code_rotator's rotation is checked against it computed in double for every
// INT8 width class: matmul (padded or not) up to 64, fht_kac above (padded and not, powers of two
// and not), and batches on both sides of cuVS's fht_kac warp / cooperative kernel switch.
TEST_CASE("rotate_rows stays within rotation_slack of the exact rotation", "[vss]")
{
  namespace rabitq  = cuvs::preprocessing::quantize::rabitq;
  auto const stream = cudf::get_default_stream();
  raft::device_resources res{stream};
  auto const mr = rmm::mr::get_current_device_resource_ref();
  std::mt19937 gen(3);
  std::normal_distribution<float> normal(0.f, 3.f);
  for (std::int64_t const d : {16, 32, 48, 64, 80, 96, 112, 144, 240, 256}) {
    auto const rot   = sirius::vss::make_code_rotator(res, d, 11);
    auto const p     = rot.padded_dim;
    auto const slack = sirius::vss::rotation_slack(res, rot);
    bool const dense = rot.kind == rabitq::rotator_kind::matmul;
    REQUIRE(dense == (d <= 64));
    std::vector<std::uint8_t> flips(dense ? 0 : static_cast<std::size_t>(rot.flip_bits.extent(0)));
    std::vector<float> q(dense ? static_cast<std::size_t>(p * p) : 0);
    if (dense) {
      REQUIRE(cudaMemcpy(q.data(),
                         rot.rotation_matrix.data_handle(),
                         q.size() * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    } else {
      REQUIRE(cudaMemcpy(
                flips.data(), rot.flip_bits.data_handle(), flips.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
    }
    for (std::int64_t const rows : {std::int64_t{37}, std::int64_t{1000}}) {
      INFO("d " << d << ", rows " << rows);
      std::vector<float> x(static_cast<std::size_t>(rows * d));
      for (auto& v : x) {
        v = normal(gen);
      }
      rmm::device_uvector<float> dx(x.size(), stream);
      rmm::device_uvector<float> dy(static_cast<std::size_t>(rows * p), stream);
      REQUIRE(cudaMemcpy(dx.data(), x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
      sirius::vss::rotate_rows(res, rot, dx.data(), rows, d, dy.data(), mr);
      std::vector<float> got(dy.size());
      stream.sync();
      REQUIRE(cudaMemcpy(got.data(), dy.data(), got.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      double worst = 0;
      for (std::int64_t i = 0; i < rows; ++i) {
        auto const exact = dense ? exact_matmul(x.data() + i * d, d, p, q)
                                 : exact_fht_kac(x.data() + i * d, d, p, flips);
        double err = 0, norm = 0;
        for (std::int64_t e = 0; e < p; ++e) {
          auto const diff = static_cast<double>(got[i * p + e]) - exact[e];
          err += diff * diff;
        }
        for (std::int64_t e = 0; e < d; ++e) {
          norm += static_cast<double>(x[i * d + e]) * x[i * d + e];
        }
        worst = std::max(worst, std::sqrt(err / norm));
      }
      INFO("worst |error| / |x| " << worst << ", slack " << slack);
      REQUIRE(worst <= slack);
    }
  }
}
