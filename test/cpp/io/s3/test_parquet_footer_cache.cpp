// Copyright 2026 Sirius Contributors
// SPDX-License-Identifier: Apache-2.0
#include "io/s3/parquet_footer_cache.hpp"

#include <catch.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

using cucascade::io::cache::metadata_store;
using cucascade::io::rest::rest_io_object;
using sirius::io::s3::parquet_footer_bytes;
using sirius::io::s3::parquet_footer_cache;

constexpr std::size_t kib = 1024;

/// @p size bytes shaped as a Parquet file whose footer takes @p footer_bytes.
std::vector<std::uint8_t> parquet_like(std::size_t size, std::size_t footer_bytes)
{
  std::vector<std::uint8_t> bytes(size);
  for (std::size_t i = 0; i < size; ++i) {
    bytes[i] = static_cast<std::uint8_t>((i * 131) >> 3);
  }
  std::string const magic = "PAR1";
  std::copy(magic.begin(), magic.end(), bytes.begin());
  for (std::size_t i = 0; i < 4; ++i) {
    bytes[size - 8 + i] = static_cast<std::uint8_t>(footer_bytes >> (8 * i));
  }
  std::copy(magic.begin(), magic.end(), bytes.end() - 4);
  return bytes;
}

std::shared_ptr<rest_io_object> open(std::size_t size, std::string etag)
{
  return std::make_shared<rest_io_object>(
    "s3://bucket/a.parquet", "bucket", "a.parquet", size, std::move(etag));
}

void keep(parquet_footer_cache& cache,
          std::vector<std::uint8_t> const& file,
          std::size_t begin,
          std::size_t end)
{
  cache.keep(begin, end - begin, file.data() + begin);
}

/// Whether a new open with @p etag is served the bytes [@p begin, end of @p file).
bool serves(metadata_store& store,
            std::vector<std::uint8_t> const& file,
            std::size_t begin,
            std::string const& etag = "\"v1\"")
{
  auto const object = open(file.size(), etag);
  parquet_footer_cache cache(store, *object);
  std::vector<std::uint8_t> out(file.size() - begin);
  if (!cache.read(begin, out.size(), out.data())) { return false; }
  CHECK(std::equal(out.begin(), out.end(), file.begin() + static_cast<std::ptrdiff_t>(begin)));
  return true;
}

std::shared_ptr<parquet_footer_bytes> kept(metadata_store& store, std::size_t size)
{
  return std::dynamic_pointer_cast<parquet_footer_bytes>(
    store.get_metadata(*open(size, "\"v1\""), parquet_footer_cache::profile));
}

}  // namespace

TEST_CASE("Parquet footer cache serves a later open of the same object", "[s3][footer_cache]")
{
  auto const file = parquet_like(100 * kib, 2 * kib);
  metadata_store store;
  auto const object = open(file.size(), "\"v1\"");
  parquet_footer_cache cache(store, *object);

  std::vector<std::uint8_t> out(8);
  CHECK_FALSE(cache.read(file.size() - 8, 8, out.data()));
  keep(cache, file, 0, 4 * kib);  // column data is not kept
  CHECK_FALSE(serves(store, file, file.size() - 8));

  keep(cache, file, file.size() - 16 * kib, file.size());
  CHECK(serves(store, file, file.size() - 8));
  CHECK(serves(store, file, file.size() - 16 * kib));
  CHECK_FALSE(serves(store, file, file.size() - 16 * kib - 1));

  SECTION("and tells which listed version it holds")
  {
    std::string const path = "s3://bucket/a.parquet";
    CHECK(parquet_footer_cache::holds(store, path, file.size(), "\"v1\""));
    CHECK_FALSE(parquet_footer_cache::holds(store, path, file.size(), "\"v2\""));
    CHECK_FALSE(parquet_footer_cache::holds(store, path, file.size() + 1, "\"v1\""));
    CHECK_FALSE(parquet_footer_cache::holds(store, path, file.size(), ""));
    CHECK_FALSE(parquet_footer_cache::holds(store, "s3://bucket/b.parquet", file.size(), "\"v1\""));
  }
  SECTION("not after the object changes")
  {
    CHECK_FALSE(serves(store, file, file.size() - 8, "\"v2\""));
    // A datasource reports every version it opens; a newer one frees the kept bytes.
    store.open_observed(*open(file.size(), "\"v2\""));
    CHECK(store.statistics().entries == 0);
  }
  SECTION("and the canonical profile stays free for the parsed footer")
  {
    CHECK_FALSE(store.has_path("s3://bucket/a.parquet"));
  }
}

TEST_CASE("Parquet footer cache assembles a footer longer than the first read",
          "[s3][footer_cache]")
{
  auto const file   = parquet_like(400 * kib, 100 * kib);
  auto const footer = file.size() - 8 - 100 * kib;
  auto const tail   = file.size() - 16 * kib;
  metadata_store store;
  auto const object = open(file.size(), "\"v1\"");
  parquet_footer_cache cache(store, *object);
  keep(cache, file, tail, file.size());
  CHECK_FALSE(serves(store, file, file.size() - 8));

  SECTION("in one read") { keep(cache, file, footer, file.size() - 8); }
  SECTION("in pieces, in any order")
  {
    keep(cache, file, footer + 60 * kib, file.size() - 8);
    CHECK_FALSE(serves(store, file, file.size() - 8));
    keep(cache, file, footer, footer + 30 * kib);
    keep(cache, file, footer, footer + 30 * kib);  // a repeated piece fills nothing
    CHECK_FALSE(serves(store, file, file.size() - 8));
    keep(cache, file, footer + 30 * kib, footer + 60 * kib);
  }
  CHECK(serves(store, file, footer));
  CHECK(serves(store, file, tail));
}

TEST_CASE("Parquet footer cache keeps only complete plaintext footers of versioned objects",
          "[s3][footer_cache]")
{
  metadata_store store;
  auto file = parquet_like(100 * kib, 2 * kib);
  std::string etag{"\"v1\""};
  SECTION("no ETag") { etag = ""; }
  SECTION("a weak ETag") { etag = "W/\"v1\""; }
  SECTION("another file type") { file.back() = '2'; }
  SECTION("an encrypted footer") { file[file.size() - 1] = 'E'; }
  SECTION("a footer length beyond the file") { file[file.size() - 5] = 0x7f; }
  auto const object = open(file.size(), etag);
  parquet_footer_cache cache(store, *object);
  keep(cache, file, file.size() - 16 * kib, file.size());
  CHECK(store.statistics().entries == 0);
}

TEST_CASE("Parquet footer cache bounds what it keeps of a large read", "[s3][footer_cache]")
{
  auto const size = 4 * 1024 * kib;
  metadata_store store;
  auto const object = open(size, "\"v1\"");
  parquet_footer_cache cache(store, *object);

  SECTION("a read of the whole file keeps its tail")
  {
    auto const file = parquet_like(size, 2 * kib);
    keep(cache, file, 0, size);
    auto const entry = kept(store, size);
    REQUIRE(entry);
    CHECK(entry->size() == parquet_footer_cache::max_tail_bytes);
    CHECK(serves(store, file, size - parquet_footer_cache::max_tail_bytes));
  }
  SECTION("a longer footer is kept whole")
  {
    auto const file = parquet_like(size, 1024 * kib);
    keep(cache, file, 0, size);
    auto const entry = kept(store, size);
    REQUIRE(entry);
    CHECK(entry->offset() == size - 8 - 1024 * kib);
    CHECK(serves(store, file, entry->offset()));
  }
}
