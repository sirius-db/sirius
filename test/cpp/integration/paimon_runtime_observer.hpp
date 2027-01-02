// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sirius::test::paimon_runtime {
struct role_anchor {
  std::string_view role;
  void const* address;
};

namespace detail {
class file {
 public:
  explicit file(std::filesystem::path const& path)
    : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK))
  {
    if (fd_ < 0) throw std::runtime_error("Cannot open observer image: " + path.string());
  }
  ~file() { ::close(fd_); }
  file(file const&)            = delete;
  file& operator=(file const&) = delete;
  int get() const { return fd_; }

 private:
  int fd_;
};

struct image {
  std::filesystem::path path;
  std::string digest;
  struct stat status;
};

inline std::string hex_digest(std::array<unsigned char, 32> const& hash)
{
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(64);
  for (auto byte : hash) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}

inline std::string digest_bytes(std::string const& bytes)
{
  std::array<unsigned char, 32> hash{};
  unsigned size{};
  if (EVP_Digest(bytes.data(), bytes.size(), hash.data(), &size, EVP_sha256(), nullptr) != 1 ||
      size != hash.size())
    throw std::runtime_error("Cannot hash runtime mappings");
  return hex_digest(hash);
}

inline struct stat image_stat(int fd)
{
  struct stat status{};
  if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0)
    throw std::runtime_error("Observer image is not a readable regular file");
  return status;
}

inline image read_image(std::filesystem::path const& path, file const& input)
{
  auto const status = image_stat(input.get());
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(),
                                                                  EVP_MD_CTX_free);
  std::array<char, 64 * 1024> buffer{};
  if (!context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("Cannot initialize observer image digest");
  for (off_t offset = 0; offset < status.st_size;) {
    auto count = ::pread(input.get(), buffer.data(), buffer.size(), offset);
    if (count == -1 && errno == EINTR) continue;
    if (count <= 0 || count > status.st_size - offset ||
        EVP_DigestUpdate(context.get(), buffer.data(), count) != 1)
      throw std::runtime_error("Cannot hash observer image: " + path.string());
    offset += count;
  }
  auto const after = image_stat(input.get());
  std::array<unsigned char, 32> hash{};
  unsigned size{};
  if (after.st_size != status.st_size || after.st_mtim.tv_sec != status.st_mtim.tv_sec ||
      after.st_mtim.tv_nsec != status.st_mtim.tv_nsec ||
      after.st_ctim.tv_sec != status.st_ctim.tv_sec ||
      after.st_ctim.tv_nsec != status.st_ctim.tv_nsec ||
      EVP_DigestFinal_ex(context.get(), hash.data(), &size) != 1 || size != hash.size())
    throw std::runtime_error("Observer image changed during capture: " + path.string());
  return {path, hex_digest(hash), status};
}

inline void require_mapping(std::string const& maps, image const& object, void const* anchor)
{
  auto const address = reinterpret_cast<uintptr_t>(anchor);
  std::istringstream lines(maps);
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string range, flags, offset, device, path;
    uint64_t inode{};
    if (!(fields >> range >> flags >> offset >> device >> inode) || flags.size() < 3 ||
        flags[2] != 'x' || inode == 0)
      continue;
    std::getline(fields >> std::ws, path);
    if (path != object.path.string() || inode != object.status.st_ino) continue;
    auto const colon = device.find(':');
    auto const dash  = range.find('-');
    if (colon == std::string::npos || dash == std::string::npos) continue;
    if (std::stoul(device.substr(0, colon), nullptr, 16) != ::major(object.status.st_dev) ||
        std::stoul(device.substr(colon + 1), nullptr, 16) != ::minor(object.status.st_dev))
      continue;
    if (!anchor || (std::stoull(range.substr(0, dash), nullptr, 16) <= address &&
                    address < std::stoull(range.substr(dash + 1), nullptr, 16)))
      return;
  }
  throw std::runtime_error("Observer image lacks the recorded executable mapping: " +
                           object.path.string());
}

inline void quote(std::ostream& stream, std::string_view value)
{
  constexpr char digits[] = "0123456789abcdef";
  stream << '"';
  for (unsigned char ch : value) {
    if (ch == '"' || ch == '\\')
      stream << '\\' << static_cast<char>(ch);
    else if (ch < 32)
      stream << "\\u00" << digits[ch >> 4] << digits[ch & 15];
    else
      stream << static_cast<char>(ch);
  }
  stream << '"';
}

inline void write(std::ostream& stream, image const& object)
{
  stream << "{\"path\":";
  quote(stream, object.path.string());
  stream << ",\"sha256\":\"" << object.digest << "\",\"device\":" << object.status.st_dev
         << ",\"inode\":" << object.status.st_ino << '}';
}
}  // namespace detail

// Caller keeps the loaded extension alive through observe().
inline void const* loaded_entry(std::filesystem::path const& path, char const* symbol)
{
  std::unique_ptr<void, int (*)(void*)> module(::dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD),
                                               ::dlclose);
  link_map* expected{};
  if (!module || ::dlinfo(module.get(), RTLD_DI_LINKMAP, &expected) != 0)
    throw std::runtime_error("Observer module is not loaded: " + path.string());
  auto* entry = ::dlsym(module.get(), symbol);
  void* owner{};
  Dl_info info{};
  if (!entry || !::dladdr1(entry, &info, &owner, RTLD_DL_LINKMAP) || owner != expected)
    throw std::runtime_error("Observer entry ownership mismatch: " + std::string(symbol));
  return entry;
}

inline void observe(std::filesystem::path const& output, std::initializer_list<role_anchor> roles)
{
  detail::file exe_fd("/proc/self/exe");
  auto const exe = detail::read_image(std::filesystem::canonical("/proc/self/exe"), exe_fd);
  std::ifstream stream("/proc/self/maps", std::ios::binary);
  if (!stream) throw std::runtime_error("Cannot read /proc/self/maps");
  std::string maps{std::istreambuf_iterator<char>(stream), {}};
  if (maps.empty()) throw std::runtime_error("Missing observer mappings");
  auto write_evidence = [&](char const* name, std::string const& contents) {
    std::ofstream file(output / name, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << contents;
    file.close();
  };
  write_evidence("runtime-maps.txt", maps);
  detail::require_mapping(maps, exe, nullptr);

  std::ostringstream receipt;
  receipt << "{\"pid\":" << ::getpid() << ",\"binary_sha256\":\"" << exe.digest
          << "\",\"maps_sha256\":\"" << detail::digest_bytes(maps) << "\",\"images\":{";
  bool first = true;
  for (auto const& role : roles) {
    Dl_info owner{};
    if (!role.address || !::dladdr(role.address, &owner) || !owner.dli_fname)
      throw std::runtime_error("Observer role has no loaded owner: " + std::string(role.role));
    auto const path    = std::filesystem::canonical(owner.dli_fname);
    auto const& object = path == exe.path ? exe : detail::read_image(path, detail::file(path));
    detail::require_mapping(maps, object, role.address);
    if (!first) receipt << ',';
    first = false;
    detail::quote(receipt, role.role);
    receipt << ':';
    detail::write(receipt, object);
  }
  receipt << "}}\n";
  write_evidence("runtime-identity.json", receipt.str());
}
}  // namespace sirius::test::paimon_runtime
