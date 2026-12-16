// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

#include "paimon_e2e_route.hpp"

#include <iostream>

int main(int argc, char** argv)
{
  if (argc != 11) return 2;
  try {
    auto const root = std::filesystem::path(argv[1]);
    auto const read = [&](std::string const& name) { return paimon_q::read_file(root / name); };
    paimon_q::require_gpu(read("sql.log"),
                          argv[2],
                          read,
                          {std::stoull(argv[3]),
                           std::stoull(argv[4]),
                           std::stoull(argv[5]),
                           std::stoull(argv[6]),
                           std::stoull(argv[7]),
                           std::string_view(argv[8]) == "1"},
                          {std::stoull(argv[9]), std::stoull(argv[10])});
  } catch (paimon_q::cpu_route_rejection const& error) {
    std::cerr << error.what() << '\n';
    return 3;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
