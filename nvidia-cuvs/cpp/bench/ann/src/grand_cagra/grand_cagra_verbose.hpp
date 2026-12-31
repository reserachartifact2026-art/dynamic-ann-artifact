/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdlib>
#include <cstring>

namespace cuvs::bench::detail {

inline auto grand_cagra_verbose_logging_enabled() -> bool
{
  auto* value = std::getenv("CUVS_BENCH_GRAND_CAGRA_VERBOSE");
  return value && std::strcmp(value, "1") == 0;
}

}  // namespace cuvs::bench::detail