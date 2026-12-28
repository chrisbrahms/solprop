// SPDX-FileCopyrightText: 2026 John C. Travers and contributors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// PROTOTYPE for solprop SEP 5: a solid's carrier density along one node's time row,
// with the discretisation of solprop's `carrier_density` (nonlinear/solid_plasma.py),
// for no avalanche and the simple one.

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <vector>

namespace solprop_native {

/** A solid's constants, in the order `Problem::Plasma::solid` holds them. */
struct SolidLaws {
  double drive{}, twice_gap{}, impact{}, impact_quiver{}, units{}, removal{};
  bool saturates{}, avalanche{};
};

[[nodiscard]] inline SolidLaws solid_laws(const std::vector<double>& values) {
  return {.drive = values[0],
          .twice_gap = values[1],
          .impact = values[2],
          .impact_quiver = values[3],
          .units = values[4],
          .removal = values[5],
          .saturates = values[6] != 0.0,
          .avalanche = values[7] != 0.0};
}

/**
 * Integrate the density over one row: `rate_at(i)` in m^-3 s^-1, `square_at(i)` the
 * squared amplitude, `density_at(i)` the row written, m^-3.
 *
 * dn/dt = s + g n is stepped as n' = e (n + dt s/2) + dt s'/2 with e the exponential of
 * the trapezoid of g: the reference's integrating factor without its overflow.
 */
template <class Rate, class Square, class Density>
KOKKOS_INLINE_FUNCTION void solid_density(const SolidLaws& laws, const std::size_t n_to,
                                          const double dt, const Rate& rate_at,
                                          const Square& square_at,
                                          const Density& density_at) {
  const auto impact_at = [&](const std::size_t i) {
    if (!laws.avalanche)
      return 0.0;
    const double square = square_at(i);
    return laws.impact * square / (1.0 + laws.impact_quiver * square);
  };
  const double half = 0.5 * dt;
  const bool saturating = laws.avalanche && laws.saturates;
  if (!saturating) {
    const auto growth_at = [&](const std::size_t i) {
      return impact_at(i) - rate_at(i) / laws.units - laws.removal;
    };
    double n = 0.0;
    double source = rate_at(0);
    double growth = growth_at(0);
    density_at(0) = 0.0;
    for (std::size_t i = 1; i < n_to; ++i) {
      const double next_source = rate_at(i);
      const double next_growth = growth_at(i);
      n = Kokkos::exp(half * (growth + next_growth)) * (n + half * source) +
          half * next_source;
      density_at(i) = n;
      source = next_source;
      growth = next_growth;
    }
    return;
  }
  // The reference's substitution m = n / (1 - n/N0), iterated three times.
  for (std::size_t i = 0; i < n_to; ++i)
    density_at(i) = 0.0;
  bool strong = false;
  for (int pass = 0; pass < 3; ++pass) {
    const auto growth_at = [&](const std::size_t i) {
      const double left = Kokkos::max(1.0 - density_at(i) / laws.units, 0.5);
      return impact_at(i) + rate_at(i) / laws.units - laws.removal / left;
    };
    strong = false;
    double largest = 0.0;
    double m = 0.0;
    double source = rate_at(0);
    double growth = growth_at(0);
    for (std::size_t i = 1; i < n_to; ++i) {
      const double next_source = rate_at(i);
      const double next_growth = growth_at(i);
      m = Kokkos::exp(half * (growth + next_growth)) * (m + half * source) +
          half * next_source;
      const double n = m / (1.0 + m / laws.units);
      density_at(i) = n;
      largest = Kokkos::max(largest, n);
      if (!(n < 0.1 * laws.units))
        strong = true;
      source = next_source;
      growth = next_growth;
    }
    // Pass k leaves a relative error of order (n T / (N0 tau))^k. Stop where that is
    // below rounding: most of a beam holds almost no carriers.
    const double share = largest / laws.units * (1.0 + laws.removal * dt *
                                                           static_cast<double>(n_to));
    if (share < 1e-15 || (pass == 1 && share < 1e-8))
      break;
  }
  if (!strong)
    return;
  // Near full ionisation: the exponential Rosenbrock steps of `_saturating_share`.
  double x = 0.0;
  density_at(0) = 0.0;
  for (std::size_t i = 0; i + 1 < n_to; ++i) {
    const double w = 0.5 * (rate_at(i) + rate_at(i + 1)) / laws.units;
    const double g = 0.5 * (impact_at(i) + impact_at(i + 1));
    const double slope = (w + g * x) * (1.0 - x) - laws.removal * x;
    const double step = (g * (1.0 - 2.0 * x) - w - laws.removal) * dt;
    x += dt * slope *
         (Kokkos::abs(step) < 1e-8 ? 1.0 : Kokkos::expm1(step) / step);
    density_at(i + 1) = x * laws.units;
  }
}

} // namespace solprop_native
