# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Avalanche options against the multiple rate equations at one point in space.

Written by Claude. Prints the largest carrier density over photoionisation alone, for a
Gaussian pulse of 10 TW/cm^2 (internal), no trapping, equal masses. The multiple rate
equations (Rethfeld 2004) are solved here independently of the package.
"""

import numpy as np
from optmat.solid.ionisation import (
    DynamicalAvalanche,
    KeldyshRate,
    NoAvalanche,
    SimpleAvalanche,
    SolidIonisation,
)
from scipy.constants import c, e, epsilon_0, hbar, m_e

from solprop.nonlinear.solid_plasma import carrier_density


def multiple_rate_equations(laws, amplitude, rate, dt):
    """Solve the photon ladder with an impact rate of 1/fs above threshold."""
    photon = hbar * laws.omega
    steps = int(np.ceil(laws.critical_energy(amplitude.max()) / photon))
    climb = np.zeros((steps + 1, steps + 1))
    for j in range(steps):
        climb[j, j] -= 1
        climb[j + 1, j] += 1
    impact = np.zeros_like(climb)
    impact[steps, steps] -= 1e15
    impact[0, steps] += 2e15
    source = np.zeros(steps + 1)
    source[0] = 1
    level, eye = np.zeros(steps + 1), np.eye(steps + 1)
    up = laws.heating_power(amplitude) / photon
    for i in range(len(rate) - 1):
        matrix = impact + 0.5 * (up[i] + up[i + 1]) * climb
        level = np.linalg.solve(
            eye - dt / 2 * matrix,
            (eye + dt / 2 * matrix) @ level + dt / 2 * (rate[i] + rate[i + 1]) * source,
        )
    return level.sum()


CASES = (
    ("SiO2 0.8 um 30 fs tau 1", 0.8e-6, 1.45, 9.0, 1, 30),
    ("SiO2 0.8 um 100 fs tau 1", 0.8e-6, 1.45, 9.0, 1, 100),
    ("SiO2 0.8 um 100 fs tau 10", 0.8e-6, 1.45, 9.0, 10, 100),
    ("SiO2 0.8 um 300 fs tau 1", 0.8e-6, 1.45, 9.0, 1, 300),
    ("YAG 3.1 um 30 fs tau 3", 3.1e-6, 1.78, 6.5, 3, 30),
    ("YAG 3.1 um 100 fs tau 1", 3.1e-6, 1.78, 6.5, 1, 100),
)
print(f"{'case':28s}{'MRE':>8s}{'DRE':>8s}{'simple':>8s}{'old':>10s}  DRE at dt/4")
for name, wavelength, index, gap, tau, fwhm in CASES:
    peak = np.sqrt(2 * 1e17 / (index * epsilon_0 * c))
    pulse = fwhm * 1e-15

    def solve(avalanche, n=4001):
        """Return the final density for one law."""
        t = np.linspace(-2.5, 2.5, n) * pulse
        amplitude = peak * np.exp(-2 * np.log(2) * (t / pulse) ** 2)
        laws = SolidIonisation(
            name, KeldyshRate(wavelength, gap * e, m_e / 2), wavelength, gap * e,
            m_e / 2, m_e, tau * 1e-15, 2.2e28, avalanche=avalanche,
        )  # fmt: skip
        # Power-law photoionisation, small enough never to deplete.
        order = np.floor(gap * e / (hbar * laws.omega)) + 1
        rate = 1e30 * (amplitude / peak) ** (2 * order)
        dt = t[1] - t[0]
        return carrier_density(laws, amplitude, rate, dt)[-1], (
            laws,
            amplitude,
            rate,
            dt,
        )

    alone, arguments = solve(NoAvalanche())
    ladder = multiple_rate_equations(*arguments) / alone
    dre = solve(DynamicalAvalanche())[0] / alone
    fine = solve(DynamicalAvalanche(), 16001)[0] / alone
    simple = solve(SimpleAvalanche())[0] / alone
    old = solve(SimpleAvalanche(corrected=False))[0] / alone
    print(f"{name:28s}{ladder:8.2f}{dre:8.2f}{simple:8.2f}{old:10.1f}  {fine:.2f}")
