# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Ionisation of a solid on an envelope grid (PROTOTYPE for SEP 5).

Written by Claude. The rates and avalanche laws are optmat's
(``optmat.solid.ionisation``); this module integrates the carriers along time and forms
the two currents. It keeps the free-carrier density n and, for the dynamical avalanche,
the carriers' kinetic energy density u:

.. math::

    \dot n &= (W + \Gamma n)(1 - n/N_0) - n/\tau_t \\
    \dot u &= P n - \Gamma \epsilon_c n - u/\tau_t

where the factor on Gamma n is left out by a simple avalanche with ``saturates=False``,
with W the photoionisation rate, Gamma the impact rate per electron, P the Drude power
per electron and epsilon_c the critical energy. Working with u and not the mean energy
u/n avoids the singular 1/n of Deziel et al.'s Eq. 8, to which it is equivalent.

The impact ionisation pays with energy the Drude current already absorbed, so only
photoionisation enters the loss current.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import e

from solprop.nonlinear.responses import ResponseTraits

if TYPE_CHECKING:
    from optmat.solid.ionisation import SolidIonisation

__all__ = ["SolidPlasmaResponse", "carrier_density"]

_LARGEST_EXPONENT = 600.0
"""Below the exponent at which a double overflows, with room for the source."""


@dataclass(frozen=True, eq=False)
class SolidPlasmaResponse:
    """Free carriers of a solid: photoionisation, avalanche, Drude current and loss.

    Attributes
    ----------
    laws : optmat.solid.ionisation.SolidIonisation
        The local laws of the material at the carrier wavelength.
    species : str or None
        Component label; None takes the medium's only one.
    traits : ResponseTraits
        Envelope grids only.
    """

    laws: "SolidIonisation"
    species: str | None = None
    traits: ResponseTraits = field(
        default=ResponseTraits("memory", ("envelope",), "vector_isotropic", ()),
        init=False,
    )

    @property
    def gas(self) -> str:  # numpydoc ignore=RT01
        """The material's name, under the attribute the gas responses use."""
        return self.laws.material


def _cumulative(values: np.ndarray, dt: float) -> np.ndarray:
    """Return the running trapezoid integral along the last axis, from zero."""
    result = np.zeros_like(values)
    np.cumsum(
        0.5 * dt * (values[..., 1:] + values[..., :-1]), axis=-1, out=result[..., 1:]
    )
    return result


def carrier_density(
    laws: "SolidIonisation", amplitude: np.ndarray, rate: np.ndarray, dt: float
) -> np.ndarray:
    """Integrate the free-carrier density along the last axis.

    Parameters
    ----------
    laws : optmat.solid.ionisation.SolidIonisation
        The material's laws.
    amplitude : numpy.ndarray
        Norm of the complex envelope, V/m, time last.
    rate : numpy.ndarray
        Photoionisation rate at those amplitudes, m^-3 s^-1.
    dt : float
        Time spacing, s.

    Returns
    -------
    numpy.ndarray
        Density in m^-3, zero at the first sample.
    """
    from optmat.solid.ionisation import (  # noqa: PLC0415 - optmat is lazy
        DynamicalAvalanche,
        SimpleAvalanche,
    )

    if isinstance(laws.avalanche, DynamicalAvalanche):
        return _dynamical_density(laws, amplitude, rate, dt)
    removal = 1 / laws.trapping_time
    if not isinstance(laws.avalanche, SimpleAvalanche):
        return _linear(rate, -rate / laws.density - removal, dt)
    impact = laws.simple_impact_rate(amplitude)
    if not laws.avalanche.saturates:
        return _linear(rate, impact - rate / laws.density - removal, dt)
    # With m = n / (1 - n/N0), dn/dt = (W + G n)(1 - n/N0) - n/tau becomes
    # dm/dt = W + (G + W/N0) m - (m/tau)(1 + m/N0): linear in m but for the last
    # factor, which is close to one while few units are ionised. It is iterated.
    density = np.zeros_like(rate)
    for _ in range(3):
        left = np.maximum(1 - density / laws.density, 0.5)
        m = _linear(rate, impact + rate / laws.density - removal / left, dt)
        density = m / (1 + m / laws.density)
    # The rows where that fails (~ means "not", so an overflow is caught too) are
    # stepped in time instead: slower, but good up to full ionisation.
    strong = ~(np.max(density, axis=-1) < 0.1 * laws.density)
    if np.any(strong):
        density[strong] = laws.density * _saturating_share(
            rate[strong] / laws.density, impact[strong], removal, dt
        )
    return density


def _saturating_share(
    rate: np.ndarray, impact: np.ndarray, removal: float, dt: float
) -> np.ndarray:
    """Step dx/dt = (w + G x)(1 - x) - x/tau by the exponential Rosenbrock rule."""
    share = np.zeros_like(rate)
    x = np.zeros(rate.shape[:-1])
    w = 0.5 * (rate[..., 1:] + rate[..., :-1])
    g = 0.5 * (impact[..., 1:] + impact[..., :-1])
    for i in range(rate.shape[-1] - 1):
        slope = (w[..., i] + g[..., i] * x) * (1 - x) - removal * x
        jacobian = g[..., i] * (1 - 2 * x) - w[..., i] - removal
        step = jacobian * dt
        small = np.abs(step) < 1e-8
        x = x + dt * slope * np.where(
            small, 1.0, np.expm1(step) / np.where(small, 1.0, step)
        )
        share[..., i + 1] = x
    return share


def _linear(source: np.ndarray, growth: np.ndarray, dt: float) -> np.ndarray:
    """Solve dn/dt = source + growth * n from zero with one integrating factor."""
    exponent = _cumulative(growth, dt)
    if np.max(np.abs(exponent), initial=0.0) < _LARGEST_EXPONENT:
        return np.exp(exponent) * _cumulative(source * np.exp(-exponent), dt)
    # The same sum step by step: a window of many trapping times overflows the closed
    # form, though the density itself is finite.
    factor = np.exp(np.diff(exponent, axis=-1))
    result = np.zeros_like(source)
    for i in range(source.shape[-1] - 1):
        result[..., i + 1] = (
            factor[..., i] * (result[..., i] + 0.5 * dt * source[..., i])
            + 0.5 * dt * source[..., i + 1]
        )
    return result


def _dynamical_density(
    laws: "SolidIonisation", amplitude: np.ndarray, rate: np.ndarray, dt: float
) -> np.ndarray:
    """Integrate density and kinetic energy density by Heun's method."""
    power = laws.heating_power(amplitude)
    critical = laws.critical_energy(amplitude)
    removal = 1 / laws.trapping_time

    def slopes(n: np.ndarray, u: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the time derivatives at sample i."""
        mean = u / np.maximum(n, 1.0)
        # Deziel's Eq. 10 takes the density of units still whole, optmat all of them.
        left = 1 - n / laws.density
        impacts = laws.dynamical_impact_rate(mean, amplitude[..., i]) * n * left
        production = rate[..., i] * left
        return (
            production + impacts - removal * n,
            power[..., i] * n - impacts * critical[..., i] - removal * u,
        )

    density = np.zeros_like(rate)
    n, u = np.zeros(rate.shape[:-1]), np.zeros(rate.shape[:-1])
    for i in range(rate.shape[-1] - 1):
        dn, du = slopes(n, u, i)
        n1, u1 = np.clip(n + dt * dn, 0, laws.density), np.maximum(u + dt * du, 0)
        dn1, du1 = slopes(n1, u1, i + 1)
        n = np.clip(n + 0.5 * dt * (dn + dn1), 0, laws.density)
        u = np.maximum(u + 0.5 * dt * (du + du1), 0)
        density[..., i + 1] = n
    return density


def solid_currents(
    laws: "SolidIonisation", field_t: np.ndarray, rate: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the density, the undamped Drude drive and the ionisation loss current.

    Parameters
    ----------
    laws : optmat.solid.ionisation.SolidIonisation
        The material's laws.
    field_t : numpy.ndarray
        Complex envelope in V/m, shape ``(..., n_pol, n_to)``.
    rate : numpy.ndarray
        Photoionisation rate, m^-3 s^-1, shape ``(..., n_to)``.
    dt : float
        Time spacing, s.

    Returns
    -------
    tuple of numpy.ndarray
        Density in m^-3; (e^2/m) n a in A m^-2 s^-1; and the current J with
        Re(a* J)/2 = gap * W, in A m^-2.
    """
    square = np.sum(np.abs(field_t) ** 2, axis=-2)
    density = carrier_density(laws, np.sqrt(square), rate, dt)
    drive = e**2 / laws.drude_mass * density[..., None, :] * field_t
    # Never negative: an avalanche told not to saturate can pass full ionisation.
    produced = rate * np.maximum(1 - density / laws.density, 0)
    per_square = np.divide(
        produced, square, out=np.zeros_like(square), where=square > 0
    )
    return density, drive, 2 * laws.gap * per_square[..., None, :] * field_t
