# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compile a solid's ionisation for the envelope plasma's slot (PROTOTYPE for SEP 5).

Written by Claude. The compiled assembly carries the gas envelope plasma's fields, so
every free-space geometry assembles it unchanged, plus ``damping``: the factor
``i w / (nu + i w)`` that turns the collisionless Drude multiplier ``-1/w^2`` into
``1/(i w (nu + i w))`` in solprop's internal ``exp(+i w t)`` convention.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import e

from solprop._ownership import frozen_copy
from solprop.nonlinear.solid_plasma import SolidPlasmaResponse
from solprop.translate.chebyshev import PiecewiseChebyshev
from solprop.translate.envelope_plasma import EnvelopePlasmaAssembly
from solprop.translate.ionisation import RateTable, frozen_table

if TYPE_CHECKING:
    from optmat.solid.ionisation import SolidIonisation

__all__ = ["SolidPlasmaAssembly", "SolidPlasmaChannel", "solid_rate_table"]

_INTERVALS = 6000


def solid_rate_table(
    laws: "SolidIonisation", field_range: tuple[float, float] | None
) -> RateTable:
    """Tabulate a cycle-averaged volume rate, log-linear between dense knots.

    A solid's rate has a cusp at each channel closing, which a converged spline cannot
    follow; straight lines in log-log on a dense grid can. ``error`` is measured at the
    interval centres.
    """
    low, high = (1e8, 5e10) if field_range is None else field_range
    fields = np.geomspace(low, high, 2 * _INTERVALS + 1)
    rate = np.log(np.maximum(laws.photoionisation.rate(fields), 1e-300))
    knots = rate[::2].copy()
    middle = 0.5 * (knots[1:] + knots[:-1])
    step = np.log(high / low) / _INTERVALS
    zero = np.zeros(_INTERVALS)
    table = RateTable(
        log_rate=knots,
        coefficients=np.stack([zero, zero, np.diff(knots) / step, knots[:-1]]),
        log_field_min=float(np.log(low)),
        d_log_field=float(step),
        field_min=float(low),
        field_max=float(high),
        rate_max=float(np.exp(knots[-1])),
        error=float(np.max(np.abs(middle - rate[1::2]))),
        key=f"solid-prototype:{laws!r}:{low!r}:{high!r}",
        convention="cycle-averaged",
        species_identity=laws.material,
        ionisation_potential=laws.gap,
    )
    return frozen_table(table)


@dataclass(frozen=True, eq=False)
class SolidPlasmaChannel:
    """One solid's compiled carriers, with the attributes a gas channel has."""

    label: str
    laws: "SolidIonisation"
    rate: RateTable
    density: PiecewiseChebyshev
    preionisation: PiecewiseChebyshev

    @property
    def species_identity(self) -> str:  # numpydoc ignore=RT01
        """The material's name."""
        return self.laws.material

    @property
    def ionisation_potential(self) -> float:  # numpydoc ignore=RT01
        """The gap, J."""
        return self.laws.gap

    @property
    def charge_mass_ratio(self) -> float:  # numpydoc ignore=RT01
        """The Drude drive's e^2/m, C^2/kg."""
        return e**2 / self.laws.drude_mass

    def native_constants(self) -> tuple[float, ...] | None:
        """Return the native kernel's eight numbers, or None for an unsupported law.

        The impact rate is written ``c1 a^2 / (1 + c2 a^2)``: the heating power is
        proportional to a^2, and so is the quiver energy in the critical energy.
        """
        from optmat.solid.ionisation import (  # noqa: PLC0415 - optmat is lazy
            NoAvalanche,
            SimpleAvalanche,
        )

        laws, law = self.laws, self.laws.avalanche
        linear = quiver = 0.0
        if isinstance(law, SimpleAvalanche):
            heating = float(laws.heating_power(1.0))
            linear = heating / laws.gap
            if law.corrected:
                rest = float(laws.critical_energy(0.0))
                linear = np.log(2) * heating / rest
                quiver = e**2 / (4 * laws.reduced_mass * laws.omega**2) / laws.gap
        elif not isinstance(law, NoAvalanche):
            return None
        return (
            self.charge_mass_ratio,
            2 * laws.gap,
            float(linear),
            float(quiver),
            laws.density,
            1 / laws.trapping_time,
            float(isinstance(law, SimpleAvalanche) and law.saturates),
            float(isinstance(law, SimpleAvalanche)),
        )


@dataclass(frozen=True, eq=False)
class SolidPlasmaAssembly(EnvelopePlasmaAssembly):
    """The envelope plasma's assembly for one solid, with Drude damping."""

    channels: tuple[SolidPlasmaChannel, ...]  # type: ignore[assignment]
    damping: np.ndarray = field(kw_only=True)

    def __post_init__(self) -> None:
        """Own the damping factor, read-only as every array of a problem is."""
        super().__post_init__()
        object.__setattr__(self, "damping", frozen_copy(self.damping))

    @property
    def drude(self) -> np.ndarray:  # numpydoc ignore=RT01
        """The damped multiplier of the Drude drive, s^2."""
        return self.factors.drude * self.damping


def damping_factor(
    omega: np.ndarray, active: np.ndarray, collision_time: float
) -> np.ndarray:
    """Return ``i w / (1/tau + i w)`` on the active bins and zero elsewhere."""
    result = np.zeros(omega.shape, dtype=np.complex128)
    turn = 1j * omega[active] * collision_time
    result[active] = turn / (1 + turn)
    return result


def is_solid(response: object) -> bool:
    """Whether a declared response is the solid prototype's."""
    return isinstance(response, SolidPlasmaResponse)
