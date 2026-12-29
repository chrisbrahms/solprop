# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-pass cells: description and linear design (SEP 50 prototype, phases 1 and 3).

PROTOTYPE, written by Claude, 2026-12-29. Covered: two mirrors of one radius with their
own coatings, an ambient medium, plane-parallel plates crossed in reverse order on odd
passes, the linear eigenmode of the round trip with the plates in place (section 4.2)
and the isodiffracting launch matched to it. Not covered: the Kerr-corrected design
(sections 4.3 and 4.4), plates touching a mirror, beam quality above one.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    PlaneGeometry,
    SpectralTransfer,
    ThinLens,
)
from solprop.exceptions import SolpropError
from solprop.grid import RadialGrid, TimeGrid
from solprop.optics import TransferFunction
from solprop.spatial import SpatialMedium

__all__ = ["CellMirror", "MultipassCell", "Plate", "Segment"]


@dataclass(frozen=True, eq=False)
class CellMirror:
    """A spherical cell mirror: radius (m), coating per reflection, and screen budget."""

    radius: float
    coating: TransferFunction | None = None
    reflectance: float = 1.0
    model_error: float = 1e-3

    def elements(self) -> list[object]:
        """Return the unfolded reflection: a lens of focal length R/2, then the coating."""
        out: list[object] = [ThinLens(self.radius / 2, model_error=self.model_error)]
        if self.coating is not None:
            out.append(SpectralTransfer(self.coating))
        return out


@dataclass(frozen=True, eq=False)
class Plate:
    """A plane-parallel plate at normal incidence.

    `position` is the distance (m) of its first face from the first mirror.
    `face_transmission` is the power each face passes: the faces are matched (section
    5.1, ``interface="matched"``), so the normal-incidence Fresnel loss is not applied
    and the declared one is.
    """

    medium: SpatialMedium
    thickness: float
    position: float
    responses: Sequence[object] = ()
    face_transmission: float = 1.0


@dataclass(frozen=True, eq=False)
class Segment:
    """One stretch of a pass: the plate crossed, or None for the ambient medium."""

    length: float
    plate: Plate | None


@dataclass(frozen=True, eq=False)
class MultipassCell:
    """Two mirrors (equal radii) a `length` (m) apart, with plates in an ambient medium."""

    mirrors: tuple[CellMirror, CellMirror]
    length: float
    passes: int
    medium: SpatialMedium
    plates: tuple[Plate, ...] = ()

    def __post_init__(self) -> None:
        """Check the geometry."""
        radius = self.mirrors[0].radius
        if radius != self.mirrors[1].radius:
            raise SolpropError("a cell's mirrors must have one radius")
        if not 0 < self.length < 2 * radius:
            raise SolpropError("a stable cell needs 0 < length < 2 radius")
        if self.passes < 1:
            raise SolpropError("a cell needs at least one pass")
        edge = 0.0
        for plate in self.plates:
            if plate.position <= edge:
                raise SolpropError("plates must be in order, apart and off the mirrors")
            edge = plate.position + plate.thickness
        if edge >= self.length:
            raise SolpropError("plates must be in order, apart and off the mirrors")

    def segments(self, index: int) -> list[Segment]:
        """Return pass `index`'s stretches in the order crossed (section 4.1)."""
        out, z = [], 0.0
        for plate in self.plates:
            out += [Segment(plate.position - z, None), Segment(plate.thickness, plate)]
            z = plate.position + plate.thickness
        out.append(Segment(self.length - z, None))
        return out if index % 2 == 0 else out[::-1]

    def mirror_after(self, index: int) -> CellMirror:
        """Return the mirror that pass `index` ends on."""
        return self.mirrors[1 - index % 2]

    def eigenmode(self, wavelength: float) -> tuple[float, float]:
        """Return the linear mode just after the first mirror: (1/e^2 radius^2 / wavelength, 1/R).

        The fixed point of the round trip of two passes with reduced lengths d/n at
        `wavelength` (m). The radius squared scales with the wavelength (isodiffracting).
        """
        omega = np.array([2 * math.pi * C / wavelength])
        trip = np.eye(2)
        for index in (0, 1):
            for segment in self.segments(index):
                medium = self.medium if segment.plate is None else segment.plate.medium
                n = float(np.real(medium.index(omega))[0])
                trip = np.array([[1, segment.length / n], [0, 1]]) @ trip
            n = float(np.real(self.medium.index(omega))[0])
            trip = np.array([[1, 0], [-2 * n / self.mirrors[0].radius, 1]]) @ trip
        half = np.trace(trip) / 2
        if abs(half) >= 1 - 1e-9:
            raise SolpropError(
                f"the cell with its plates is unstable: half-trace {half}"
            )
        (a, b), (_, d) = trip
        return abs(b) / (math.pi * math.sqrt(1 - half**2)), (d - a) / (2 * b)

    def matched_plane(
        self,
        grid: TimeGrid,
        space: RadialGrid,
        spectrum: Callable[[np.ndarray], np.ndarray],
        energy: float,
        wavelength: float,
        scale: float = 1.0,
    ) -> FieldPlane:
        """Return the entrance plane of pass 0: the eigenmode carrying `spectrum`.

        `spectrum(omega)` is the amplitude (any scale, optics convention, time from the
        window centre) at absolute angular frequency; the plane is scaled to `energy` (J).
        `scale` multiplies the linear mode's radius: in a symmetric cell the stationary
        beam keeps the mirror's curvature whatever the Kerr lens, so its radius is the one
        free matching parameter.
        """
        size, curvature = self.eigenmode(wavelength)

        def _field(r: np.ndarray, omega: np.ndarray) -> np.ndarray:
            w2 = scale**2 * size * 2 * math.pi * C / omega
            phase = 0.5 * omega / C * curvature * r[:, None] ** 2
            return (
                spectrum(omega)
                / np.sqrt(w2)
                * np.exp(-(r[:, None] ** 2) / w2 + 1j * phase)
            )

        plane = FieldPlane.from_analytic(
            grid, PlaneGeometry(0.0), _field, space=space, medium=self.medium
        )
        # A launch is exactly zero outside the active band; the analytic tails are not.
        plane = replace(
            plane, samples=plane.samples * (grid.omega_window * grid.active_mask)
        )
        return replace(
            plane, samples=plane.samples * math.sqrt(energy / plane.energy())
        )
