# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A linear plate as a ``transport`` element (SEP 62 section 4.7).

:class:`LinearPlate` applies the per-plane-wave Jones matrix of
:func:`solprop.crystal.plate.plate_transfer` to a Cartesian plane, column by column
and bin by bin, and on a radial plane the azimuthal approximation of SEP 62 section
4.7 for an untilted plate. A line plane (:class:`solprop.grid.LineGrid`, k_y = 0)
takes the Cartesian path with a tilt about y only. The physical ``kappa`` of a stored
column is ``-k^(s)``; ``J`` is applied to the internal spectrum as its elementwise
conjugate.

**The plate is a face-to-face element with no air in it.** The input plane is the
beam-frame plane through the point where the axis meets the entrance face; the
output plane is the beam-frame plane through the exit-face point ``d n_hat``, so it
lies ``d n_hat_z = d cos(alpha)`` downstream (reported as ``axial_advance``, which
:func:`solprop.coupling.transport` adds to the plane's ``z`` and origin). The exit
point sits ``d n_hat_perp`` off the input axis (reported as ``translation_x``/``_y``).
On both planes the field is the outside field extended by plane waves, exact for an
infinite slab between equal media. The field is held in the input's window
coordinates (transverse origin still on the input axis): with ``J`` of
:func:`~solprop.crystal.plate.plate_transfer` (output origin at the exit point), the
applied transfer is ``J exp(-i kappa . n_hat_perp d)``, which is the excess over air
``J exp(-i K_z^a d)`` followed by free space over ``d cos(alpha)``. Untilted, it is
``J`` itself: the full propagation through ``d``.

**The affine phase.** The phase ``phi_0 + omega tau_0`` of the declared reference
(the slow or fast branch at the central column, or a stated group delay) is removed
from the whole field and reported as ``phase_removed`` and ``delay_removed``, which
:func:`solprop.coupling.transport` adds to the plane's reference. The branch delays
are absolute: the full delay between the two planes, with no air subtracted.

**The displacement (Q3).** ``displacement="window"`` leaves the beam's whole lateral
shift in the field, the window still centred on the input axis. ``"origin"`` removes
the reference branch's shift at the carrier, ``Delta = -grad_kappa arg(J exp(-i
kappa . n_hat_perp d))`` at ``kappa = 0`` (relative to the input axis; for an
isotropic plate the classic ``d sin(alpha - beta) / cos(beta)``), as the linear
phase ``exp(+i kappa . Delta)``, and adds it to the state's held shift (reported as
``held_shift_x``/``_y``, m, the plane's own axes): the beam stays where it is, only
its storage changes, and the plane's path origin is the same in both modes.
``"recentre"`` removes the same shift and holds it nowhere: an ideal realignment
that puts the reference branch back on the input beam's axis (reported as
``recentred_x``/``_y``, the move being minus these). The other branch's walk-off
relative to the reference, and the lateral colour, stay in the field in every mode.
Under a stated group delay (``reference=<float>``), which names no branch, the slow
branch's shift is the one held or removed. The shift the plate leaves in the beam,
held or in the window (zero under ``"recentre"``), is reported as
``side_shift_x``/``_y``: a side effect known before the field is touched, which
:func:`solprop.coupling.transport` keeps in its ledger of displacements to name the
cause when a lens, aperture or mask centred on the path axis meets the beam off it
(:class:`~solprop.exceptions.OffAxisWarning`).

**A branch degeneracy.** At an optic axis the speed-ordered branches cross with a
kink, and neither has a unique delay or displacement at the central column; the
one-sided differences then disagree, and a branch-based reference or displacement is
refused (``_KINK``). A stated group delay with ``displacement="window"`` names no
branch and is admitted; the Jones transfer is exact either way.

**The window.** Like any propagation the plate moves content laterally in the
window. The prototype has no ray (Nyquist) test like
:class:`~solprop.coupling.FreeSpace`'s; it reports the output's share in the window's
outer band as ``edge_share`` and refuses a share above ``edge_tolerance``. The
periodic window wraps content moved by a whole period unseen by that share. The beam's
own displacement is therefore checked first, unwrapped, on the input
(``wrap_share_space``), and the plate warns of the energy that any plane wave's own
delay or displacement moves by over half a window (``late_share``, ``far_share``).
"""

import dataclasses
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop._process import parallel_rows
from solprop.constants import C
from solprop.coupling.elements import (
    ElementResult,
    SpatialState,
    _band,
    _edge_share,
    _Extras,
    _flux,
    _index,
    _inner_bounds,
    _measure,
    _node_content,
    _report,
    _same_medium,
    _sample_energy,
    _spatial_crossing,
    _to_field,
)
from solprop.crystal.face import FaceModel
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.crystal.plate import (
    PlateTransfer,
    eigen_axes,
    plate_transfer,
    tilt_rotation,
)
from solprop.exceptions import (
    CouplingError,
    SolpropWarning,
    WindowDelayWarning,
    WindowShiftWarning,
)
from solprop.grid import FreeGrid, LineGrid, RadialGrid
from solprop.spatial import SpatialMedium

__all__ = ["LinearPlate", "RadialPlateWarning"]

_STEP = 1e-5
"""Relative step of the central differences in frequency and in kappa / k."""
_SAMPLE_BYTES = 1024
"""The bytes counted per sample of the plate's solve (its 4x4 and 4x2 temporaries).

They set the size from which the solve takes the process's threads, 65536 samples.
"""
_BLOCK = 2**14
"""Samples per block of the plate's solve.

In smaller blocks the threads wait for one another between NumPy's short calls: at 4096
samples a uniaxial plate took 1.7 times as long on eight threads.
"""
_RANGE_FLOOR = 1e-12
"""The relative sample energy below which content out of the crystal's range drops.

The plate has no index there, and a broad grid's spectrum holds tiny nonzero content on
such bins; content above it is refused by the medium, by name.
"""
_MOVED_SHARE = 1e-6
"""The share of the energy moved by over half a window, time or space, that warns.

An energy and not a delay: in a spectrum's empty wings even a thin plate's delay exceeds
the window, and a numerical background of 1e-8 of the peak, over the whole band, puts a
few 1e-7 of the energy there.
"""
_BACK_SHARE = 1e-4
"""The largest share of the energy that may arrive at the plate's other face.

A steep wave can travel forwards along the beam and still away from a tilted entrance
face. It has no transfer here; below this share it is removed and reported.
"""
_KINK = 1e-3
"""The largest disagreement of a branch's one-sided slopes at the central column.

In frequency as a group-index mismatch (the delay mismatch over ``d / c``), in
``kappa`` as an angle (the displacement mismatch over ``d``). For a smooth branch the
one-sided differences differ by their truncation, the step times the curvature:
``h omega_0 GDD / (d / c)``, about 3e-7 for glass, and ``h / n`` paraxially, about
7e-6, so the threshold is a hundred times the larger. At a conical point of a
biaxial plate (an optic axis), ``K = K_0 + a q +- b |q|`` has one-sided slopes ``a
+- b`` at any step, a mismatch ``2b`` of the cone's angle (1e-1 for principal
indices 1.5, 1.6, 1.7); a cone narrow enough to pass leaves the branch displacement
ambiguous by under ``1e-3 d``, a micrometre per millimetre.
"""


class RadialPlateWarning(SolpropWarning):
    """A plate on a radial plane drops more than the stated field error."""


Tilt = tuple[Literal["x", "y"] | tuple[float, float], float]


def _axis(axis: Literal["x", "y"] | tuple[float, float]) -> tuple[float, float]:
    if axis == "x":
        return (1.0, 0.0)
    if axis == "y":
        return (0.0, 1.0)
    return (float(axis[0]), float(axis[1]))


def _mean_kappa(
    space: RadialGrid | FreeGrid, energy: Float[np.ndarray, "n_modes n_omega"]
) -> tuple[Float[np.ndarray, " n_omega"], Float[np.ndarray, " n_omega"]]:
    """Return the energy-weighted mean physical ``kappa`` per bin, rad/m.

    Zero on a radial grid and on an empty bin.
    """
    if isinstance(space, RadialGrid):
        return np.zeros(energy.shape[1]), np.zeros(energy.shape[1])
    total = np.sum(energy, axis=0)
    safe = np.where(total > 0.0, total, 1.0)
    return (
        (0.0 - np.tile(space.k_x, space.n_y)) @ energy / safe,
        (0.0 - np.repeat(space.k_y, space.n_x)) @ energy / safe,
    )


def _time_window(state: SpatialState) -> float:
    """Return the time window less its collar, s."""
    collar = state.grid.t_collar
    return float(collar.one_high - collar.one_low)


def _half_space(space: FreeGrid) -> tuple[float, float]:
    """Return half the spatial window less its edge band, m; a line's y is unbounded."""
    (x_low, x_high), (y_low, y_high) = _inner_bounds(space)
    half_y = math.inf if isinstance(space, LineGrid) else 0.5 * (y_high - y_low)
    return 0.5 * (x_high - x_low), half_y


@dataclass(frozen=True)
class _Moves:
    """The energy moved by over half a window, per branch (slow, fast) and bin.

    `late` and `far` are energies, J, in time and in space; `delay` and `shift` the
    same weighted by the signed delay, s, and the distance, m.
    """

    late: Float[np.ndarray, "2 n_band"]
    delay: Float[np.ndarray, "2 n_band"]
    far: Float[np.ndarray, "2 n_band"]
    shift: Float[np.ndarray, "2 n_band"]

    @classmethod
    def none(cls, n_band: int) -> "_Moves":
        """Return no energy moved."""
        return cls(*(np.zeros((2, n_band)) for _ in range(4)))

    def __add__(self, other: "_Moves") -> "_Moves":
        """Return the two sets of samples together."""
        return _Moves(
            self.late + other.late,
            self.delay + other.delay,
            self.far + other.far,
            self.shift + other.shift,
        )


@dataclass(frozen=True)
class _Limits:
    """What a pulse at the window's centre can move and stay inside.

    `delay` is the delay removed from the field, s, `removed` the shift, m;
    `half_time` and `half_space` are half the windows less their edge bands.
    """

    delay: float
    half_time: float
    removed: tuple[float, float]
    half_space: tuple[float, float] = (math.inf, math.inf)

    def moved(
        self,
        transfer: PlateTransfer,
        optics: Complex[np.ndarray, "... 2"],
        energy: Float[np.ndarray, "..."],
        bins: np.ndarray,
        n_band: int,
    ) -> _Moves:
        """Return the energy of some samples that their own delay or shift takes far.

        Each sample is a plane wave at one frequency, and its branch moves at its own
        group velocity: no mean over beams or colours is taken.

        - ``optics``: the input field; ``energy``: each sample's, J.
        - ``bins``: each sample's frequency index, broadcast against `energy`.
        """
        assert transfer.delay is not None
        assert transfer.shift is not None
        inside = np.einsum("...ij,...j->...i", transfer.forward, optics)
        branches = np.abs(np.einsum("...ij,...j->...i", transfer.entrance, inside)) ** 2
        norm = np.sum(np.abs(inside) ** 2, axis=-1)
        share = branches / np.where(norm > 0.0, norm, 1.0)[..., None]
        carried = share * energy[..., None]
        delay = transfer.delay - self.delay
        x = np.abs(transfer.shift[..., 0] - self.removed[0])
        y = np.abs(transfer.shift[..., 1] - self.removed[1])
        late = np.where(np.abs(delay) > self.half_time, carried, 0.0)
        far = np.where(
            (x > self.half_space[0]) | (y > self.half_space[1]), carried, 0.0
        )
        where = np.broadcast_to(bins, carried.shape[:-1]).ravel()

        def per_bin(values: np.ndarray) -> np.ndarray:
            return np.stack(
                [
                    np.bincount(where, values[..., j].ravel(), minlength=n_band)
                    for j in (0, 1)
                ]
            )

        return _Moves(
            per_bin(late),
            per_bin(late * delay),
            per_bin(far),
            per_bin(far * np.hypot(x, y)),
        )


def _sample_weights(state: SpatialState) -> Float[np.ndarray, "n_modes n_omega"]:
    """Return each sample's flux per unit ``sum_p |X|^2``, J, without its ``E_z``."""
    flux = _flux(state)
    grid = state.grid
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    out = np.empty((state.space.n_columns, grid.n_omega))
    for columns in flux.chunks():
        out[columns] = weights * np.real(flux.admittance(columns))
    return flux.energy_scale * state.space.spectral_weights[:, None] * out


def _solve_blocks[T](
    n_rows: int, row_samples: int, solve: Callable[[slice], T]
) -> list[T]:
    """Call `solve` on blocks of rows, in threads for a large plane; results in order.

    The blocks hold about :data:`_BLOCK` samples whatever the thread count, so that
    the result does not depend on it.

    - ``n_rows``, ``row_samples``: the rows, and the samples each holds.
    - ``solve``: called with each block's rows; it writes only to those.
    """
    step = max(1, _BLOCK // max(row_samples, 1))
    blocks = [slice(i, min(i + step, n_rows)) for i in range(0, n_rows, step)]
    parts = parallel_rows(
        len(blocks),
        n_rows * row_samples * _SAMPLE_BYTES,
        lambda some: [solve(block) for block in blocks[some]],
    )
    return [result for part in parts for result in part]


def _undefine_branches(diagnostics: dict[str, float]) -> None:
    """Set the branch derivatives to NaN where the carrier's branches have none.

    A branch degeneracy (:data:`_KINK`) admitted under a stated delay: the centred
    differences there are the mean of two one-sided slopes, no branch's own.
    """
    if max(diagnostics["branch_kink_delay"], diagnostics["branch_kink_shift"]) <= _KINK:
        return
    for key in diagnostics:
        if key.startswith(("group_delay_", "round_trip_", "displacement_")):
            diagnostics[key] = math.nan


def _refuse_astray(astray: float, energy: float) -> float:
    """Refuse energy that meets the plate's other face; return its share.

    - ``astray``, ``energy``: that energy and the whole input's, J.
    """
    share = astray / energy if energy > 0.0 else 0.0
    if share > _BACK_SHARE:
        msg = (
            f"{share:.3e} of the energy travels away from the plate's entrance face "
            f"and would meet its other face, above {_BACK_SHARE:g}: a wave's angle to "
            "the beam and the plate's tilt exceed 90 degrees together. Reduce the "
            "tilt, or the angles in the beam"
        )
        raise CouplingError(msg)
    return share


def _ring_jones(
    transfer: PlateTransfer,
) -> Complex[np.ndarray, "n_r n_band 2 2"]:
    r"""Return the one matrix per ring and bin that stands for a ring of azimuths.

    ``J_rad = U H`` (SEP 62 section 4.7). ``U`` is the unitary polar factor of the
    azimuthal mean of ``J``: the unitary matrix nearest the ring's own, and each
    eigenpolarisation's mean phase where the phases vary little. ``H`` is the root of
    the mean transmittance matrix in the vector flux, so that the ring's transmitted
    energy is the azimuthal mean for every input; it is 1 for reflectionless faces.
    Exact at ``kappa = 0``.

    - ``transfer``: solved at equally spaced azimuths, axes (ring, azimuth, bin).
    """
    left, _, right = np.linalg.svd(np.mean(transfer.jones, axis=1))
    inside = transfer.middle @ transfer.forward

    def mean_square(m: np.ndarray) -> np.ndarray:
        return np.mean(np.conj(np.swapaxes(m, -1, -2)) @ m, axis=1)

    # A ring's mean input flux per unit |E_perp|^2 is 1 + q^2 / (2 k_z^2), a scalar.
    scale = 0.5 * np.trace(mean_square(transfer.forward), axis1=-2, axis2=-1)
    values, vectors = np.linalg.eigh(mean_square(inside))
    values = np.maximum(values, 0.0) / np.where(scale > 0.0, scale, 1.0)[..., None]
    root = (vectors * np.sqrt(values)[..., None, :]) @ np.conj(
        np.swapaxes(vectors, -1, -2)
    )
    return left @ right @ root


@dataclass(frozen=True, eq=False)
class LinearPlate:
    """A plate of a crystal or an isotropic medium between two equal media.

    Face to face, with no air in it: the output plane lies ``d cos(alpha)``
    downstream of the input, through the exit-face point (module docstring).

    Attributes
    ----------
    medium : CrystalMedium or SpatialMedium
        The plate's material: a crystal (its χ⁽²⁾ is ignored) or a homogeneous
        lossless isotropic medium.
    thickness : float
        ``d`` in m, along the plate's normal; positive.
    outside : SpatialMedium
        The medium on both sides; must be the plane's.
    face : {"reflectionless", "fresnel"}
        The faces' model.
    orientation : CrystalOrientation or None
        A crystal's orientation in the plate frame (whose z is the normal); required
        for a crystal, refused for an isotropic plate.
    tilt : tuple or None
        ``(axis, angle)``: the axis ``"x"``, ``"y"`` or a transverse ``(x, y)``
        direction of the beam frame, and the angle in rad. None is untilted.
    reference : {"slow", "fast"} or float
        Whose affine phase moves into the plane's reference: a branch at the
        central column, or a stated group delay in s (no phase).
    displacement : {"window", "origin", "recentre"}
        Where the reference branch's lateral displacement at the carrier is held
        (Q3): in the field, in the plane's held shift, or nowhere (an ideal
        realignment onto the input beam's axis). Under a stated group delay the
        slow branch's displacement is the one held or removed. Default
        ``"origin"``, which keeps the beam centred in its window.
    warning_level : float
        The estimated rms relative field error above which a radial plane warns.
    azimuths : int
        Azimuths per ring of the radial approximation.
    separation_margin, cutoff_fraction : float
        SEP 8's mask thresholds for the plate's branch solve.
    content_floor : float
        On a Cartesian plane, the relative sample energy below which a sample is
        not solved but removed and reported (section 6.8). The default 0 solves
        every sample that holds any field; a positive floor is faster and loses
        weak content (a weak seed or noise beside a strong pump), and its sharp
        cut spills into the time window's edges at the floor's level. Content
        outside a crystal's index-model range is dropped and reported below 1e-12
        whatever the floor, and refused above it.
    edge_tolerance : float
        The largest share of the output field in the window's outer band
        (:class:`~solprop.coupling.FreeSpace`'s measure); above it the plate is
        refused: the window is too small for the beam's lateral motion.
    """

    medium: CrystalMedium | SpatialMedium
    thickness: float
    outside: SpatialMedium
    face: FaceModel
    orientation: CrystalOrientation | None = None
    tilt: Tilt | None = None
    reference: Literal["slow", "fast"] | float = "slow"
    displacement: Literal["window", "origin", "recentre"] = "origin"
    warning_level: float = 1e-3
    azimuths: int = 16
    separation_margin: float = 1e-3
    cutoff_fraction: float = 0.05
    content_floor: float = 0.0
    edge_tolerance: float = 1e-4

    # ----------------------------------------------------------------- set-up

    def _rotation(self) -> Float[np.ndarray, "3 3"]:
        if self.tilt is None or self.tilt[1] == 0.0:
            return np.eye(3)
        return tilt_rotation(_axis(self.tilt[0]), float(self.tilt[1]))

    def _validate(self, state: SpatialState) -> None:
        if not (math.isfinite(self.thickness) and self.thickness > 0.0):
            msg = f"a plate's thickness is positive, got {self.thickness!r}"
            raise CouplingError(msg)
        if self.face not in ("reflectionless", "fresnel"):
            msg = f"face is 'reflectionless' or 'fresnel', got {self.face!r}"
            raise CouplingError(msg)
        if not _same_medium(state.medium, self.outside, state.grid):
            msg = "the plate's outside medium is not the plane's"
            raise CouplingError(msg)
        if isinstance(self.medium, CrystalMedium) != (self.orientation is not None):
            msg = "a crystal plate needs its orientation; an isotropic plate takes none"
            raise CouplingError(msg)
        tilted = self.tilt is not None and self.tilt[1] != 0.0
        if isinstance(state.space, RadialGrid) and tilted:
            msg = (
                "a tilted plate on a radial plane is refused: its common lateral "
                "displacement alone moves the beam off the axis"
            )
            raise CouplingError(msg)
        if (
            isinstance(state.space, LineGrid)
            and self.tilt is not None
            and self.tilt[1] != 0.0
            and _axis(self.tilt[0])[0] != 0.0
        ):
            msg = (
                "a line plane (LineGrid) takes a plate tilted about y only (its normal "
                "in the x-z plane): a tilt about any other axis displaces the beam in "
                "y, which a line uniform in y cannot hold; use a Cartesian FreeGrid"
            )
            raise CouplingError(msg)

    def _transfer(  # noqa: PLR0917 - the solve's full statement
        self,
        omega: np.ndarray,
        kappa_x: np.ndarray,
        kappa_y: np.ndarray,
        n_a: np.ndarray,
        inside: np.ndarray,
        rotation: np.ndarray,
        group: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> PlateTransfer:
        """Solve the plate on samples; `inside` is a permittivity or an index."""
        common = {
            "group": group,
            "outside_index": n_a,
            "thickness": self.thickness,
            "rotation": rotation,
            "model": self.face,
            "separation_margin": self.separation_margin,
            "cutoff_fraction": self.cutoff_fraction,
        }
        if isinstance(self.medium, CrystalMedium):
            assert self.orientation is not None
            if self.medium.optic_class == "uniaxial":
                axis = self.orientation.rotation[:, 2]
                return plate_transfer(
                    omega, kappa_x, kappa_y, uniaxial=inside, optic_axis=axis, **common
                )
            return plate_transfer(
                omega, kappa_x, kappa_y, permittivity=inside, **common
            )
        return plate_transfer(omega, kappa_x, kappa_y, inside_index=inside, **common)

    def _inside(self, omega: np.ndarray) -> np.ndarray:
        """Return what :meth:`_transfer` takes for `inside`, per frequency.

        A uniaxial crystal's ordinary and extraordinary permittivities, shape
        (..., 2); another crystal's tensor in the plate frame, shape (..., 3, 3); an
        isotropic medium's index, shape (...).
        """
        if isinstance(self.medium, CrystalMedium):
            assert self.orientation is not None
            if self.medium.optic_class == "uniaxial":
                return self.medium.principal_permittivity(omega)[..., 1:]
            return self.medium.permittivity_lab(omega, self.orientation)
        index = self.medium.index(omega)
        if np.any(np.abs(np.imag(index)) > 1e-12 * np.abs(np.real(index))):
            msg = "the prototype plate takes a lossless isotropic medium"
            raise CouplingError(msg)
        return np.real(index)

    def _solvable_band(
        self, spectrum: np.ndarray, weights: np.ndarray, state: SpatialState
    ) -> tuple[np.ndarray, float]:
        """Return the bins the plate has an index for, and the energy dropped off them.

        A bin outside a crystal's index-model range is left out when no sample on it
        holds more than :data:`_RANGE_FLOOR` (or a larger `content_floor`) of the
        largest sample's energy; otherwise the medium refuses it by name.
        """
        band = _band(state.grid)
        if not isinstance(self.medium, CrystalMedium):
            return band, 0.0
        omega = np.asarray(state.grid.omega)
        wavelength = 2.0 * math.pi * C / np.where(band, omega, 1.0)
        beyond = np.zeros_like(band)
        for model in self.medium.permittivity:
            shortest, longest = model.wavelength_range
            beyond |= band & ((wavelength < shortest) | (wavelength > longest))
        if not np.any(beyond):
            return band, 0.0
        energy = weights * np.sum(np.abs(spectrum) ** 2, axis=1)
        peak = float(np.max(energy[:, band], initial=0.0))
        floor = max(_RANGE_FLOOR, self.content_floor) * peak
        occupied = beyond & (np.max(energy, axis=0) > floor)
        if np.any(occupied):
            self._inside(omega[occupied])  # refuses, naming the range
        left = _sample_energy(state, _flux(state))[:, beyond]
        return band & ~beyond, float(np.sum(left))

    def _central(
        self,
        omega0: float,
        rotation: np.ndarray,
        kappa: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, float | np.ndarray]:
        """Return the central column's phases, delays and displacements at the carrier.

        Or those of the column at `kappa`, rad/m.

        Central differences of the applied phase ``K_zj d - kappa . n_hat_perp d`` (the
        window-coordinate transfer) in frequency and in ``kappa``. At ``kappa = 0`` the
        lateral term vanishes for every frequency, so the delays are ``d/domega
        (K_zj d)``: absolute, the full delay between the two planes.
        """
        h = _STEP
        n_a = float(np.real(self.outside.index(np.array([omega0])))[0])
        k = n_a * omega0 / C
        omegas = omega0 * np.array([1.0 - h, 1.0, 1.0 + h, 1.0, 1.0, 1.0, 1.0])
        kx = kappa[0] + k * np.array([0.0, 0.0, 0.0, -h, h, 0.0, 0.0])
        ky = kappa[1] + k * np.array([0.0, 0.0, 0.0, 0.0, 0.0, -h, h])
        n_out = np.real(self.outside.index(omegas))
        transfer = self._transfer(omegas, kx, ky, n_out, self._inside(omegas), rotation)
        if not np.all(transfer.live):
            msg = "the plate does not propagate its central column at the carrier"
            raise CouplingError(msg)
        normal = rotation[:, 2]
        lateral = (kx * normal[0] + ky * normal[1]) * self.thickness
        phase = transfer.phase - lateral[:, None]  # (7, 2), window coordinates
        delays = (phase[2] - phase[0]) / (2 * h * omega0)
        shift_x = -(phase[4] - phase[3]) / (2 * h * k)
        shift_y = -(phase[6] - phase[5]) / (2 * h * k)
        # The centred differences cannot see a kink (a conical point gives the mean
        # of the two one-sided slopes at every step): compare the one-sided ones.
        # There and back on one branch. The backward root at Q is minus the forward one
        # at -Q (the permittivity is even in K), so the phase is [K(Q) + K(-Q)] d; the
        # frame turned by pi about the normal gives -Q.
        turned = rotation @ np.diag([-1.0, -1.0, 1.0])
        back = self._transfer(omegas, kx, ky, n_out, self._inside(omegas), turned)
        there = transfer.phase + back.phase
        round_trip = (there[2] - there[0]) / (2 * h * omega0)
        if not np.all(back.live[:3]):
            round_trip = np.full(2, math.nan)
        kink_delay = np.abs(phase[2] - 2 * phase[1] + phase[0]) / (h * omega0)
        kink_x = np.abs(phase[4] - 2 * phase[1] + phase[3]) / (h * k)
        kink_y = np.abs(phase[6] - 2 * phase[1] + phase[5]) / (h * k)
        return {
            "phase": phase[1],
            "delays": delays,
            "shift_x": shift_x,
            "shift_y": shift_y,
            "round_trip": round_trip,
            "axes": transfer.axes[1],
            "translation": self.thickness * normal,
            "kink_delay": float(np.max(kink_delay)) * C / self.thickness,
            "kink_shift": float(np.max(np.maximum(kink_x, kink_y))) / self.thickness,
        }

    def _refuse_degeneracy(self, central: dict[str, float | np.ndarray]) -> None:
        """Refuse a branch-based reference or shift at a branch degeneracy.

        Where the central column lies on an optic axis, the speed-ordered branches
        cross with a kink and neither has a unique delay or displacement there
        (:data:`_KINK`); the Jones transfer stays exact (SEP 62 section 4.7), so a
        stated reference delay with the displacement left in the field is admitted.
        """
        stated = isinstance(self.reference, float | int) and not isinstance(
            self.reference, bool
        )
        if stated and self.displacement == "window":
            return
        delay, shift = float(central["kink_delay"]), float(central["kink_shift"])
        if max(delay, shift) <= _KINK:
            return
        msg = (
            "the plate's central column lies at a branch degeneracy (an optic axis): "
            "the one-sided slopes of a branch's phase disagree by "
            f"{shift:.3e} rad in its displacement and {delay:.3e} in its group "
            f"index, above {_KINK:g}, so no branch has a unique displacement or "
            "delay there. State the reference group delay (reference=<seconds>) "
            "and keep the displacement in the field (displacement='window'); the "
            "plate's Jones transfer itself is exact"
        )
        raise CouplingError(msg)

    def _affine(
        self, central: dict[str, float | np.ndarray], omega0: float
    ) -> tuple[float, float, float, float]:
        """Return ``phi_0``, ``tau_0`` and the reference branch's carrier shift."""
        branch = 1 if self.reference == "fast" else 0
        if isinstance(self.reference, float | int) and not isinstance(
            self.reference, bool
        ):
            tau, phi = float(self.reference), 0.0
            # A stated group delay names no branch for the displacement: the slow
            # branch's shift is the one held or removed (the only branch of an
            # isotropic plate, where both coincide).
            branch = 0
        else:
            tau = float(np.asarray(central["delays"])[branch])
            phi = float(np.asarray(central["phase"])[branch]) - omega0 * tau
        return (
            phi,
            tau,
            float(np.asarray(central["shift_x"])[branch]),
            float(np.asarray(central["shift_y"])[branch]),
        )

    def _branch_parts(
        self, state: SpatialState, central: dict[str, float | np.ndarray]
    ) -> Complex[np.ndarray, "2 n_modes n_omega"]:
        """Return the input's slow and fast parts, on the carrier's eigen-axes."""
        axes = eigen_axes(np.asarray(central["axes"]))
        spectrum = state.spectrum
        if state.n_pol == 1:
            spectrum = np.concatenate([spectrum, np.zeros_like(spectrum)], axis=1)
        # The axes are real, so the projection holds in either temporal convention.
        return np.einsum("cpw,pj->jcw", spectrum, axes)

    def _group(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the plate's ``d(omega eps)/d(omega)`` and the outside group index.

        Central differences of the index models, inside the range of `omega`.
        """
        low, high = omega * (1 - _STEP), omega * (1 + _STEP)
        if omega.size > 1:
            low = np.maximum(low, np.min(omega))
            high = np.minimum(high, np.max(omega))
        ends = [self._inside(low), self._inside(high)]
        if not isinstance(self.medium, CrystalMedium):
            ends = [end**2 for end in ends]
        shape = (-1,) + (1,) * (ends[0].ndim - 1)
        span = high - low
        slope = (ends[1] * high.reshape(shape) - ends[0] * low.reshape(shape)) / (
            span.reshape(shape)
        )
        n_low, n_high = (np.real(self.outside.index(edge)) for edge in (low, high))
        return slope, (n_high * high - n_low * low) / span

    def _warn_moves(
        self, state: SpatialState, moves: _Moves, energy: float, omega: np.ndarray
    ) -> dict[str, float]:
        """Warn of energy moved by over half a window; return the two shares."""
        if energy <= 0.0:
            return {"late_share": 0.0, "far_share": 0.0}
        late = float(np.sum(moves.late)) / energy
        far = float(np.sum(moves.far)) / energy
        if late > _MOVED_SHARE:
            branch, at = np.unravel_index(int(np.argmax(moves.late)), moves.late.shape)
            window = _time_window(state)
            msg = (
                f"the plate delays {late:.3e} of the energy by more than half the "
                f"time window of {window:.3e} s; most strongly the "
                f"{('slow', 'fast')[int(branch)]} branch at "
                f"{2 * math.pi * C / float(omega[at]) * 1e9:.4g} nm, by "
                f"{moves.delay[branch, at] / moves.late[branch, at]:.3e} s from the "
                "removed delay. Light delayed past the window's end comes back in at "
                "its start: enlarge the time window, or state the reference delay "
                "nearer the middle of the occupied delays"
            )
            warnings.warn(msg, WindowDelayWarning, stacklevel=5)
        if far > _MOVED_SHARE:
            branch, at = np.unravel_index(int(np.argmax(moves.far)), moves.far.shape)
            msg = (
                f"the plate moves {far:.3e} of the energy sideways by more than half "
                "the spatial window; most strongly the "
                f"{('slow', 'fast')[int(branch)]} branch at "
                f"{2 * math.pi * C / float(omega[at]) * 1e9:.4g} nm, by "
                f"{moves.shift[branch, at] / moves.far[branch, at]:.3e} m on average. "
                "Light moved past the window's edge comes back in at the other side: "
                "enlarge the spatial window"
            )
            warnings.warn(msg, WindowShiftWarning, stacklevel=5)
        return {"late_share": late, "far_share": far}

    def _refuse_wrap(
        self,
        state: SpatialState,
        parts: Complex[np.ndarray, "2 n_modes n_omega"],
        removed: tuple[float, float],
    ) -> float:
        """Refuse a plate that would wrap a branch round the space window.

        The window is periodic, and the edge share of the output cannot see content
        moved by a whole period. Each branch's node content is therefore moved
        unwrapped, on the input, by its displacement at the carrier and the input's mean
        ``kappa``, less the `removed` shift (the one held or recentred); the share so
        carried beyond the window less its edge band is refused above
        ``max(edge_tolerance, its share there before)``, and the share carried past the
        window's edge above `edge_tolerance`, as
        a hand-over's translation is
        (:func:`~solprop.coupling.elements._spatial_crossing`). A radial plane holds no
        displacement (the walk-off is averaged over the azimuth).

        - Returns: the share.
        """
        space = state.space
        if not isinstance(space, FreeGrid):
            return 0.0
        grid = state.grid
        index = np.real(_index(state.medium, grid))
        contents = np.stack(
            [
                _node_content(space, grid, index, _to_field(space, part[:, None, :]))
                for part in parts
            ]
        )
        total = np.sum(_sample_weights(state) * np.sum(np.abs(parts) ** 2, 0), 1)
        k_x, k_y = _mean_kappa(space, total[:, None])
        at_beam = self._central(
            float(grid.omega0), self._rotation(), (float(k_x[0]), float(k_y[0]))
        )
        shift_x = np.asarray(at_beam["shift_x"]) - removed[0]
        shift_y = np.asarray(at_beam["shift_y"]) - removed[1]
        moves = [(float(shift_x[j]), float(shift_y[j])) for j in (0, 1)]
        share, before, wrapped = _spatial_crossing(contents, space, moves)
        budget = max(self.edge_tolerance, before)
        if wrapped > self.edge_tolerance or share > budget:
            msg = (
                f"the plate moves {share:.3e} of the input beyond the window "
                f"less its outer band, against {budget:.3e}, and {wrapped:.3e} past "
                f"its edge, against {self.edge_tolerance:g}: the slow and fast "
                f"branches are left displaced by ({moves[0][0]:.3e}, "
                f"{moves[0][1]:.3e}) m and ({moves[1][0]:.3e}, {moves[1][1]:.3e}) "
                "m in the field, and the periodic window would wrap them back in; "
                "enlarge the window or hold the shift (displacement='origin')"
            )
            raise CouplingError(msg)
        return share

    # ----------------------------------------------------------------- apply

    def apply(  # noqa: PLR0915 - the plate's whole account
        self, state: SpatialState
    ) -> ElementResult:
        """Apply the plate to a plane.

        Parameters
        ----------
        state : SpatialState
            The input plane, in `outside`.

        Returns
        -------
        ElementResult
            The output plane, ``d cos(alpha)`` downstream in the input's window
            coordinates, and the report.

        Raises
        ------
        CouplingError
            If the plate is invalid, not in the plane's medium, tilted on a
            radial plane or about any axis but y on a line plane, its central
            column does not propagate or lies at a branch degeneracy while the
            reference or the displacement is a branch's, a branch would wrap round
            the space window, or the output fills the window's outer band
            beyond `edge_tolerance`.
        """
        self._validate(state)
        grid = state.grid
        rotation = self._rotation()
        central = self._central(float(grid.omega0), rotation)
        self._refuse_degeneracy(central)
        phi, tau, side_x, side_y = self._affine(central, float(grid.omega0))
        if isinstance(state.space, LineGrid):
            side_y = 0.0  # a line has no y origin: a crystal's y walk-off is moot
        if isinstance(state.space, RadialGrid):
            # The radial approximation averages the walk-off over the azimuth and
            # removes no linear phase: nothing is taken out of the field to hold.
            side_x = side_y = 0.0
        shift_x, shift_y = 0.0, 0.0
        if self.displacement in ("origin", "recentre"):
            shift_x, shift_y = side_x, side_y
        if self.displacement == "recentre":
            side_x = side_y = 0.0
        weights = _sample_weights(state)
        energies = _sample_energy(state, _flux(state))
        spectrum = state.spectrum
        if state.n_pol == 1:
            spectrum = np.concatenate([spectrum, np.zeros_like(spectrum)], axis=1)
        band, unranged = self._solvable_band(spectrum, weights, state)
        parts = self._branch_parts(state, central)
        wrap = {"wrap_share_space": self._refuse_wrap(state, parts, (shift_x, shift_y))}
        omega = np.asarray(grid.omega)[band]
        n_a = np.real(self.outside.index(omega))
        affine = np.exp(-1j * (phi + omega * tau))
        limits = _Limits(tau, 0.5 * _time_window(state), (shift_x, shift_y))
        diagnostics: dict[str, float] = {}
        if isinstance(state.space, FreeGrid):
            limits = dataclasses.replace(limits, half_space=_half_space(state.space))
            out, lost, dead, moves, diagnostics = self._cartesian(
                state.space,
                spectrum,
                energies,
                band,
                omega,
                n_a,
                rotation,
                affine,
                limits,
                np.asarray(central["translation"]),
            )
        else:
            out, lost, dead, moves, diagnostics = self._radial(
                state.space,
                spectrum,
                energies,
                band,
                omega,
                n_a,
                self._inside(omega),
                central,
                affine,
                limits,
            )
        energy = float(np.sum(energies))
        wrap |= self._warn_moves(state, moves, energy, omega)
        held = state.held
        if self.displacement == "origin":
            held = (held[0] + shift_x, held[1] + shift_y)
        after = state.with_spectrum(out, held=held)
        edge = _edge_share(after)
        if edge > self.edge_tolerance:
            msg = (
                f"the plate's output puts {edge:.3e} of itself in the window's outer "
                f"band, above {self.edge_tolerance:g}: the beam's lateral motion "
                "through the plate meets the window's edge; enlarge the window"
            )
            raise CouplingError(msg)
        delays = np.asarray(central["delays"])
        translation = np.asarray(central["translation"])
        diagnostics |= {
            "delay_removed": tau,
            "phase_removed": phi,
            "group_delay_slow": float(delays[0]),
            "group_delay_fast": float(delays[1]),
            "displacement_slow_x": float(np.asarray(central["shift_x"])[0]),
            "displacement_slow_y": float(np.asarray(central["shift_y"])[0]),
            "displacement_fast_x": float(np.asarray(central["shift_x"])[1]),
            "displacement_fast_y": float(np.asarray(central["shift_y"])[1]),
            "round_trip_delay_slow": float(np.asarray(central["round_trip"])[0]),
            "round_trip_delay_fast": float(np.asarray(central["round_trip"])[1]),
            "held_shift_x": shift_x if self.displacement == "origin" else 0.0,
            "held_shift_y": shift_y if self.displacement == "origin" else 0.0,
            "recentred_x": shift_x if self.displacement == "recentre" else 0.0,
            "recentred_y": shift_y if self.displacement == "recentre" else 0.0,
            "side_shift_x": side_x,
            "side_shift_y": side_y,
            "axial_advance": float(translation[2]),
            "translation_x": float(translation[0]),
            "translation_y": float(translation[1]),
            "edge_share": edge,
            "out_of_range_energy": unranged,
            "branch_kink_delay": float(central["kink_delay"]),
            "branch_kink_shift": float(central["kink_shift"]),
        } | wrap
        _undefine_branches(diagnostics)
        name = "isotropic" if isinstance(self.medium, SpatialMedium) else "crystal"
        tilt = 0.0 if self.tilt is None else float(self.tilt[1])
        report = _report(
            f"LinearPlate({name}, d={self.thickness:g} m, tilt={tilt:g} rad, "
            f"{self.face})",
            _measure(state, _flux(state)),
            _measure(after, _flux(after)),
            specified_loss=lost,
            removed=dead + unranged,
            extras=_Extras(diagnostics=diagnostics),
        )
        return ElementResult(after, report)

    def _cartesian(  # noqa: PLR0917 - one pass over the samples
        self,
        space: FreeGrid,
        spectrum: np.ndarray,
        energies: np.ndarray,
        band: np.ndarray,
        omega: np.ndarray,
        n_a: np.ndarray,
        rotation: np.ndarray,
        affine: np.ndarray,
        limits: _Limits,
        translation: np.ndarray,
    ) -> tuple[np.ndarray, float, float, _Moves, dict[str, float]]:
        """Apply the exact per-sample transfer on the occupied samples.

        ``J exp(-i kappa . n_hat_perp d)``: `translation` is ``d n_hat`` in the beam
        frame; its transverse part moves the output's origin from the exit point
        back onto the input axis (module docstring).

        A sample is solved when its energy exceeds `content_floor` times the
        largest sample's (exactly zero samples are never solved); the others are
        set to zero and their energy reported as removed.

        - Returns: the spectrum, the Fresnel loss, the removed energy, the energy moved
          far, diagnostics.
        """
        kappa_x = 0.0 - np.tile(space.k_x, space.n_y)
        kappa_y = 0.0 - np.repeat(space.k_y, space.n_x)
        optics_all = np.conj(spectrum[:, :, band])  # (n_c, 2, n_band)
        energy = energies[:, band]
        keep = energy > self.content_floor * float(np.max(energy, initial=0.0))
        dead = float(np.sum(energy[~keep]))
        columns, bins = np.nonzero(keep)
        used_bins = np.unique(bins)
        inside_used = self._inside(omega[used_bins])
        group_used, outer_used = (
            self._group(omega[used_bins]) if used_bins.size else (inside_used, n_a[:0])
        )
        shift = limits.removed
        position = np.full(omega.size, -1)
        position[used_bins] = np.arange(used_bins.size)
        result = np.zeros_like(optics_all)
        lost = 0.0

        def solve(rows: slice) -> tuple[float, float, float, _Moves]:
            """Solve some samples; return their loss, removed, astray and moved energy.

            Astray is the part of the removed that meets the plate's other face.
            """
            c, w = columns[rows], bins[rows]
            kx, ky = kappa_x[c], kappa_y[c]
            transfer = self._transfer(
                omega[w],
                kx,
                ky,
                n_a[w],
                inside_used[position[w]],
                rotation,
                (group_used[position[w]], outer_used[position[w]]),
            )
            linear = np.exp(
                1j
                * (kx * (shift[0] - translation[0]) + ky * (shift[1] - translation[1]))
            )
            jones = transfer.jones * (affine[w] * linear)[:, None, None]
            optics = optics_all[c, :, w]  # (n_s, 2)
            result[c, :, w] = np.einsum("sij,sj->si", jones, optics)
            unsolved = float(np.sum(energy[c, w][~transfer.live]))
            astray = float(np.sum(energy[c, w][~transfer.facing]))
            reflected = 0.0
            if self.face == "fresnel":
                b = np.einsum("sij,sj->si", transfer.forward, optics)
                kept = np.einsum("sij,sj->si", transfer.middle, b)
                norm = np.sum(np.abs(b) ** 2, axis=-1)
                safe = np.where(norm > 0, norm, 1.0)
                share = np.where(
                    norm > 0, 1.0 - np.sum(np.abs(kept) ** 2, -1) / safe, 0.0
                )
                reflected = float(np.sum((share * energy[c, w])[transfer.live]))
            moved = limits.moved(transfer, optics, energy[c, w], w, omega.size)
            return reflected, unsolved, astray, moved

        moves = _Moves.none(omega.size)
        astray = 0.0
        if columns.size:
            parts = _solve_blocks(columns.size, 1, solve)
            for part in parts:
                moves = moves + part[3]
            lost = math.fsum(part[0] for part in parts)
            dead += math.fsum(part[1] for part in parts)
            astray = math.fsum(part[2] for part in parts)
        away = _refuse_astray(astray, float(np.sum(energy)))
        out = np.zeros_like(spectrum)
        out[:, :, band] = np.conj(result)
        diagnostics = {
            "solved_samples": float(columns.size),
            "solved_share": float(columns.size / max(keep.size, 1)),
            "back_facing_share": away,
        }
        return out, lost, dead, moves, diagnostics

    def _radial(  # noqa: PLR0917 - the approximation, its estimate
        self,
        space: RadialGrid,
        spectrum: np.ndarray,
        energies: np.ndarray,
        band: np.ndarray,
        omega: np.ndarray,
        n_a: np.ndarray,
        inside: np.ndarray,
        central: dict[str, float | np.ndarray],
        affine: np.ndarray,
        limits: _Limits,
    ) -> tuple[np.ndarray, float, float, _Moves, dict[str, float]]:
        """Apply one matrix per ring (:func:`_ring_jones`), with its error.

        - Returns: the spectrum, the Fresnel loss, the removed energy, the energy moved
          far, diagnostics.
        """
        axes = eigen_axes(np.asarray(central["axes"]))
        count = int(self.azimuths)
        phis = 2 * np.pi * np.arange(count) / count
        rings = np.asarray(space.k_r)
        out = np.zeros_like(spectrum)
        group, outer = self._group(omega)

        def solve(cols: slice) -> tuple[tuple[float, ...], _Moves]:
            """Solve some rings; return their loss, removed energy and sums."""
            kr = rings[cols, None, None]
            kx = kr * np.cos(phis)[None, :, None]
            ky = kr * np.sin(phis)[None, :, None]
            transfer = self._transfer(
                omega[None, None, :],
                kx,
                ky,
                n_a[None, None, :],
                inside[None, None, ...],
                np.eye(3),
                (group[None, None, ...], outer[None, None, :]),
            )
            jones = transfer.jones  # (nr, M, n_band, 2, 2)
            approx = _ring_jones(transfer)  # (nr, n_band, 2, 2)
            live = np.all(transfer.live, axis=1)  # (nr, n_band)
            approx = np.where(live[..., None, None], approx, 0.0)
            optics = np.conj(spectrum[cols][:, :, band])  # (nr, 2, n_band)
            field = np.einsum(
                "rwij,rjw->riw", approx * affine[None, :, None, None], optics
            )
            block = out[cols]
            block[:, :, band] = np.conj(field)
            out[cols] = block
            power = np.sum(np.abs(optics) ** 2, axis=1)
            # The ring's flux per unit |E_perp|^2, its mean |E_z|^2 included.
            energy_w = energies[cols][:, band] / np.where(power > 0.0, power, 1.0)
            dead = float(np.sum((energy_w * power)[~live]))
            residual = np.einsum("rmwij,rjw->rmwi", jones - approx[:, None], optics)
            error_sq = float(
                np.sum(energy_w * np.mean(np.sum(np.abs(residual) ** 2, -1), axis=1))
            )
            norm_sq = float(np.sum(energy_w * power))
            kappa_sq = float(np.sum(energy_w * power * kr[:, 0] ** 2))
            lost = 0.0
            if self.face == "fresnel":
                kept = np.einsum("rwij,rjw->rwi", approx, optics)
                lost = float(np.sum(energy_w * (power - np.sum(np.abs(kept) ** 2, -1))))
            field_in = np.swapaxes(optics, 1, 2)[:, None]  # (nr, 1, n_band, 2)
            moved = limits.moved(
                transfer,
                field_in,
                (energy_w * power)[:, None] / count,
                np.arange(omega.size),
                omega.size,
            )
            return (lost, dead, error_sq, norm_sq, kappa_sq), moved

        parts = _solve_blocks(rings.size, omega.size * count, solve)
        lost, dead, error_sq, norm_sq, kappa_sq = (
            math.fsum(column) for column in zip(*(p[0] for p in parts), strict=True)
        )
        moves = _Moves.none(omega.size)
        for part in parts:
            moves = moves + part[1]
        estimate = math.sqrt(error_sq / norm_sq) if norm_sq > 0 else 0.0
        rms_kappa = math.sqrt(kappa_sq / norm_sq / 2) if norm_sq > 0 else 0.0
        walk = [
            math.hypot(
                float(np.asarray(central["shift_x"])[j]),
                float(np.asarray(central["shift_y"])[j]),
            )
            * rms_kappa
            for j in (0, 1)
        ]
        if estimate > self.warning_level:
            msg = (
                f"the radial plate approximation drops an estimated rms relative field "
                f"error of {estimate:.3e} (walk-off over the beam radius "
                f"{max(walk):.3e}), above {self.warning_level:g}: use a Cartesian plane"
            )
            warnings.warn(msg, RadialPlateWarning, stacklevel=4)
        diagnostics = {
            "radial_error_estimate": estimate,
            "walkoff_over_radius_slow": walk[0],
            "walkoff_over_radius_fast": walk[1],
            "radial_axis_angle": float(math.atan2(axes[1, 0], axes[0, 0])),
        }
        return out, lost, dead, moves, diagnostics
