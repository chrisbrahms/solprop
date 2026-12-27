# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Move a radial field plane onto a Cartesian grid (SEP 62, Q11).

An axisymmetric run is far cheaper than a Cartesian one, but a crystal, a tilted plate
or an off-axis element needs two transverse dimensions. :func:`to_cartesian` is the one
controlled conversion. The two-dimensional Fourier transform of a field
:math:`E(\rho)` depends on :math:`|\kappa|` alone and is its Hankel transform, so each
Cartesian column takes

.. math:: \tilde E(\kappa_x, \kappa_y)
    = 2\pi\int_0^R E(\rho) J_0(|\kappa|\rho)\,\rho\,d\rho ,

evaluated with the radial grid's own quadrature, which on the grid's own wavenumbers
is its stored Hankel spectrum. Nothing is interpolated in space and no wave is aliased.
Each polarisation component is converted alike, so the energy, whose radial measure is
the azimuthal mean of the Cartesian one, is kept without a renormalisation.

What the Cartesian grid cannot hold is the light outside its window and the waves beyond
its band. Both shares are measured on the radial plane before the conversion, to that
grid's quadrature (a few per cent of the share), and refused above a tolerance.
"""

import dataclasses
import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from jaxtyping import Complex, Float
from scipy.special import j0

from solprop import fourier
from solprop.coupling.elements import (
    SpatialState,
    _flux,
    _flux_weights,
    _index,
    _sample_energy,
    _to_field,
)
from solprop.coupling.plane import FieldPlane, PlaneBasis, PlaneMetric
from solprop.coupling.transport import _state
from solprop.exceptions import CouplingError
from solprop.grid import FreeGrid, LineGrid, RadialGrid
from solprop.spatial import SpatialFlux

__all__ = ["CartesianReport", "to_cartesian"]

_CHUNK_ELEMENTS = 2**22
"""Largest number of Bessel values held at once (32 MiB)."""


@dataclass(frozen=True, eq=False)
class CartesianReport:
    """What a radial plane's conversion kept and what it could not hold.

    Attributes
    ----------
    energy_in, energy_out : float
        Vector-flux energy of the radial and of the Cartesian plane, J.
    window_loss : float
        Share of the field, weighted by ``n |E|^2``, outside the Cartesian grid's
        requested half-widths. The part beyond the corners of its period is left out;
        the rest of what lies beyond the period wraps.
    band_loss : float
        Share of the energy in waves beyond the Cartesian grid's band, left out.
    omega : numpy.ndarray
        The active frequencies, rad/s, shape ``(n_active,)``.
    window_spectrum, band_spectrum : numpy.ndarray
        The two shares of each active frequency's own content, zero where it has none:
        a weak wing of a broad spectrum can lose most of its light within a small
        total.
    """

    energy_in: float
    energy_out: float
    window_loss: float
    band_loss: float
    omega: Float[np.ndarray, " n_active"]
    window_spectrum: Float[np.ndarray, " n_active"]
    band_spectrum: Float[np.ndarray, " n_active"]

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for name in ("omega", "window_spectrum", "band_spectrum"):
            values = np.array(getattr(self, name), dtype=np.float64)
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def _outside_rectangle(
    radius: Float[np.ndarray, " n"], half_x: float, half_y: float
) -> Float[np.ndarray, " n"]:
    """Return the fraction of each centred circle that lies outside a rectangle.

    A circle leaves each pair of sides over the arcs ``4 arccos(half / radius)``; the
    two pairs' arcs meet when it passes the corners, and nothing is then left inside.
    """
    arcs = sum(
        np.arccos(np.minimum(1.0, half / radius)) * 2.0 / math.pi
        for half in (half_x, half_y)
    )
    return np.minimum(1.0, arcs)


def _outside_band(
    state: SpatialState, flux: SpatialFlux, half_x: float, half_y: float
) -> Float[np.ndarray, "n_columns n_omega"]:
    r"""Return the fraction of each radial sample's vector flux beyond a rectangle.

    The field points one way all round a ring, so its split into s and p, whose fluxes
    per ``|E|^2`` are ``Y_s`` and ``Y_p``, turns with the azimuth. Over the arcs lost,
    of half-angles ``a_x`` and ``a_y`` about the two axes, the flux integrates to

    .. math:: \frac{2}{\pi}(a_x + a_y) + \frac{\sin 2a_x - \sin 2a_y}{\pi}
        \frac{Y_p - Y_s}{Y_p + Y_s}\frac{|E_x|^2 - |E_y|^2}{|E_x|^2 + |E_y|^2}

    of the ring's own. The second term is zero for a square band. A scalar plane is
    polarised along x.
    """
    q = cast("RadialGrid", state.space).k_r
    a_x, a_y = (np.arccos(np.minimum(1.0, half / q)) for half in (half_x, half_y))
    arcs = _outside_rectangle(q, half_x, half_y)
    # Where the arcs meet the whole ring is lost.
    skew = np.where(arcs < 1.0, np.sin(2.0 * a_x) - np.sin(2.0 * a_y), 0.0) / math.pi
    across, along = _flux_weights(state, flux, slice(None))
    total = along + across
    power = abs(state.spectrum) ** 2
    density = np.sum(power, axis=1)
    balance = 2.0 * power[:, 0] - density  # |E_x|^2 - |E_y|^2
    lean = np.divide(along - across, total, out=np.zeros_like(total), where=total > 0)
    lean *= np.divide(balance, density, out=np.zeros_like(density), where=density > 0)
    return arcs[:, None] + skew[:, None] * lean


def _shares(
    lost: Float[np.ndarray, " n"], total: Float[np.ndarray, " n"]
) -> tuple[float, Float[np.ndarray, " n"]]:
    """Return the share lost over all bins and in each, zero where there is nothing."""
    whole = float(np.sum(total))
    each = np.divide(lost, total, out=np.zeros_like(total), where=total > 0)
    return (float(np.sum(lost)) / whole if whole > 0 else 0.0), each


def _check_sums(
    planes: tuple[tuple[Float[np.ndarray, "_ n_omega"], SpatialState], ...],
    moved: float,
    tolerance: float,
) -> None:
    """Refuse a conversion whose two grids do not sum the same waves alike.

    `planes` holds each plane's sample energies and state, the radial one first. Two
    comparisons, each to `tolerance`:

    - The norm, ``n |E|^2`` summed, beyond what a change of the field by `moved`
      of its norm, the field left out and the field folded, can make. It fails for a
      radial field at the edge of its own grid's band, which its nodes do not resolve.
    - The flux per ``n |E|^2``. It fails where a p wave's ``1/cos(theta)`` is not
      resolved, as at a column that happens to lie at grazing. Light lost or folded at
      the window's edge changes both parts of the ratio alike.
    """
    slack = (2.0 + moved) * moved
    norms, fluxes = [], []
    for energy, held in planes:
        grid = held.grid
        weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
        weights = weights * np.real(_index(held.medium, grid))
        power = np.sum(abs(held.spectrum) ** 2, axis=1) @ weights
        norms.append(float(held.space.spectral_weights @ power))
        fluxes.append(float(np.sum(energy)))
    if norms[0] == 0.0 or fluxes[0] == 0.0:
        return
    change = norms[1] / norms[0] - 1.0
    if abs(change) > tolerance + slack:
        msg = (
            f"the field's norm changes by {change:.3e} on the Cartesian grid, beyond "
            f"what its losses allow ({slack:.3e}) by over {tolerance:.1e}: the radial "
            "grid does not resolve the field. Refine the radial run"
        )
        raise CouplingError(msg)
    error = (fluxes[1] / fluxes[0]) / (1.0 + change) - 1.0
    if abs(error) > tolerance:
        msg = (
            f"the field's flux on the Cartesian grid departs by {error:.3e} from that "
            f"on the radial one, above {tolerance:.1e}: it reaches grazing angles, "
            "where the grids do not resolve it. Collimate the beam on the radial plane "
            "first"
        )
        raise CouplingError(msg)


def _images(space: FreeGrid, radius: float) -> int:
    """Return the most periodic images of one node inside a centred disc, at least one.

    The node itself is not counted. A disc through the corners of a square period holds
    one image of a node near a side; that of a long, narrow one holds several.
    """
    counts = np.zeros(space.n_columns, dtype=int)
    period_x, period_y = (
        count * float(axis[1] - axis[0])
        for count, axis in ((space.n_x, space.x), (space.n_y, space.y))
    )
    x, y = np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)
    reach_x, reach_y = (math.ceil(radius / p) for p in (period_x, period_y))
    for m in range(-reach_x, reach_x + 1):
        for n in range(-reach_y, reach_y + 1):
            if m or n:
                far = np.hypot(x + m * period_x, y + n * period_y)
                counts += far < radius * (1.0 - 1e-12)
    return max(1, int(np.max(counts)))


def _columns(
    field: Complex[np.ndarray, "n_r n_values"], source: RadialGrid, space: FreeGrid
) -> Complex[np.ndarray, "n_columns n_values"]:
    """Return the Cartesian columns of nodal radial fields.

    One Hankel sum for each distinct ``|kappa|``, zero beyond the radial grid's own
    band, where its quadrature no longer resolves the Bessel function.
    """
    kappa, place = np.unique(np.sqrt(space.kperp_sq), return_inverse=True)
    held = np.flatnonzero(kappa <= source.hankel.zeros[-1] / source.outer_radius)
    values = np.zeros((kappa.size, field.shape[1]), dtype=np.complex128)
    weighted = source.radial_weights[:, None] * field
    size = max(1, _CHUNK_ELEMENTS // source.n_r)
    for start in range(0, held.size, size):
        some = held[start : start + size]
        values[some] = j0(np.outer(kappa[some], source.r)) @ weighted
    # The raw DFT starts at the first node, half a period from the centre: a sign that
    # alternates along each axis; and it sums nodes, not area.
    order_x = np.rint(np.fft.fftfreq(space.n_x) * space.n_x).astype(int)
    order_y = np.rint(np.fft.fftfreq(space.n_y) * space.n_y).astype(int)
    odd = (np.tile(order_x, space.n_y) + np.repeat(order_y, space.n_x)) % 2
    area = float(space.spatial_weights[0])
    return values[place] * ((1.0 - 2.0 * odd) / area)[:, None]


def to_cartesian(
    plane: FieldPlane, space: FreeGrid, *, tolerance: float = 1e-4
) -> tuple[FieldPlane, CartesianReport]:
    """Return a radial plane's field on a Cartesian grid.

    The temporal grid, reference, geometry and medium are unchanged. The polarisation
    is kept: a scalar plane stays scalar, along the plane's x axis.

    Parameters
    ----------
    plane : FieldPlane
        A radial plane with its medium.
    space : solprop.grid.FreeGrid
        The Cartesian grid. A line grid is refused: a round beam is not uniform in y.
    tolerance : float, optional
        Largest share of the field outside the grid's requested half-widths, times the
        number of periods it can fold from (one for a square window), and largest share
        of the energy beyond its band. The two planes' flux per ``n |E|^2`` must also
        agree to it, which fails for a field that reaches grazing angles, and their
        norms, beyond what the losses allow. Default 1e-4,
        the budget of a hand-over.

    Returns
    -------
    tuple
        The Cartesian :class:`~solprop.coupling.plane.FieldPlane` and its
        :class:`CartesianReport`.

    Raises
    ------
    CouplingError
        If the plane is not radial or has no medium, `space` is not a Cartesian grid,
        the tolerance is not a share, either share exceeds it, or the two
        grids' flux of the same waves differs by more than it.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry, to_cartesian
    >>> from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), 2e-13)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    >>> plane = FieldPlane.from_pulse(SpatialPulse(pulse, 1e-4), grid,
    ...     PlaneGeometry(0.0), space=RadialGrid(6e-4, 48), medium=SpatialMedium())
    >>> square, report = to_cartesian(plane, FreeGrid(4e-4, 32, 4e-4, 32))
    >>> square.kind, bool(abs(report.energy_out / report.energy_in - 1) < 1e-9)
    ('cartesian', True)
    """
    if not (math.isfinite(tolerance) and 0.0 <= tolerance < 1.0):
        msg = f"tolerance is a share in [0, 1), got {tolerance!r}"
        raise CouplingError(msg)
    if plane.kind != "radial":
        msg = f"to_cartesian takes a radial plane, got a {plane.kind} plane"
        raise CouplingError(msg)
    if plane.geometry.held != (0.0, 0.0):
        msg = (
            "a radial plane is centred on its path axis and holds no shift, got "
            f"held={plane.geometry.held}"
        )
        raise CouplingError(msg)
    if not isinstance(space, FreeGrid) or isinstance(space, LineGrid):
        msg = (
            "to_cartesian needs a FreeGrid; a round beam has no line plane, which "
            f"would be uniform in y: got {type(space).__name__}"
        )
        raise CouplingError(msg)
    state = _state(plane)
    source = state.space
    assert isinstance(source, RadialGrid)
    grid = state.grid
    active = np.flatnonzero(np.any(state.spectrum != 0, axis=(0, 1)))
    band = np.flatnonzero(grid.active_mask & (grid.omega > 0))

    nodal = _to_field(source, state.spectrum)
    index = np.real(_index(state.medium, grid))
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind) * index
    content = source.radial_weights[:, None] * weights * np.sum(abs(nodal) ** 2, axis=1)
    beyond = _outside_rectangle(source.r, space.radius_x, space.radius_y)
    flux = _flux(state)
    before = _sample_energy(state, flux)
    step_x, step_y = (float(axis[1] - axis[0]) for axis in (space.x, space.y))
    steep = _outside_band(state, flux, math.pi / step_x, math.pi / step_y)
    window_loss, window_spectrum = _shares(beyond @ content, np.sum(content, axis=0))
    band_loss, band_spectrum = _shares(
        np.sum(steep * before, axis=0), np.sum(before, axis=0)
    )
    # The columns sum every periodic image of the field, in phase for a wide halo. The
    # field beyond the period's corners is outside the window at every azimuth and is
    # left out; what remains outside folds onto a node at most `images` times.
    corner = math.hypot(space.n_x * step_x, space.n_y * step_y) / 2.0
    images = _images(space, corner)
    nodal = np.where((source.r <= corner)[:, None, None], nodal, 0.0)
    if images * window_loss > tolerance:
        msg = (
            f"{window_loss:.3e} of the field lies outside the Cartesian window of "
            f"half-widths {space.radius_x:.4g} m and {space.radius_y:.4g} m and can "
            f"fold onto a node from {images} period(s), above "
            f"{tolerance:.1e}: widen it, or image the beam down on the radial "
            "plane first"
        )
        raise CouplingError(msg)
    if band_loss > tolerance:
        msg = (
            f"{band_loss:.3e} of the energy is in waves beyond the Cartesian grid's "
            f"band, node spacings {step_x:.4g} m and {step_y:.4g} m, above "
            f"{tolerance:.1e}: refine it, or collimate the beam on the radial "
            "plane first"
        )
        raise CouplingError(msg)

    spectrum = np.zeros(
        (space.n_columns, state.n_pol, grid.n_omega), dtype=np.complex128
    )
    flat = nodal[:, :, active].reshape(source.n_r, -1)
    spectrum[:, :, active] = _columns(flat, source, space).reshape(
        space.n_columns, state.n_pol, active.size
    )
    converted = state.with_spectrum(spectrum, space=space)
    flux_out = _flux(converted)
    after = _sample_energy(converted, flux_out)
    # By the triangle inequality the norm moves by at most the norms of what was left
    # out, at the corners and beyond the band, and of what folded.
    _check_sums(
        ((before, state), (after, converted)),
        (1.0 + math.sqrt(images)) * math.sqrt(window_loss) + math.sqrt(band_loss),
        tolerance,
    )
    basis = PlaneBasis.of_space(space)
    history = (
        f"to_cartesian: {source!r} -> {space!r}, window loss {window_loss:.3e}, "
        f"band loss {band_loss:.3e}"
    )
    moved = dataclasses.replace(
        plane,
        kind=basis.kind,
        samples=fourier.spectrum_to_optics(converted.spectrum, kind=grid.kind),
        units="V/m",
        basis=basis,
        metric=PlaneMetric.from_flux(flux_out),
        nodal=None,
        analytic=None,
        provenance=plane.provenance.then(history),
    )
    report = CartesianReport(
        float(np.sum(before)),
        float(np.sum(after)),
        window_loss,
        band_loss,
        grid.omega[band],
        window_spectrum[band],
        band_spectrum[band],
    )
    return moved, report
