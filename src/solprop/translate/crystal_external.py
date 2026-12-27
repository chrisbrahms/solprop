# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""An outside beam on a crystal run's columns, as equal-flux s and p (SEP 62 4.5).

:func:`outside_amplitudes` builds the field of a member launched from outside
(:class:`~solprop.crystal.launch.ExternalBeam`) on the face plane, at every column and
bin, as the equal-flux ``(b_s, b_p)`` of the outside medium (SEP 62 section 4.2),
unscaled: the launch's realisation scales it to the request in the outside vector flux
and carries it through the face.

**Conventions.** Kernel (internal) convention, the layout ``(n_modes, 2, n_omega)``,
column ``c`` holding physical ``q_c = -k^(s)_c``. The stored transverse spectrum is
the raw DFT of the samples at the grid's nodes ``space.x`` (and ``space.y``), whose
first node ``x_0 = -radius`` is its phase origin: a field ``f`` centred at the origin
with continuous transform ``F(k^(s))`` is stored as ``F(k^(s)) exp(i k^(s) x_0) /
dx`` (up to aliasing), and for an even count that factor is ``(-1)^m``. The closed
form below carries it, so that its result matches what
:meth:`~solprop.pulses.SpatialPulse.build` stores for the same beam.

**The "frame" model** (SEP 62 section 6.4, option A). The beam's axes are the
laboratory ``x``, ``y`` and ``z`` carried by the least rotation from ``z`` to its
axis ``u``: ``e_1``, ``e_2``, ``e_3 = u``. A laboratory plane wave
``k = (q, k_z^a)`` has beam-frame components ``kappa' = (e_1 . k, e_2 . k)`` and
``k'_z = u . k``. A Gaussian of field waist ``w`` normal to its axis has the angular
spectrum ``exp(-|kappa'|^2 w^2 / 4)`` per unit ``d^2 kappa'`` (per ``d kappa'`` on a
line), and per unit ``d^2 q`` in the laboratory it is that times ``k'_z / k_z^a``,
since ``d^2 kappa / k_z`` (and ``d kappa / k_z`` in two dimensions) is invariant under
a rotation. Its polarisation is the beam-frame Jones vector ``J`` read as a
transverse field in the beam frame, ``E' = (J_1, J_2, -(kappa' . J) / k'_z)``, turned
to the laboratory. A plane wave going backwards in the beam frame (``k'_z <= 0``) is
not part of the beam and is left at zero.

**The "screen" model** (option B). The beam's profile, its waist normal to its axis as
in the "frame" model, read on the face plane: the node ``(x, y)`` lies at the distance
``sqrt(x^2 + y^2 - (u_x x + u_y y)^2)`` from the axis, so the footprint is longer by
``1 / cos(theta)`` in the plane of incidence only. It is given the laboratory transverse
polarisation of the central ray's ``s`` or ``q_hat``, and tilted by the screen
``exp(-i n_a omega / c (x sin(theta_x) + y sin(theta_y)))`` on the nodes, as
:class:`~solprop.pulses.SpatialPulse` tilts; then read as a transverse field
(:func:`~solprop.translate.crystal_face.transverse_to_sp`). Its error is
:func:`screen_error`, which the launch judges against its budget.
"""

import math
from typing import cast

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop.constants import C
from solprop.crystal.face import sp_frame
from solprop.crystal.launch import ExternalBeam, LaunchMember
from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, TimeGrid
from solprop.pulses import Pulse, SpatialPulse, reaches_window_edge
from solprop.translate.crystal import crystal_columns
from solprop.translate.crystal_face import sp_to_transverse, transverse_to_sp

__all__ = [
    "beam_axes",
    "central_polarisation",
    "outside_amplitudes",
    "refuse_wrap",
    "screen_error",
]

_OCCUPIED_BIN = 1e-6
"""The share of the strongest bin's energy above which a bin counts as occupied."""


def beam_axes(angle: tuple[float, float]) -> Float[np.ndarray, "3 3"]:
    """Return the beam's axes ``e_1``, ``e_2``, ``u`` as rows, laboratory components.

    ``u = (sin(theta_x), sin(theta_y), sqrt(1 - sin^2(theta_x) - sin^2(theta_y)))``;
    ``e_1`` and ``e_2`` are ``x`` and ``y`` turned by the least rotation taking ``z``
    to ``u`` (Rodrigues' formula about ``z x u``). The matrix ``R`` with these rows
    maps a laboratory vector to beam-frame components.

    Parameters
    ----------
    angle : tuple of float
        ``(theta_x, theta_y)``, rad, with ``sin^2(theta_x) + sin^2(theta_y) < 1``.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3), orthogonal, determinant 1.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.translate.crystal_external import beam_axes
    >>> np.round(beam_axes((np.pi / 6, 0.0)), 6).tolist()
    [[0.866025, 0.0, -0.5], [0.0, 1.0, 0.0], [0.5, 0.0, 0.866025]]
    """
    sin_x, sin_y = math.sin(angle[0]), math.sin(angle[1])
    axis = np.array([sin_x, sin_y, math.sqrt(1.0 - sin_x**2 - sin_y**2)])
    # Rodrigues for z -> u: R v = v cos + (n x v) sin + n (n . v)(1 - cos), with
    # n = z x u / |z x u|, cos = u_z.
    cosine = axis[2]
    cross = np.array([-axis[1], axis[0], 0.0])
    sine = float(np.linalg.norm(cross))
    if sine == 0.0:
        return np.eye(3)
    normal = cross / sine
    skew = np.array(
        [
            [0.0, -normal[2], normal[1]],
            [normal[2], 0.0, -normal[0]],
            [-normal[1], normal[0], 0.0],
        ]
    )
    rotation = np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)
    # Columns of the rotation are the turned x, y, z; the rows of R are those.
    return rotation.T


def central_polarisation(
    external: ExternalBeam,
) -> tuple[Complex[np.ndarray, " 2"], Float[np.ndarray, " 3"], Float[np.ndarray, " 3"]]:
    """Return the beam-frame Jones vector (optics), and the central ray's s and p.

    "s" and "p" are those of the central ray ``u``: ``s = z x u / |z x u|`` (``y`` at
    normal incidence), ``p = s x u``; a Jones vector is used as given, normalised.

    Parameters
    ----------
    external : ExternalBeam
        The member's crossing.

    Returns
    -------
    jones : numpy.ndarray
        Optics convention, unit norm, in ``(e_1, e_2)``.
    s_central, p_central : numpy.ndarray
        Laboratory unit vectors.

    Examples
    --------
    >>> from solprop.crystal.launch import ExternalBeam
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal_external import central_polarisation
    >>> crossing = ExternalBeam((0.0, 0.0), "p", SpatialMedium(material=1 + 0j),
    ...     "fresnel")
    >>> central_polarisation(crossing)[0].tolist()
    [(1+0j), 0j]
    """
    axes = beam_axes(external.angle)
    axis = axes[2]
    cross = np.cross([0.0, 0.0, 1.0], axis)
    size = float(np.linalg.norm(cross))
    s_central = np.array([0.0, 1.0, 0.0]) if size == 0.0 else cross / size
    p_central = np.cross(s_central, axis)
    if external.polarisation == "s":
        lab = s_central
    elif external.polarisation == "p":
        lab = p_central
    else:
        given = np.asarray(external.polarisation, dtype=np.complex128)
        return given / np.linalg.norm(given), s_central, p_central
    jones = np.array([axes[0] @ lab, axes[1] @ lab], dtype=np.complex128)
    return jones, s_central, p_central


def _origin_phase(space: PlaneWaveGrid | FreeGrid) -> Complex[np.ndarray, " n_modes"]:
    """Return ``exp(i (k^(s)_x x_0 + k^(s)_y y_0))``: the first node as phase origin."""
    if isinstance(space, PlaneWaveGrid):
        return np.ones(1, dtype=np.complex128)
    k_x = np.asarray(space.k_x)[None, :]
    k_y = np.asarray(space.k_y)[:, None]
    x_0, y_0 = float(np.asarray(space.x)[0]), float(np.asarray(space.y)[0])
    return np.exp(1j * (k_x * x_0 + k_y * y_0)).reshape(-1)


def _displacement_phase(
    space: PlaneWaveGrid | FreeGrid, displacement: tuple[float, float]
) -> Complex[np.ndarray, " n_modes"]:
    """Return the kernel-convention shift ``exp(-i k^(s) . d)`` of each column."""
    if isinstance(space, PlaneWaveGrid) or not any(displacement):
        return np.ones(space.n_columns, dtype=np.complex128)
    k_x = np.asarray(space.k_x)[None, :]
    k_y = np.asarray(space.k_y)[:, None]
    return np.exp(-1j * (k_x * displacement[0] + k_y * displacement[1])).reshape(-1)


def _temporal_spectrum(
    member: LaunchMember, grid: TimeGrid
) -> Complex[np.ndarray, " n_omega"]:
    """Return the member's temporal spectrum, kernel convention, any scale."""
    beam = member.beam
    temporal = beam.temporal if isinstance(beam, SpatialPulse) else beam
    temporal = cast("Pulse", temporal)
    return np.asarray(temporal.build(grid), dtype=np.complex128)[0, 0]


def _refuse_geometry(external: ExternalBeam, space: PlaneWaveGrid | FreeGrid) -> None:
    """Refuse an angle the transverse grid cannot carry."""
    if isinstance(space, PlaneWaveGrid) and any(external.angle):
        msg = (
            "the plane wave holds the column q = 0 only: a member launched from "
            f"outside takes normal incidence there, got angle={external.angle!r}"
        )
        raise TranslationError(msg)
    if isinstance(space, LineGrid) and external.angle[1] != 0.0:
        msg = (
            "a line is uniform in y: a member launched from outside takes theta_y = 0 "
            f"there, got angle={external.angle!r}"
        )
        raise TranslationError(msg)


def outside_amplitudes(
    member: LaunchMember,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Return an outside member's equal-flux ``(b_s, b_p)`` on every column, unscaled.

    Parameters
    ----------
    member : LaunchMember
        A member with an :class:`~solprop.crystal.launch.ExternalBeam`.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.
    index : numpy.ndarray
        The outside medium's real index per bin
        (:func:`~solprop.translate.crystal_face.outside_index`).

    Returns
    -------
    numpy.ndarray
        Kernel convention, shape (n_modes, 2, n_omega); zero on samples the outside
        medium does not propagate and outside the positive frequencies.

    Raises
    ------
    TranslationError
        For an angle the grid cannot carry (module docstring).
    """
    external = cast("ExternalBeam", member.external)
    _refuse_geometry(external, space)
    spectrum = _temporal_spectrum(member, grid)
    if external.tilt_model == "screen" and isinstance(member.beam, SpatialPulse):
        return _screen_amplitudes(member, grid, cast("FreeGrid", space), index)
    jones_optics, _, _ = central_polarisation(external)
    jones = fourier.to_internal(jones_optics)
    axes = beam_axes(external.angle)
    q_x, q_y = crystal_columns(space)
    omega = np.asarray(grid.omega, dtype=np.float64)
    wavenumber = index * np.where(omega > 0.0, omega, 0.0) / C
    q_x, q_y = q_x[:, None], q_y[:, None]
    k_z_squared = wavenumber[None, :] ** 2 - q_x**2 - q_y**2
    propagating = (k_z_squared > 0.0) & (omega[None, :] > 0.0)
    k_z = np.sqrt(np.where(propagating, k_z_squared, 1.0))
    lab = np.stack(np.broadcast_arrays(q_x, q_y, k_z), axis=-1)
    kappa_1, kappa_2, k_z_beam = (lab @ axes[row] for row in range(3))
    live = propagating & (k_z_beam > 0.0)
    safe_beam = np.where(live, k_z_beam, 1.0)
    beam = member.beam
    if isinstance(beam, SpatialPulse):
        profile = np.exp(-(kappa_1**2 + kappa_2**2) * beam.waist**2 / 4.0)
    else:
        profile = np.ones_like(kappa_1)
    jacobian = safe_beam / k_z
    # The beam-frame field, transverse to k' as a stored transverse field is, then
    # turned to the laboratory: E = R^T E'.
    longitudinal = -(kappa_1 * jones[0] + kappa_2 * jones[1]) / safe_beam
    field = (
        jones[0] * axes[0][None, None, :]
        + jones[1] * axes[1][None, None, :]
        + longitudinal[..., None] * axes[2][None, None, :]
    )
    s_hat, q_hat = sp_frame(q_x, q_y)
    cos_theta = np.where(
        propagating, k_z / np.where(wavenumber > 0, wavenumber, 1.0), 0.0
    )
    sin_theta = np.where(
        propagating, np.hypot(q_x, q_y) / np.where(wavenumber > 0, wavenumber, 1.0), 0.0
    )
    e_s = s_hat[..., 0] * field[..., 0] + s_hat[..., 1] * field[..., 1]
    e_p = (
        cos_theta * (q_hat[..., 0] * field[..., 0] + q_hat[..., 1] * field[..., 1])
        - sin_theta * field[..., 2]
    )
    eta = np.where(propagating, index[None, :] * cos_theta, 0.0)
    scale = np.sqrt(eta) * profile * jacobian * spectrum[None, :]
    if isinstance(beam, SpatialPulse) and beam.propz != 0.0:
        # Carried along the beam's own axis from its waist to the face, less the delay
        # of the axis at the grid's reference frequency: the pulse stays at t = 0.
        delay = _inverse_group_velocity(wavenumber, grid)
        carried = np.where(live, k_z_beam, 0.0) - delay * omega[None, :]
        scale = scale * np.exp(-1j * carried * beam.propz)
    phase = (_origin_phase(space) * _displacement_phase(space, _displacement(beam)))[
        :, None
    ]
    amplitudes = np.stack([e_s, e_p], axis=1) * (scale * phase)[:, None, :]
    return np.where(live[:, None, :], amplitudes, 0.0)


def screen_error(
    member: LaunchMember,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
) -> float:
    r"""Return the relative field error of a member built by the "screen" model.

    To first order in ``1 / (k w)``, and with both fields scaled to the same vector
    flux, :math:`\epsilon_B=c_m\tan\theta/(kw)` (SEP 62 section 6.4): the screen
    leaves out the beam's propagation across its tilted footprint and the turned
    longitudinal field. ``w`` is the beam's own waist, and ``k`` that of the longest
    wavelength the pulse occupies (:data:`_OCCUPIED_BIN`).

    Parameters
    ----------
    member : LaunchMember
        A :class:`~solprop.pulses.SpatialPulse` with an
        :class:`~solprop.crystal.launch.ExternalBeam`.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid: a line has its own coefficient.
    index : numpy.ndarray
        The outside medium's real index per bin.

    Returns
    -------
    float
        The rms field error over the field's norm; 0 at normal incidence.
    """
    external = cast("ExternalBeam", member.external)
    beam = cast("SpatialPulse", member.beam)
    cosine = float(beam_axes(external.angle)[2, 2])
    tangent = math.sqrt(max(1.0 - cosine**2, 0.0)) / cosine
    m = float(beam.m)
    if isinstance(space, LineGrid):
        jones, _, _ = central_polarisation(external)
        half = 1.0 / (2.0 * m)
        polarised = float(np.abs(jones[0]) ** 2)  # e_1 lies in the plane of incidence
        square = (
            (m**4 / 4.0 * (2.0 - half + half**2) + m**2 / 2.0 * polarised)
            * 2.0 ** (1.0 / m)
            * math.gamma(2.0 - half)
            / math.gamma(half)
        )
    else:
        square = m**2 * (m**2 + 2.0) / 4.0 * 2.0 ** (1.0 / m) / math.gamma(1.0 / m)
    power = np.abs(_temporal_spectrum(member, grid)) ** 2
    omega = np.asarray(grid.omega, dtype=np.float64)
    occupied = (power > _OCCUPIED_BIN * np.max(power)) & (omega > 0.0)
    wavenumber = float(np.min((index * omega)[occupied])) / C
    return math.sqrt(square) * tangent / (wavenumber * beam.waist)


def _inverse_group_velocity(
    wavenumber: Float[np.ndarray, " n_omega"], grid: TimeGrid
) -> float:
    """Return ``dk/d omega`` of the outside medium at the grid's reference, s/m."""
    omega = np.asarray(grid.omega, dtype=np.float64)
    band = np.flatnonzero((wavenumber > 0.0) & np.asarray(grid.active_mask))
    band = band[np.argsort(omega[band])]
    slope = np.gradient(wavenumber[band], omega[band])
    return float(np.interp(grid.omega0, omega[band], slope))


def refuse_wrap(
    member: LaunchMember,
    formed: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    index: Float[np.ndarray, " n_omega"],
) -> None:
    """Refuse an outside beam that would wrap round the time or the space window.

    The beam is written in closed form on the columns and bins of a periodic window, so
    nothing else reports a part that leaves it. The rules are
    :class:`~solprop.pulses.SpatialPulse`'s own for a moved beam, for every member: the
    pulse front's delay across the beam's footprint, out to a fluence of 1e-6 of the
    peak, is at most half the time window, and the fluence at the window's edge is at
    most 1e-6 of the peak.

    Parameters
    ----------
    member : LaunchMember
        A member launched from outside.
    formed : numpy.ndarray
        Its amplitudes (:func:`outside_amplitudes`).
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid; the plane wave has no edge.
    index : numpy.ndarray
        The outside medium's real index per bin.

    Raises
    ------
    TranslationError
        For a beam that would wrap.
    """
    beam = member.beam
    if isinstance(space, PlaneWaveGrid) or not isinstance(beam, SpatialPulse):
        return
    external = cast("ExternalBeam", member.external)
    cosine = float(beam_axes(external.angle)[2, 2])
    sine = math.sqrt(max(1.0 - cosine**2, 0.0))
    omega = np.asarray(grid.omega, dtype=np.float64)
    power = np.abs(_temporal_spectrum(member, grid)) ** 2
    occupied = (power > _OCCUPIED_BIN * np.max(power)) & (omega > 0.0)
    slowest = float(np.max(index[occupied]))
    longest = float(np.min((index * omega)[occupied])) / C
    waist = beam.waist * math.hypot(1.0, 2.0 * beam.propz / (longest * beam.waist**2))
    width = 2.0 * waist * (math.log(1e6) / 2.0) ** (1.0 / (2.0 * beam.m)) / cosine
    delay = width * sine * slowest / C
    span = float(grid.t[-1] - grid.t[0])
    if delay > span / 2.0:
        msg = (
            f"the angle {external.angle!r} rad delays the pulse front by {delay:.3g} s "
            f"across the beam's footprint, more than half the time window ({span:.3g} "
            "s), so that the pulse would wrap round it: widen the window, or use a "
            "smaller beam or angle"
        )
        raise TranslationError(msg)
    # The transverse field, not (b_s, b_p): s and p turn with the azimuth of q.
    field = sp_to_transverse(formed, index, grid, space)
    cube = field.reshape(space.n_y, space.n_x, *field.shape[1:])
    fluence = np.sum(np.abs(np.fft.ifft2(cube, axes=(0, 1))) ** 2, axis=(2, 3))
    centred = all(
        abs(shift) < half
        for shift, half in zip(
            beam.displacement,
            (
                space.radius_x,
                math.inf if isinstance(space, LineGrid) else space.radius_y,
            ),
            strict=True,
        )
    )
    if not centred or reaches_window_edge(fluence, space):
        msg = (
            f"the beam from outside, displaced by {beam.displacement} m at "
            f"{external.angle!r} rad, reaches the window's edge at the face: keep it "
            "inside the window or widen the grid"
        )
        raise TranslationError(msg)


def _displacement(beam: object) -> tuple[float, float]:
    """Return a spatial beam's displacement, none for a temporal pulse."""
    return beam.displacement if isinstance(beam, SpatialPulse) else (0.0, 0.0)


def _screen_amplitudes(
    member: LaunchMember,
    grid: TimeGrid,
    space: FreeGrid,
    index: Float[np.ndarray, " n_omega"],
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Return the "screen" model's ``(b_s, b_p)``: a paraxial tilt on the footprint."""
    external = cast("ExternalBeam", member.external)
    beam = cast("SpatialPulse", member.beam)
    jones_optics, s_central, p_central = central_polarisation(external)
    if isinstance(external.polarisation, str):
        lab = s_central if external.polarisation == "s" else p_central
        transverse = lab[:2] / np.linalg.norm(lab[:2])
    else:
        axes = beam_axes(external.angle)
        transverse = (jones_optics[0] * axes[0] + jones_optics[1] * axes[1])[:2]
    jones = fourier.to_internal(np.asarray(transverse, dtype=np.complex128))
    omega = np.asarray(grid.omega, dtype=np.float64)
    wavenumber = index * np.where(omega > 0.0, omega, 0.0) / C
    x, y = np.asarray(space.x)[None, :], np.asarray(space.y)[:, None]
    projection = x * math.sin(external.angle[0]) + y * math.sin(external.angle[1])
    # The squared distance of a node from the beam's axis, whose direction cosines in
    # the face plane are the two sines.
    square = np.maximum(x**2 + y**2 - projection**2, 0.0)
    profile = np.exp(-((square / beam.waist**2) ** beam.m))
    # Kernel convention: a beam towards +x carries exp(-i k x sin(theta)) on the nodes.
    screen = np.exp(-1j * projection[:, :, None] * wavenumber[None, None, :])
    cube = np.fft.fft2(profile[:, :, None] * screen, axes=(0, 1))
    scalar = cube.reshape(-1, grid.n_omega) * _temporal_spectrum(member, grid)
    scalar = scalar * _displacement_phase(space, beam.displacement)[:, None]
    tilted = scalar[:, None, :] * jones[None, :, None]
    amplitudes, _ = transverse_to_sp(tilted, index, grid, space)
    return amplitudes
