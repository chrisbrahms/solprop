# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plane members launched at their laboratory positions (SEP 62 Q3, V26).

The run's transverse axis is the first plane member's path axis; each plane member
enters at its held shift plus its path origin's transverse offset, and an external
member at its requested position. So a plate's storage mode (``"window"`` or
``"origin"``) has no physical effect on the launched state. The crystal is a
zero-tensor BBO on a line of 128 columns; the plate a 1 mm BK7 plate tilted by 0.5
rad about y, whose displacement ``d sin(alpha - beta) / cos(beta)`` is about 0.19 mm.
Centroids are read from the stored (kernel) amplitudes by their inverse DFT.
"""

import dataclasses
import math

import numpy as np
import pytest
from optmat.solid.models.registry import default_model

from crystal_route_cases import THRESHOLDS
from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    LinearPlate,
    PlaneGeometry,
    PlaneReference,
    ThinLens,
    transport,
)
from solprop.coupling.elements import _translation_factor
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.exceptions import OffAxisWarning, TranslationError
from solprop.fourier import spectrum_to_internal, spectrum_to_optics
from solprop.grid import FieldGrid, LineGrid
from solprop.physdata import OptmatGlass, SellmeierGlass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.translate.crystal_launch import crystal_launch_state

AIR = SpatialMedium(material=1.0 + 0j)
BK7 = SellmeierGlass(
    name="BK7 (illustrative)",
    source="illustrative",
    wavelength_range=(2e-7, 5e-6),
    citation="Schott's Sellmeier form; illustrative test values",
    poles=(
        (1.03961212, math.sqrt(0.00600069867)),
        (0.231792344, math.sqrt(0.0200179144)),
        (1.01046945, math.sqrt(103.560653)),
    ),
)
GLASS = SpatialMedium(material=BK7)
GRID = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 1e-12)
SPACE = LineGrid(1.2e-3, 128)
CONE = dataclasses.replace(THRESHOLDS, cutoff_fraction=1.5)
ORIENTATION = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
FRAME = CrystalFrame.branch("ordinary", wavelength=800e-9)
D = 1e-3
ALPHA = 0.5
WAIST = 150e-6
"""z_R = 88 mm against a 1 mm plate: no diffraction to speak of."""
ROUNDING = 1e-13


def _bbo() -> CrystalMedium:
    ordinary, extraordinary = (
        OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in "oe"
    )
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor",
        symmetry_tolerance=1e-12,
    )


BBO = _bbo()


def _pulse() -> GaussianPulse:
    return GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)


def _signal(geometry=None, reference=None) -> FieldPlane:
    beam = SpatialPulse(_pulse(), WAIST, jones=(1.0 + 0j, 0j))
    return FieldPlane.from_pulse(
        beam,
        GRID,
        PlaneGeometry(0.0) if geometry is None else geometry,
        space=SPACE,
        medium=AIR,
        reference=reference,
    )


PUMP = CrystalLaunch.external(
    SpatialPulse(_pulse(), WAIST),
    angle=(0.0, 0.0),
    polarisation="s",
    outside=AIR,
    model="reflectionless",
)


def _through(mode: str, *, tilt: float = ALPHA, thickness: float = D) -> FieldPlane:
    plate = LinearPlate(
        GLASS,
        thickness,
        AIR,
        "reflectionless",
        tilt=("y", tilt),
        displacement=mode,  # pyright: ignore[reportArgumentType] - a test value
    )
    return transport(_signal(), [plate])[0]


def _realise(launch: CrystalLaunch):
    return crystal_launch_state(
        launch, GRID, SPACE, BBO, ORIENTATION, frame=FRAME, thresholds=CONE
    )[0]


def _plane(plane: FieldPlane) -> CrystalLaunch:
    return CrystalLaunch.plane(plane, model="reflectionless")


def _centroid(state: np.ndarray) -> float:
    field = np.fft.ifft(state, axis=0)
    weight = np.sum(np.abs(field) ** 2, axis=(1, 2))
    return float(weight @ np.asarray(SPACE.x) / weight.sum())


def _relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def _displacement() -> float:
    omega = 2 * math.pi * C / 800e-9
    n = float(np.real(BK7.index(np.array([omega])))[0])
    beta = math.asin(math.sin(ALPHA) / n)
    return D * math.sin(ALPHA - beta) / math.cos(beta)


@pytest.mark.medium
def test_a_plane_member_and_a_pump_launch_the_same_state_in_either_mode():
    # V26 and the offset: the signal through a tilted plate beside a fresh external
    # pump. The storage mode changes nothing; the signal-pump offset is the plate's
    # displacement (to the lateral colour, a few 1e-6 of it here).
    states = {}
    for mode in ("window", "origin"):
        signal = _through(mode)
        states[mode] = _realise(_plane(signal) + PUMP).state
        offset = _centroid(_realise(_plane(signal)).state) - _centroid(
            _realise(PUMP).state
        )
        assert offset == pytest.approx(_displacement(), rel=1e-5)
    assert _relative(states["window"], states["origin"]) < ROUNDING


@pytest.mark.medium
def test_a_lens_after_the_plate_changes_nothing_between_modes():
    # V26 with a lens between the plate and the launch: the lens acts about the
    # path axis whichever way the plate stored the shift, so the launched states
    # agree to rounding (they differed by 0.24 relative when the lens acted about
    # the window centre). The lens on the axis warns of the plate's displacement.
    lens = ThinLens(0.5, model_error=0.5)
    states = {}
    for mode in ("window", "origin"):
        plate = LinearPlate(
            GLASS,
            D,
            AIR,
            "reflectionless",
            tilt=("y", ALPHA),
            displacement=mode,  # pyright: ignore[reportArgumentType] - a test value
        )
        with pytest.warns(OffAxisWarning, match=r"by \+185\.8 µm in x"):
            signal = transport(_signal(), [plate, lens])[0]
        states[mode] = _realise(_plane(signal) + PUMP).state
    assert _relative(states["window"], states["origin"]) < 1e-12


@pytest.mark.medium
def test_two_plane_members_launch_the_same_state_in_either_mode():
    # One plane through the tilted plate, one through an untilted plate of the same
    # glass d cos(alpha) thick: both output planes lie d cos(alpha) downstream on
    # one path, so the launch takes both; their offset is the displacement.
    other = _through("window", tilt=0.0, thickness=D * math.cos(ALPHA))
    states = {}
    for mode in ("window", "origin"):
        signal = _through(mode)
        states[mode] = _realise(_plane(signal) + _plane(other)).state
        # Either order: the run's axis is the first member's path, the same path
        # here; the time origin is the first member's reference (Q2), so the two
        # orders differ by a phase linear in frequency, which the moduli drop.
        swapped = _realise(_plane(other) + _plane(signal)).state
        assert _relative(np.abs(states[mode]), np.abs(swapped)) < ROUNDING
        offset = _centroid(_realise(_plane(signal)).state) - _centroid(
            _realise(_plane(other)).state
        )
        assert offset == pytest.approx(_displacement(), rel=1e-5)
    assert _relative(states["window"], states["origin"]) < ROUNDING


def test_a_path_origin_offset_enters_as_a_translation():
    # A plane whose path origin lies 50 um along +x of the first member's enters
    # 50 um along +x, as does one holding the same shift: path and held add.
    moved = _signal(PlaneGeometry(0.0, origin=(5e-5, 0.0, 0.0)))
    held = _signal(PlaneGeometry(0.0, held=(5e-5, 0.0)))
    base = _signal()
    centre = _centroid(_realise(_plane(base)).state)
    for plane in (moved, held):
        state = _realise(_plane(base) + _plane(plane)).state
        single = state - _realise(_plane(base)).state
        assert _centroid(single) - centre == pytest.approx(5e-5, rel=1e-9)


def test_the_first_plane_member_sets_the_run_axis():
    # SEP 62 Q3 (item 7): the run's axis is the first plane member's path, so member
    # order matters when the path origins differ transversely. A and B lie on one
    # plane, B's path 60 um along +x of A's; the pump is placed on the run's axis.
    # A + B + pump puts the pump on A's path; B + A + pump on B's, 60 um along +x of
    # A's.
    offset = 60e-6
    a = _signal()
    b = _signal(PlaneGeometry(0.0, origin=(offset, 0.0, 0.0)))
    pump_from_a = []
    for first, second in ((a, b), (b, a)):
        planes = _plane(first) + _plane(second)
        pump = _realise(planes + PUMP).state - _realise(planes).state
        alone = _realise(_plane(first)).state
        member_a = alone if first is a else _realise(planes).state - alone
        pump_from_a.append(_centroid(pump) - _centroid(member_a))
    assert pump_from_a[0] == pytest.approx(0.0, abs=1e-12)
    assert pump_from_a[1] == pytest.approx(offset, rel=1e-9)


def test_the_identity_holds_the_held_shift_and_the_path():
    window, origin = _through("window"), _through("origin")
    first = _plane(window).members[0].plane
    second = _plane(origin).members[0].plane
    assert first is not None
    assert second is not None
    assert first.geometry["held"] == [0.0, 0.0]
    assert second.geometry["held"] == [pytest.approx(_displacement(), rel=1e-8), 0.0]
    assert first.geometry["origin"] == second.geometry["origin"]


def test_plane_members_on_other_axes_are_refused():
    turned = _signal(PlaneGeometry(0.0, normal=(0.0, 1.0, 0.0), x_axis=(1.0, 0, 0)))
    with pytest.raises(TranslationError, match="plane members share their axes"):
        _realise(_plane(_signal()) + _plane(turned))


def test_plane_members_on_other_planes_are_refused():
    ahead = _signal(PlaneGeometry(0.0, origin=(0.0, 0.0, 1e-6)))
    with pytest.raises(TranslationError, match="along the normal"):
        _realise(_plane(_signal()) + _plane(ahead))
    # Below the tolerance (1e-9 m) the planes are one, and the mismatch is reported.
    near = _signal(PlaneGeometry(0.0, origin=(0.0, 0.0, 1e-10)))
    launched = _realise(_plane(_signal()) + _plane(near))
    assert launched.axial_mismatch == pytest.approx(1e-10, rel=1e-6)
    assert _realise(_plane(_signal()) + PUMP).axial_mismatch == 0.0


def test_a_translation_into_the_window_edge_is_refused():
    far = _signal(PlaneGeometry(0.0, held=(1.0e-3, 0.0)))
    with pytest.raises(TranslationError, match="outer band"):
        _realise(_plane(far))


@pytest.mark.parametrize("held", [2.4e-3, 5.0e-3])
def test_a_translation_that_wraps_the_window_is_refused(held):
    # The line's period is 2.4 mm: a held shift of one period (or 5.0 mm, two periods
    # and 0.2 mm) would wrap the beam back inside, where the edge share sees nothing.
    with pytest.raises(TranslationError, match="would wrap it back in"):
        _realise(_plane(_signal(PlaneGeometry(0.0, held=(held, 0.0)))))


def test_plane_members_a_whole_number_of_windows_apart_are_refused():
    # Path origins 4.8 mm apart (two periods) would land the members on each other.
    far = _signal(PlaneGeometry(0.0, origin=(4.8e-3, 0.0, 0.0)))
    with pytest.raises(TranslationError, match="would wrap it back in"):
        _realise(_plane(_signal()) + _plane(far))


def test_a_delay_that_wraps_the_time_window_is_refused():
    # A free-space bypass of the tilted plate reaches the common output plane 1.9 ps
    # before the plate's output; re-referenced to the plate's time origin on a 1 ps
    # window (1.48 ps period) it would wrap to about -0.43 ps, inside the window.
    bypass = transport(_signal(), [FreeSpace(D * math.cos(ALPHA), AIR)])[0]
    plate = _through("window")
    assert bypass.reference.minus(plate.reference).delay == pytest.approx(
        -1.9e-12, rel=0.01
    )
    with pytest.raises(TranslationError, match=r"arrives at -1\.9"):
        _realise(_plane(plate) + _plane(bypass))


def test_uncalibrated_plane_members_are_not_combined():
    loose = _signal(reference=PlaneReference(calibrated=("phase",)))
    with pytest.raises(TranslationError, match="calibrated only in"):
        _realise(_plane(_signal()) + _plane(loose))
    # Alone, or beside an external member, a plane sets the run's time origin.
    _realise(_plane(loose) + PUMP)


def _lobes(
    positions: tuple[float, float],
    energies: tuple[float, float],
    *,
    geometry: PlaneGeometry,
    grid: FieldGrid = GRID,
    delays: tuple[float, float] = (0.0, 0.0),
    reference: PlaneReference | None = None,
) -> FieldPlane:
    """Two narrow lobes, at x `positions` (m) and times `delays` (s), on one plane."""
    planes = [
        FieldPlane.from_pulse(
            SpatialPulse(
                GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy, t0=delay),
                40e-6,
                jones=(1.0 + 0j, 0j),
                displacement=(x, 0.0),
            ),
            grid,
            geometry,
            space=SPACE,
            medium=AIR,
            reference=reference,
        )
        for x, energy, delay in zip(positions, energies, delays, strict=True)
    ]
    # The lobes do not overlap, so their energies add.
    return dataclasses.replace(
        planes[0], samples=np.asarray(planes[0].samples) + planes[1].samples
    )


def test_a_lobe_translated_across_the_window_edge_is_refused():
    # Two equal lobes at -0.8 and +0.8 mm, translated by +0.8 mm on a line of period
    # 2.4 mm: the centroid lands at +0.8 mm and the wrapped lobe at -0.8 mm, so the
    # centroid and the edge share both pass; half the energy has crossed the edge.
    plane = _lobes(
        (-0.8e-3, 0.8e-3), (1e-6, 1e-6), geometry=PlaneGeometry(0.0, held=(8e-4, 0))
    )
    with pytest.raises(TranslationError, match=r"carries 5\.0\d*e-01 .*wrap it back"):
        _realise(_plane(plane))


@pytest.mark.parametrize(("satellite", "refused"), [(1e-3, True), (1e-5, False)])
def test_a_weak_satellite_across_the_edge_is_judged_against_the_budget(
    satellite, refused
):
    # The main lobe on the axis moves to +0.5 mm, well inside; a satellite at
    # +1.0 mm moves to +1.5 mm and would wrap to -0.9 mm. Its share is judged
    # against max(1e-4, the share beyond the band before), here 1e-4.
    share = satellite / (1.0 + satellite)
    plane = _lobes(
        (0.0, 1.0e-3),
        (1e-6, satellite * 1e-6),
        geometry=PlaneGeometry(0.0, held=(5e-4, 0.0)),
    )
    if refused:
        with pytest.raises(TranslationError, match="wrap it back in") as caught:
            _realise(_plane(plane))
        # The share named is the satellite's, to its own tail inside the band.
        carried = float(str(caught.value).split("carries ")[1].split(" ")[0])
        assert carried == pytest.approx(share, rel=1e-3)
    else:
        _realise(_plane(plane))


@pytest.mark.parametrize("right", [0.01, 0.0])
def test_a_beam_leaving_the_edge_band_does_not_hide_one_that_wraps(right):
    # +0.48 mm on a period of 2.4 mm: a lobe with 2 % of the energy moves out of the
    # left edge band, and one with 1 % moves from +0.94 mm past the edge. The share
    # outside the usable window falls from 2 % to 1 %; the wrap alone is refused.
    # A pulse is not built at the window's edge, so each lobe is built where the
    # periodic move puts it, and moved back.
    held = PlaneGeometry(0.0, held=(4.8e-4, 0.0))
    plane = _lobes((-0.66e-3, 0.48e-3), (0.02e-6, 0.97e-6), geometry=held)
    samples = np.asarray(plane.samples)
    if right:
        samples = (
            samples
            + _lobes((-0.98e-3, 0.0), (right * 1e-6, 1e-15), geometry=held).samples
        )
    internal = spectrum_to_internal(samples, kind=GRID.kind)
    back = internal * _translation_factor(SPACE, (-4.8e-4, 0.0))[:, None, None]
    plane = dataclasses.replace(plane, samples=spectrum_to_optics(back, kind=GRID.kind))
    if right:
        with pytest.raises(TranslationError, match=r"past the window's edge"):
            _realise(_plane(plane))
    else:
        _realise(_plane(plane))


GRID_SHORT = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 0.9e-12)
"""A 0.9 ps window (collar from +-0.45 ps) with a period of 1.156 ps."""


def test_a_lobe_delayed_across_the_time_window_is_refused():
    # Two equal pulses at -0.38 and +0.38 ps, re-referenced by +0.38 ps: the power
    # centroid arrives at +0.38 ps, inside the window less its collar, and the late
    # pulse would wrap to -0.40 ps, inside it too, so the arrival and the collar
    # share both pass; half the power has crossed the window's end.
    first = FieldPlane.from_pulse(
        SpatialPulse(_pulse(), WAIST, jones=(1.0 + 0j, 0j)),
        GRID_SHORT,
        PlaneGeometry(0.0),
        space=SPACE,
        medium=AIR,
    )
    second = _lobes(
        (0.0, 0.0),
        (1e-6, 1e-6),
        geometry=PlaneGeometry(0.0),
        grid=GRID_SHORT,
        delays=(-0.38e-12, 0.38e-12),
        reference=PlaneReference(delay=0.38e-12),
    )
    launch = _plane(first) + _plane(second)
    refused = r"arrives at 3\.8\d*e-13 s .*carrying 5\.0\d*e-01"
    with pytest.raises(TranslationError, match=refused):
        crystal_launch_state(
            launch, GRID_SHORT, SPACE, BBO, ORIENTATION, frame=FRAME, thresholds=CONE
        )
    # Without the delay the same pair launches.
    crystal_launch_state(
        _plane(first) + _plane(dataclasses.replace(second, reference=PlaneReference())),
        GRID_SHORT,
        SPACE,
        BBO,
        ORIENTATION,
        frame=FRAME,
        thresholds=CONE,
    )
