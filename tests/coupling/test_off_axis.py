# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Position-dependent elements act about the path axis, and warn of an off-axis beam.

SEP 62 Q3, the laboratory frame. A lens, an aperture, a mask and a tilt act at window
position ``centre - held``, so a plate's storage mode (``"window"`` or ``"origin"``)
changes nothing downstream of them; :func:`~solprop.coupling.transport` warns
(:class:`~solprop.exceptions.OffAxisWarning`) when one with no stated centre meets the
beam more than a tenth of its rms radius off the path axis. The plane, the plate and
the centroid are those of ``test_recentre``: a 100 um waist (rms radius 70.7 um, the
2D energy-weighted one) through 1 mm of BK7 tilted by 0.5 rad about y, which displaces
it by 185.76 um in x. Transverse wavenumbers are read from the stored (kernel)
spectrum, whose axis is ``k^(s) = -q``: a beam steered towards +x has a negative
stored mean.
"""

import dataclasses
import math
import re
import warnings

import numpy as np
import pytest
from tests.coupling.test_recentre import (
    AIR,
    LAMBDA,
    SPACE,
    _closed_form,
    _plane,
    _plate,
    _relative,
)

from solprop.coupling import (
    Alignment,
    Aperture,
    FieldPlane,
    FreeSpace,
    PlaneGeometry,
    Recentre,
    ThinLens,
    TransmissionMask,
    transport,
)
from solprop.exceptions import CouplingError, OffAxisWarning
from solprop.fourier import spectrum_to_internal
from solprop.grid import EnvelopeGrid, LineGrid, RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse

K0 = 2 * math.pi / LAMBDA
"""The carrier's wave number in air (index 1), rad/m."""


def _stored_mean_k(plane: FieldPlane) -> float:
    """Energy-weighted mean stored k_x (kernel axis, ``-q``), rad/m."""
    internal = spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    weight = np.sum(np.abs(internal) ** 2, axis=(1, 2))
    return float(weight @ np.tile(SPACE.k_x, SPACE.n_y) / weight.sum())


def _mask(x, y, omega):
    # A smooth amplitude mask off its own centre: the test's centre must matter.
    return np.exp(-((x - 50e-6) ** 2 + y**2) / (300e-6) ** 2)[:, None] * np.ones(
        omega.size
    )


# Each element resolved by the grid: the two storages agree to the screen's
# sampling error, rounding here (an unresolved edge or a tilt near the grid's band
# edge agrees only to its own aliasing; see the aperture case below).
ELEMENTS = {
    "lens": (ThinLens(0.1, model_error=0.5, warn_offset=False), 1e-11),
    "mask": (TransmissionMask(_mask, model_error=0.5, warn_offset=False), 1e-14),
    "tilt": (Alignment(tilt=(1e-3, 0.0), model_error=0.5), 1e-12),
}


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_the_storage_mode_changes_nothing_through_an_element(name):
    element, tolerance = ELEMENTS[name]
    plane = _plane(SPACE)
    outputs = [
        transport(plane, [_plate(mode), element, Recentre()])[0].samples
        for mode in ("window", "origin")
    ]
    assert _relative(outputs[0], outputs[1]) < tolerance


def test_an_aperture_agrees_to_its_edge_sampling():
    # A screen with an edge is sampled at other points in the two storages (the
    # displacement is not a whole number of nodes): a smooth (super-Gaussian) edge
    # agrees to 3e-7, the same sampling error a sub-node move of the beam would show.
    plane = _plane(SPACE)
    aperture = Aperture(
        150e-6, model_error=0.9, edge=4, kind="supergauss", centre=(_closed_form(), 0)
    )
    outputs = [
        transport(plane, [_plate(mode), aperture, Recentre()])[0].samples
        for mode in ("window", "origin")
    ]
    assert _relative(outputs[0], outputs[1]) < 1e-6


def test_a_lens_steers_a_beam_off_its_centre():
    # The lens phase -k (r - c)^2 / 2f steers a beam at a distance a from its centre
    # by -a/f: towards +x for a beam at the path axis and a lens at c = +x, so the
    # stored (kernel, -q) mean is -k c / f. A beam on the lens's centre is not
    # steered, whether it is held there or lies there in the window.
    c, f = 150e-6, 0.2
    plane = _plane(SPACE)
    out, _ = transport(plane, [ThinLens(f, model_error=0.5, centre=(c, 0.0))])
    assert _stored_mean_k(out) == pytest.approx(-K0 * c / f, rel=1e-12)
    held = _plane(SPACE, PlaneGeometry(0.0, held=(c, 0.0)))
    out, _ = transport(held, [ThinLens(f, model_error=0.5, centre=(c, 0.0))])
    assert abs(_stored_mean_k(out)) < 1e-12 * K0 * c / f
    # The plate's displacement through a lens on the axis: k Delta / f (1.459e4
    # rad/m at f = 0.1 m) in either storage, to the lateral colour (9e-6 relative);
    # about the window centre it was 0.12 rad/m under "origin".
    for mode in ("window", "origin"):
        out, _ = transport(
            plane, [_plate(mode), ThinLens(0.1, model_error=0.5, warn_offset=False)]
        )
        assert _stored_mean_k(out) == pytest.approx(K0 * _closed_form() / 0.1, rel=1e-3)


def _warnings(plane, elements) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OffAxisWarning)
        transport(plane, elements)
    return [str(one.message) for one in caught if one.category is OffAxisWarning]


@pytest.mark.parametrize("mode", ["window", "origin"])
def test_a_plate_before_a_lens_on_the_axis_warns_naming_the_plate(mode):
    lens = ThinLens(0.1, model_error=0.5)
    messages = _warnings(_plane(SPACE), [_plate(mode), lens])
    assert len(messages) == 1
    message = messages[0]
    assert message.startswith("ThinLens(f=0.1 m) (element 1) is centred on the optical")
    assert "LinearPlate(isotropic, d=0.001 m, tilt=0.5 rad, reflectionless) " in message
    assert "(element 0) displaced the beam by +185.8 µm in x" in message
    # 185.76 um against the rms radius: w / sqrt(2) = 70.71 um for the 100 um waist,
    # 70.72 um after the plate.
    assert "(2.63 of its rms radius, 70.72 µm)" in message
    assert "the lens will steer it by -1.858 mrad in x" in message
    assert "add Recentre() before the lens" in message
    assert 'displacement="recentre"' in message
    assert re.search(r"centre=\(0\.0001858, 0\) m", message)
    assert "warn_offset=False" in message


@pytest.mark.parametrize(
    "elements",
    [
        pytest.param(
            [Alignment(displacement=(185e-6, 0.0)), ThinLens(0.1, model_error=0.5)],
            id="deliberate move",
        ),
        pytest.param(
            [_plate("window"), Recentre(), ThinLens(0.1, model_error=0.5)],
            id="recentred",
        ),
        pytest.param(
            [_plate("recentre"), ThinLens(0.1, model_error=0.5)], id="plate recentres"
        ),
        pytest.param(
            [_plate("origin"), ThinLens(0.1, model_error=0.5, centre=(0.0, 0.0))],
            id="stated centre",
        ),
        pytest.param(
            [_plate("window"), ThinLens(0.1, model_error=0.5, warn_offset=False)],
            id="silenced",
        ),
    ],
)
def test_no_warning(elements):
    with warnings.catch_warnings():
        warnings.simplefilter("error", OffAxisWarning)
        transport(_plane(SPACE), elements)


def test_below_the_threshold_nothing_is_said():
    # A 0.01 rad tilt displaces the beam by 3.4 um, below a tenth of 70.7 um.
    plate = dataclasses.replace(_plate("window"), tilt=("y", 0.01))
    with warnings.catch_warnings():
        warnings.simplefilter("error", OffAxisWarning)
        transport(_plane(SPACE), [plate, ThinLens(0.1, model_error=0.5)])


def test_each_element_warns_once_per_call():
    lens = ThinLens(0.1, model_error=0.5)
    other = ThinLens(0.1, model_error=0.5)
    gap = FreeSpace(1e-3, AIR)
    assert len(_warnings(_plane(SPACE), [_plate("window"), lens, gap, lens])) == 1
    messages = _warnings(_plane(SPACE), [_plate("window"), lens, gap, other])
    assert len(messages) == 2
    assert "(element 3)" in messages[1]


def test_an_aperture_and_a_mask_warn_with_their_consequence():
    messages = _warnings(
        _plane(SPACE),
        [
            _plate("window"),
            Aperture(300e-6, model_error=0.5),
            TransmissionMask(_mask, model_error=0.5),
        ],
    )
    assert len(messages) == 2
    assert messages[0].startswith("Aperture(radius=0.0003 m) (element 1)")
    assert "the aperture will clip it off-centre" in messages[0]
    assert messages[1].startswith("TransmissionMask (element 2)")
    assert "the mask acts about the path axis" in messages[1]


def test_an_offset_from_the_plane_warns_without_a_cause():
    # The second trigger: nothing in the call moved the beam, but it arrives 150 um
    # off the axis, in the window or held.
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, (700e-9, 920e-9), 400e-15)
    pulse = GaussianPulse(wavelength=LAMBDA, fwhm=30e-15, energy=1e-6)
    beam = SpatialPulse(pulse, 100e-6, displacement=(150e-6, 0.0))
    shifted = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=SPACE, medium=AIR
    )
    held = _plane(SPACE, PlaneGeometry(0.0, held=(150e-6, 0.0)))
    for plane in (shifted, held):
        messages = _warnings(plane, [ThinLens(0.1, model_error=0.5)])
        assert len(messages) == 1
        assert "the beam's centroid is +150 µm in x off it" in messages[0]
        assert "from the plane's field" in messages[0]
        assert "LinearPlate" not in messages[0]
        assert "the lens will steer it by -1.5 mrad in x" in messages[0]


def test_centres_the_grid_cannot_hold_are_refused():
    line = _plane(LineGrid(800e-6, 64))
    with pytest.raises(CouplingError, match="uniform in y"):
        transport(line, [ThinLens(0.1, model_error=0.5, centre=(0.0, 1e-5))])
    # A line's x centre is admitted, and its held y (none) is ignored.
    transport(line, [ThinLens(0.1, model_error=0.5, centre=(1e-5, 0.0))])
    radial = _plane(RadialGrid(800e-6, 32))
    with pytest.raises(CouplingError, match="cylindrical symmetry"):
        transport(radial, [ThinLens(0.1, model_error=0.5, centre=(1e-5, 0.0))])
    off = _plane(RadialGrid(800e-6, 32), PlaneGeometry(0.0, held=(1e-5, 0.0)))
    with pytest.raises(CouplingError, match="holds a shift"):
        transport(off, [ThinLens(0.1, model_error=0.5)])
    with pytest.raises(CouplingError, match="holds a shift"):
        transport(off, [Aperture(1e-4, model_error=0.5)])


def test_sampled_mask_samples_need_the_window_on_the_axis():
    held = _plane(SPACE, PlaneGeometry(0.0, held=(1e-5, 0.0)))
    with pytest.raises(CouplingError, match="samples are the window's own"):
        transport(
            held,
            [
                TransmissionMask(
                    np.ones(SPACE.n_columns), model_error=0.5, warn_offset=False
                )
            ],
        )


def test_line_plane_lens_after_a_plate_agrees_between_storages():
    line = LineGrid(800e-6, 64)
    plane = _plane(line)
    lens = ThinLens(0.1, model_error=0.5, warn_offset=False)
    outputs = [
        transport(plane, [_plate(mode), lens, Recentre()])[0].samples
        for mode in ("window", "origin")
    ]
    assert _relative(outputs[0], outputs[1]) < 1e-11
