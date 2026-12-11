# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests of the tiered orchestration of the RDW design space."""

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from solprop import physdata
from solprop.exceptions import MaterialRangeWarning, ToolsError
from solprop.tools.rdw_space import (
    DamageConstraint,
    FixedConstraint,
    NoConstraint,
    RdwSpace,
    SpaceInputs,
    WindowConstraint,
    novoa_pr425,
    ratios,
    solprop_half_shock,
    solve_rho,
    window_presets,
)
from solprop.tools.rdw_space import space as space_module
from solprop.tools.rdw_space.constants import gas_constants, pressure_table

WAVELENGTH_TARGET = 160e-9
WAVELENGTH_PUMP = 800e-9
FWHM = 10e-15
MAX_LENGTH = 5.0


def _zero_term(*, gamma, p_largest, omega_target, omega_pump):
    """No soliton term: the linear phase match of HiSol."""
    return np.zeros_like(gamma)


def _inputs(**changes) -> SpaceInputs:
    base = SpaceInputs(
        "He",
        WAVELENGTH_TARGET,
        WAVELENGTH_PUMP,
        FWHM,
        MAX_LENGTH,
        FixedConstraint(0.3),
        FixedConstraint(0.2),
    )
    return replace(base, **changes)


# ------------------------------------------------------------------ (a) tiers


def test_pinned_axes_rerun_only_the_tiers_that_depend_on_a_change():
    space = RdwSpace()
    first = space.compute(_inputs(), 24)
    assert first.computed_tiers == (1, 2, 3)
    axes = (first.a, first.energy)
    assert space.compute(_inputs(), 24, axes=axes).computed_tiers == ()
    tier3_changes = [
        {"max_length": 4.0},
        {"s_fiss": 2.0},
        {"s_sf": 4.0},
        {"output_constraint": DamageConstraint(800e-9, 2250.0)},
    ]
    for change in tier3_changes:
        assert space.compute(_inputs(**change), 24, axes=axes).computed_tiers == (3,)
    assert space.compute(_inputs(fwhm=12e-15), 24, axes=axes).computed_tiers == (2, 3)
    assert space.compute(_inputs(gas="Ar"), 24, axes=axes).computed_tiers == (1, 2, 3)


def test_auto_axes_move_with_max_length_and_rerun_tier_two():
    space = RdwSpace()
    space.compute(_inputs(), 24)
    again = space.compute(_inputs(), 24)
    assert again.computed_tiers == ()
    longer = space.compute(_inputs(max_length=8.0), 24)
    assert longer.computed_tiers == (2, 3)
    assert longer.a[-1] > again.a[-1]


# --------------------------------------------- (b) linear limit against HiSol


class _HiSolLinear:
    """HiSol's closed forms in the linear limit, written from GasConstants.

    Limits.jl and Design.jl (branch new-constraints); Delta and gamma are the
    ``rhoasq`` variants of HCF.jl.
    """

    def __init__(self, inputs: SpaceInputs, d_total: float) -> None:
        c = gas_constants("He", WAVELENGTH_TARGET, WAVELENGTH_PUMP)
        lam0 = WAVELENGTH_PUMP
        self.t0 = t0 = FWHM / (2.0 * math.acosh(math.sqrt(2.0)))  # τfwhm_to_T0
        self.rho_a2 = rho_a2 = c.dbeta_wg / c.dbeta_rho  # density_area_product
        self.delta = delta = abs(
            rho_a2 * c.g2 - c.w2
        )  # |HCF.Delta(gas, lambda0, rhoasq)|
        self.gamma = (
            2.0 * math.pi / lam0 * c.n2_0 * rho_a2 / c.aeff0
        )  # HCF.gamma, rhoasq form
        n_sf = math.sqrt(1.86225 * t0**2 * lam0 / (2 * c.aeff0 * inputs.s_sf * delta))
        n_ion = math.sqrt(
            2
            * math.pi
            * c.n2_0
            * rho_a2
            * c.isupp
            * t0**2
            / (lam0 * delta * inputs.s_ion)
        )
        self.n_max = min(n_sf, n_ion)  # Limits.Nmax
        log_ratio = math.log10(lam0 / WAVELENGTH_TARGET)
        self.n_min = 1.15 + (0.04 + 0.3 * log_ratio) * 299792458.0 * FWHM / lam0
        s_loss = inputs.s_fiss * inputs.s_loss  # boundaries() passes S_loss=S_fiss
        # Design.min_energy_loss: the loss ratio is 1 on a line of constant energy.
        self.e_loss = (
            c.alpha_bar**2
            * s_loss**2
            * t0**3
            * lam0
            * c.aeff0
            / (math.pi * c.n2_0 * rho_a2 * delta)
        )
        self.alpha_bar = c.alpha_bar
        self.aeff0 = c.aeff0
        self.n2_0 = c.n2_0
        self.inputs = inputs
        self.free = inputs.max_length - d_total

    def energy(self, order, a):
        """Solitons.N_to_energy, rhoasq form."""
        return 2 * self.t0 * order**2 * self.delta / (self.t0**2 * self.gamma) * a**2

    def max_radius(self, energy):
        """Design._solve_maximum_radius with fixed distances, in closed form."""
        # L_fiss = prefac a^3 / sqrt(P0) at constant density-area product.
        prefac = math.sqrt(
            self.t0**2
            * self.aeff0
            * WAVELENGTH_PUMP
            / (2 * math.pi * self.n2_0 * self.delta * self.rho_a2)
        )
        p0 = energy / (2 * self.t0)
        return (self.free * np.sqrt(p0) / (self.inputs.s_fiss * prefac)) ** (1 / 3)

    def corners(self):
        """Design.min_energy (loss) and Design.max_energy (length) corners."""
        a_min = (
            self.inputs.s_loss * self.t0**2 * self.alpha_bar / (self.n_max * self.delta)
        )
        # On the N_max line L_fiss = L_D / N = T0^2 a^2 / (|Delta| N).
        a_max = math.sqrt(
            self.free * self.delta * self.n_max / (self.inputs.s_fiss * self.t0**2)
        )
        return (
            a_min,
            self.energy(self.n_max, a_min),
            a_max,
            self.energy(self.n_max, a_max),
        )


def _assert_boundary(below, coord, boundary, spacing):
    """`below` holds exactly where coord < boundary, except within one grid cell."""
    far_below = coord < boundary - spacing
    far_above = coord > boundary + spacing
    assert np.all(below[far_below])
    assert not np.any(below[far_above])
    # The boundary crosses the grid: both sides are present.
    assert far_below.any() and far_above.any()


def test_linear_limit_contours_follow_hisol_closed_forms():
    inputs = _inputs()
    result = RdwSpace(term=_zero_term).compute(inputs, 96)
    hisol = _HiSolLinear(inputs, d_total=0.5)

    a_min, e_min, a_max, e_max = hisol.corners()
    np.testing.assert_allclose(
        [result.a[0], result.a[-1]], [0.9 * a_min, 1.3 * a_max], rtol=1e-9
    )
    np.testing.assert_allclose(
        [result.energy[0], result.energy[-1]], [0.1 * e_min, 1.1 * e_max], rtol=1e-9
    )

    a_grid, e_grid = np.meshgrid(result.a, result.energy)
    de = result.energy[1] - result.energy[0]
    da = result.a[1] - result.a[0]
    r = result.ratios
    assert result.solved.ok.all()
    _assert_boundary(r.nmin >= 1, e_grid, hisol.energy(hisol.n_min, a_grid), de)
    _assert_boundary(r.nmax < 1, e_grid, hisol.energy(hisol.n_max, a_grid), de)
    _assert_boundary(r.loss >= 1, e_grid, hisol.e_loss, de)
    _assert_boundary(r.fiss < 1, a_grid, hisol.max_radius(e_grid), da)


# --------------------------------------------------------- (c) point vs grid


def test_point_equals_grid_at_a_grid_point():
    inputs = _inputs(input_constraint=DamageConstraint(800e-9, 2250.0))
    space = RdwSpace()
    result = space.compute(inputs, 32)
    i, j = np.argwhere(result.ratios.allowed)[
        len(np.argwhere(result.ratios.allowed)) // 2
    ]
    raw = space.point(inputs, float(result.a[j]), float(result.energy[i]))
    assert raw["flags"] == []
    # Every number exists at an allowed point.
    point = {key: value for key, value in raw.items() if isinstance(value, float)}
    assert set(raw) - set(point) == {"flags", "allowed"}
    assert raw["allowed"] is True
    solved, r = result.solved, result.ratios
    exact = {
        "density": solved.rho[i, j],
        "n": solved.order[i, j],
        "beta2": solved.beta2[i, j],
        "dbeta_nl": solved.dbeta_nl[i, j],
    }
    for key, value in exact.items():
        np.testing.assert_allclose(point[key], value, rtol=1e-12, err_msg=key)
    np.testing.assert_allclose(point["n"] / point["n_max"], r.nmax[i, j], rtol=1e-12)
    np.testing.assert_allclose(point["n_min"] / point["n"], r.nmin[i, j], rtol=1e-12)
    np.testing.assert_allclose(
        point["hcf_length"] / (point["l_loss"] / inputs.s_loss),
        r.loss[i, j],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        point["hcf_length"] / result.flength[i, j], r.fiss[i, j], rtol=1e-12
    )
    np.testing.assert_allclose(
        point["d_in"] + point["d_out"], MAX_LENGTH - result.flength[i, j], rtol=1e-12
    )
    np.testing.assert_allclose(
        point["total_length"],
        point["hcf_length"] + point["d_in"] + point["d_out"],
        rtol=1e-12,
    )
    # The point's own ratios and available length are the grid's.
    for name in ("loss", "fiss", "nmin", "nmax"):
        np.testing.assert_allclose(
            point[f"ratio_{name}"], getattr(r, name)[i, j], rtol=1e-12, err_msg=name
        )
    np.testing.assert_allclose(
        point["available_length"], result.flength[i, j], rtol=1e-12
    )
    np.testing.assert_allclose(point["p0"], solved.p0[i, j], rtol=1e-12)
    np.testing.assert_allclose(point["gamma"], solved.gamma[i, j], rtol=1e-12)
    # Exact equation of state at the point against the table on the grid.
    np.testing.assert_allclose(point["pressure"], result.pressure[i, j], rtol=2e-4)
    assert point["mirror_beam_radius_in"] > 0
    assert WAVELENGTH_TARGET < point["zdw"] < WAVELENGTH_PUMP
    assert point["intensity"] < point["i_supp"]


def test_point_readout_keys():
    point = RdwSpace().point(_inputs(), 100e-6, 2e-4)
    expected = {
        "radius", "energy", "pressure", "density", "rho_a2", "dbeta_nl", "n",
        "n_min", "n_max", "l_fiss", "l_loss", "hcf_length", "d_in", "d_out",
        "total_length", "intensity", "i_crit", "i_supp", "zdw", "beta2", "flags",
        "available_length", "ratio_loss", "ratio_fiss", "ratio_nmin", "ratio_nmax",
        "allowed", "p0", "gamma",
    }  # fmt: skip
    assert set(point) == expected


def test_masked_point_reports_flags_and_no_numbers():
    space = RdwSpace()
    # A small core at high energy: the soliton term outgrows every anomalous density.
    point = space.point(_inputs(), 20e-6, 5e-3)
    assert point["flags"] == ["no_root"]
    for key in ("pressure", "density", "n", "n_max", "l_fiss", "hcf_length", "zdw"):
        assert point[key] is None, key
    assert point["allowed"] is False
    for key in ("ratio_loss", "ratio_fiss", "ratio_nmin", "ratio_nmax", "gamma"):
        assert point[key] is None, key


def test_a_point_with_no_length_left_is_not_allowed_and_says_why():
    preset = window_presets()["SiO2"]
    window = WindowConstraint(800e-9, preset.n2, elastic_limit=preset.elastic_limit)
    inputs = _inputs(input_constraint=window, output_constraint=window)
    point = RdwSpace().point(inputs, 250e-6, 1e-3)
    assert point["flags"] == []
    assert point["allowed"] is False
    assert point["available_length"] == 0.0
    assert point["ratio_fiss"] == math.inf
    assert float(point["total_length"]) > MAX_LENGTH  # pyright: ignore[reportArgumentType]


def test_a_target_no_density_phase_matches_is_refused_naming_it():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        with pytest.raises(ToolsError, match="no density of He") as raised:
            RdwSpace().compute(_inputs(wavelength_target=50e-9), 8)
    assert raised.value.parameter == "wavelength_target"


def test_a_gas_without_single_gas_data_is_refused_naming_it():
    with pytest.raises(ToolsError, match="choose a single gas") as raised:
        RdwSpace().compute(_inputs(gas="Air"), 8)
    assert raised.value.parameter == "gas"


def test_a_cached_tier_1_repeats_the_gas_data_warnings():
    space = RdwSpace()
    inputs = _inputs(gas="SF6", wavelength_target=200e-9)
    for _ in range(2):
        with pytest.warns(MaterialRangeWarning, match="SF6"):
            space.compute(inputs, 8)


def test_grid_pressure_matches_the_equation_of_state():
    result = RdwSpace().compute(_inputs(), 16)
    ok = result.solved.ok
    rho = result.solved.rho[ok]
    expected = [physdata.pressure("He", float(x)) for x in rho[::7]]
    np.testing.assert_allclose(result.pressure[ok][::7], expected, rtol=2e-4)
    assert np.all(np.isnan(result.pressure[~ok]))


def test_pressure_table_refuses_densities_outside_its_range():
    table = pressure_table("He", 1e26)
    with pytest.raises(ValueError, match="outside"):
        table(np.array([2e26]))
    assert np.isnan(table(np.array([np.nan, 1e25]))[0])


# ------------------------------------------------------ (d) empty region


def test_region_empty_when_constraints_exceed_max_length():
    # The two free-space ends alone (5.5 m) exceed the 5 m maximum length.
    inputs = _inputs(
        input_constraint=FixedConstraint(4.0), output_constraint=FixedConstraint(1.5)
    )
    result = RdwSpace().compute(inputs, 24)
    assert result.region_empty
    assert not result.ratios.allowed.any()
    assert np.all(result.flength == 0.0)


# ------------------------------------------------------ (e) the soliton term


def test_soliton_term_enters_only_the_density_solve(monkeypatch):
    seen = []

    def _recording(*args, **kwargs):
        seen.append(kwargs["term"])
        return solve_rho(*args, **kwargs)

    monkeypatch.setattr(space_module, "solve_rho", _recording)
    inputs = _inputs()
    default = RdwSpace().compute(inputs, 24)
    axes = (default.a, default.energy)
    novoa = RdwSpace(term=novoa_pr425).compute(inputs, 24, axes=axes)
    assert seen[-1] is novoa_pr425
    ok = default.solved.ok & novoa.solved.ok
    assert np.all(novoa.solved.rho[ok] >= default.solved.rho[ok])
    assert np.any(novoa.solved.rho[ok] != default.solved.rho[ok])
    # Everything downstream is the public pipeline on the novoa-solved grid.
    c = gas_constants("He", WAVELENGTH_TARGET, WAVELENGTH_PUMP)
    solved = solve_rho(c, novoa.a, novoa.energy, FWHM, term=novoa_pr425)
    expected = ratios(c, solved, novoa.a, FWHM, novoa.flength)
    for name in ("loss", "fiss", "nmin", "nmax", "allowed"):
        np.testing.assert_array_equal(
            getattr(novoa.ratios, name), getattr(expected, name)
        )


def test_the_fixed_minimum_order_reruns_only_tier_3_and_widens_the_region():
    # With 10 fs at 800 nm HiSol's N_min is 2.09, so the fixed 1.5 allows more.
    space = RdwSpace()
    hisol = space.compute(_inputs(), 24)
    pinned = (hisol.a, hisol.energy)
    hisol = space.compute(_inputs(), 24, axes=pinned)
    fixed = space.compute(_inputs(n_min_rule="fixed"), 24, axes=pinned)
    assert fixed.computed_tiers == (3,)
    np.testing.assert_allclose(fixed.ratios.nmin, 1.5 / fixed.solved.order)
    assert np.all(fixed.ratios.allowed[hisol.ratios.allowed])
    assert fixed.ratios.allowed.sum() > hisol.ratios.allowed.sum()
    point = space.point(_inputs(n_min_rule="fixed"), 100e-6, 1e-4)
    assert point["n_min"] == 1.5


def test_shock_term_density_lies_between_solprop_and_novoa():
    # For a target bluer than the pump the shock term is solprop's times
    # omega_target / omega_pump > 1 and half of novoa's, so its density is between.
    inputs = _inputs()
    default = RdwSpace().compute(inputs, 24)
    axes = (default.a, default.energy)
    shock = RdwSpace(term=solprop_half_shock).compute(inputs, 24, axes=axes)
    novoa = RdwSpace(term=novoa_pr425).compute(inputs, 24, axes=axes)
    ok = default.solved.ok & shock.solved.ok & novoa.solved.ok
    assert ok.any()
    assert np.all(shock.solved.rho[ok] >= default.solved.rho[ok])
    assert np.all(shock.solved.rho[ok] <= novoa.solved.rho[ok])
    assert np.any(shock.solved.rho[ok] > default.solved.rho[ok])


def test_auto_axes_widen_where_the_soliton_term_moves_the_region():
    inputs = _inputs()
    linear = RdwSpace(term=_zero_term).compute(inputs, 48)
    space = RdwSpace(term=novoa_pr425)
    novoa = space.compute(inputs, 48)
    assert space.compute(inputs, 48).computed_tiers == ()
    # novoa_pr425 lets the region reach past HiSol's linear top energy.
    assert novoa.energy[-1] > linear.energy[-1]
    allowed = novoa.ratios.allowed
    assert not allowed[-1].any() and not allowed[:, -1].any()


# ------------------------------------------------ axis fallbacks and EOS flag


def test_normal_dispersion_falls_back_to_default_axes(monkeypatch):
    real = space_module.gas_constants

    def _normal(*args, **kwargs):
        # Twenty times the gas dispersion puts the zero-dispersion density below the
        # linear phase-matching density: beta2 >= 0 at every radius.
        constants = real(*args, **kwargs)
        return replace(constants, g2=100.0 * constants.g2)

    monkeypatch.setattr(space_module, "gas_constants", _normal)
    result = RdwSpace().compute(_inputs(), 16)
    # HiSol aplot_energy_maxlength radii, and 1 uJ to 1 mJ.
    np.testing.assert_allclose([result.a[0], result.a[-1]], [10e-6, 350e-6])
    np.testing.assert_allclose([result.energy[0], result.energy[-1]], [1e-6, 1e-3])
    assert result.masks["normal_dispersion"].all()
    assert result.region_empty
    assert not result.eos_limited
    assert not result.ratios.allowed.any()


def test_eos_limited_flags_a_corner_scan_cut_by_the_equation_of_state():
    silica = window_presets()["SiO2"]
    window = WindowConstraint(800e-9, silica.n2, elastic_limit=silica.elastic_limit)
    space = RdwSpace()
    # A window fits: the scan's outcome is set far from the EOS limit (about 1.6 um).
    fitting = space.compute(_inputs(input_constraint=window), 16)
    assert not fitting.region_empty and not fitting.eos_limited
    # Nothing fits, and the smallest radii were never evaluated: flagged.
    crowded = _inputs(input_constraint=window, output_constraint=FixedConstraint(5.5))
    blocked = space.compute(crowded, 16)
    assert blocked.region_empty and blocked.eos_limited
    # Nothing fits without a window: every radius was evaluated, so not flagged.
    plain = space.compute(_inputs(output_constraint=FixedConstraint(5.5)), 16)
    assert plain.region_empty and not plain.eos_limited
    # Pinned axes never run the scan.
    pinned = space.compute(crowded, 16, axes=(fitting.a, fitting.energy))
    assert not pinned.eos_limited


# ------------------------------------------------------------- cache safety


def test_returned_arrays_are_read_only_and_pinned_axes_are_copied():
    space = RdwSpace()
    a = np.linspace(40e-6, 200e-6, 12)
    energy = np.linspace(20e-6, 800e-6, 10)
    first = space.compute(_inputs(), 0, axes=(a, energy))
    arrays = [first.a, first.energy, first.pressure, first.flength]
    arrays += [first.solved.rho, first.solved.order, first.ratios.allowed]
    arrays += list(first.masks.values())
    for array in arrays:
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
    with pytest.raises(TypeError):
        first.masks["no_root"] = np.zeros_like(first.masks["no_root"])  # pyright: ignore[reportIndexIssue]
    rho = first.solved.rho.copy()
    pinned = (a.copy(), energy.copy())
    a[:] = 1e-3  # the caller reuses its array
    np.testing.assert_array_equal(first.a, pinned[0])
    again = space.compute(_inputs(max_length=4.0), 0, axes=pinned)
    assert again.computed_tiers == (3,)
    np.testing.assert_array_equal(again.solved.rho, rho)


def test_auto_axes_cannot_be_corrupted_through_a_result():
    space = RdwSpace()
    first = space.compute(_inputs(), 16)
    with pytest.raises(ValueError, match="read-only"):
        first.a[:] = 1e-3
    assert space.compute(_inputs(), 16).computed_tiers == ()


def _window() -> WindowConstraint:
    silica = window_presets()["SiO2"]
    return WindowConstraint(800e-9, silica.n2, elastic_limit=silica.elastic_limit)


def test_axis_flags_are_part_of_the_tier_three_key():
    crowded = _inputs(
        input_constraint=_window(), output_constraint=FixedConstraint(5.5)
    )
    auto_first = RdwSpace()
    auto = auto_first.compute(crowded, 16)
    assert auto.eos_limited and auto.region_empty
    axes = (auto.a, auto.energy)
    pinned = auto_first.compute(crowded, 16, axes=axes)
    assert pinned.computed_tiers == (3,) and not pinned.eos_limited
    pinned_first = RdwSpace()
    assert not pinned_first.compute(crowded, 16, axes=axes).eos_limited
    again = pinned_first.compute(crowded, 16)
    assert again.computed_tiers == (3,) and again.eos_limited


def test_widening_is_cached_per_input_not_per_starting_axes():
    # At 60 km and 100 km the length-limited corner lies past the scan's 20 mm top,
    # so both start from the same axes, but the default term's region widens them
    # differently (absurd lengths, chosen only to share the starting axes).
    short, long = _inputs(max_length=6e4), _inputs(max_length=1e5)
    space = RdwSpace()
    space.compute(short, 24)
    shared = space.compute(long, 24)
    fresh = RdwSpace().compute(long, 24)
    np.testing.assert_array_equal(shared.a, fresh.a)
    np.testing.assert_array_equal(shared.energy, fresh.energy)
    assert shared.a[-1] != space.compute(short, 24).a[-1]


# ------------------------------------------------- beyond the equation of state

SMALL_CORES = np.linspace(3e-6, 40e-6, 12)
SMALL_CORE_ENERGIES = np.linspace(1e-7, 2e-5, 12)


@pytest.mark.parametrize("constraint", [NoConstraint(), _window()])
def test_densities_past_the_equation_of_state_are_masked_not_raised(constraint):
    inputs = _inputs(input_constraint=constraint, output_constraint=NoConstraint())
    axes = (SMALL_CORES, SMALL_CORE_ENERGIES)
    result = RdwSpace().compute(inputs, 0, axes=axes)
    beyond = result.masks["beyond_eos"]
    assert beyond[:, 0].any()
    assert not beyond[:, -1].any()
    assert np.all(np.isnan(result.pressure[beyond]))
    assert not result.ratios.allowed[beyond].any()
    assert np.all(np.isfinite(result.pressure[result.solved.ok & ~beyond]))


def test_point_past_the_equation_of_state_reports_the_flag_and_no_pressure():
    inputs = _inputs()
    result = RdwSpace().compute(inputs, 0, axes=(SMALL_CORES, SMALL_CORE_ENERGIES))
    row = int(np.flatnonzero(result.masks["beyond_eos"][:, 0])[0])
    point = RdwSpace().point(inputs, 3e-6, float(SMALL_CORE_ENERGIES[row]))
    assert point["flags"] == ["beyond_eos"]
    for key in ("pressure", "d_in", "d_out", "total_length", "zdw"):
        assert point[key] is None, key
    assert point["density"] is not None


def test_point_with_a_zdw_search_that_cannot_evaluate_returns_none():
    # A 1 m core: the dispersion is flat across the ZDW bracket and the root search
    # divides by zero (solprop.modes.base._refine_zero).
    out = RdwSpace().point(_inputs(), 1.0, 1e-4)
    assert out["zdw"] is None
    assert out["radius"] == 1.0
