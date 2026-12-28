# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduce a Galinis YAG run to what the paper plots (its Figs. 1, 3, 4).

Written by Claude. Saves, for every plane: intensity against time on the axis, largest
carrier density on the axis (recomputed there, as on_axis.py does), energy, beam width,
beam-integrated spectrum and the complex field spectrum on the axis; and the (r, t)
intensity near 3, 6 and 10 mm.
Give the run's own --avalanche, --mass, --scale, --tau and --no-drude.
"""

import argparse
import dataclasses
from pathlib import Path

import h5py
import numpy as np
from optmat.solid.ionisation import (
    DynamicalAvalanche,
    KeldyshRate,
    NoAvalanche,
    SimpleAvalanche,
    solid_ionisation,
)
from scipy.constants import c, e, epsilon_0, m_e

from solprop.nonlinear.solid_plasma import carrier_density
from solprop.output import HDF5Output
from solprop.processing import on_axis_power
from solprop.processing.beams import (
    _measured_plane,
    radial_intensity,
    radial_spectrum,
)
from solprop.spatial import on_axis_field
from solprop.translate.solid_plasma import solid_rate_table

AVALANCHES = {
    "none": NoAvalanche(),
    "simple": SimpleAvalanche(),
    "old": SimpleAvalanche(corrected=False),
    "dre": DynamicalAvalanche(),
}
parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("processed", type=Path)
parser.add_argument("--avalanche", choices=[*AVALANCHES, "off"], default="old")
parser.add_argument("--mass", type=float, default=1.0)
parser.add_argument("--scale", type=float, default=2.0)
parser.add_argument("--tau", type=float, default=0.1e-15)
parser.add_argument("--no-drude", action="store_true")
options = parser.parse_args()
INDEX = 1.8148
wavelength = 1055e-9
laws = None
if options.avalanche != "off":
    laws = dataclasses.replace(
        solid_ionisation("YAG", wavelength, avalanche=AVALANCHES[options.avalanche]),
        photoionisation=KeldyshRate(
            wavelength, 6.5 * e, options.mass * m_e, options.scale
        ),
        gap=6.5 * e,
        reduced_mass=options.mass * m_e,
        # 5.669/5.6 gives their printed cross-section; as in galinis_yag.py.
        drude_mass=(1e9 if options.no_drude else 5.669 / 5.6) * m_e,
        density=2.1e28,
        collision_time=options.tau,
        trapping_time=1e-12,
    )
    table = solid_rate_table(laws, (1e8, 5e10))

power, density, spectra, axial, maps = [], [], [], [], {}
with HDF5Output(options.run, readonly=True) as run:
    z = np.asarray(run["z"])
    energy = np.asarray(run["stats/energy"])
    width = np.asarray(run["stats/fwhm_r"])
    for plane in range(len(z)):
        t, flux = on_axis_power(run, plane=plane, oversampling=2)
        power.append(flux)
        if laws is not None:
            amplitude = np.sqrt(2 * np.maximum(flux, 0) / (INDEX * epsilon_0 * c))
            carriers = carrier_density(laws, amplitude, table(amplitude), t[1] - t[0])
            density.append(carriers.max())
        field, flux_plane = _measured_plane(run, plane, None)
        axial.append(on_axis_field(field, flux_plane)[0])
        r, wavelengths, spectrum = radial_spectrum(run, plane=plane)
        # Midpoint rings between the nodes: enough for a spectrum on a log scale.
        edges = np.concatenate([[0.0], (r[1:] + r[:-1]) / 2, [r[-1]]])
        spectra.append(np.pi * np.diff(edges**2) @ spectrum)
    for target in (3e-3, 6e-3, 10e-3):
        if z[-1] >= target * 0.999:
            plane = int(np.argmin(abs(z - target)))
            maps[f"map_{target * 1e3:.0f}mm"] = radial_intensity(run, plane=plane)

with h5py.File(options.processed, "x") as file:
    file.attrs["origin"] = f"galinis_process.py {vars(options)}"
    for name, values, unit in (
        ("z", z, "m"),
        ("t", t, "s"),
        ("on_axis_intensity", power, "W/m^2, (z, t)"),
        ("electron_density", density, "m^-3, largest in the pulse, on axis"),
        ("energy", energy, "J"),
        ("fwhm_r", width, "m, fluence FWHM diameter as solprop's statistic gives it"),
        ("wavelength", wavelengths, "m"),
        ("spectrum", spectra, "J/m, beam-integrated, (z, wavelength)"),
        ("omega", flux_plane.grid.omega, "rad/s, order of on_axis_field"),
        ("on_axis_field", axial, "V/m, solprop's internal exp(+iwt) FFT, (z, omega)"),
    ):
        file[name] = np.asarray(values)
        file[name].attrs["unit"] = unit
    for name, (r, t_map, values) in maps.items():
        file[f"{name}/r"], file[f"{name}/t"] = r, t_map
        file[f"{name}/intensity"] = values
        file[f"{name}/intensity"].attrs["unit"] = "W/m^2, (r, t)"
peak = np.array([p.max() for p in power]) / 1e16
print(
    options.run.stem, f"largest {peak.max():.1f} TW/cm2 at {z[peak.argmax()] * 1e3:.3f}"
)
if density:
    n = np.array(density) / 1e6
    print(f"  density {n.max():.2e} cm^-3 at {z[n.argmax()] * 1e3:.3f} mm")
    if n.max() > 1e16:
        i = int(np.argmax(n > 1e16))
        lo, hi = np.log10(np.maximum(n[i - 1], 1)), np.log10(n[i])
        cross = z[i - 1] + (z[i] - z[i - 1]) * (16 - lo) / (hi - lo)
        print(f"  passes 1e16 cm^-3 at {cross * 1e3:.3f} mm")
total = np.trapezoid(spectra[0], wavelengths)
print(f"  spectrum integrates to {total / energy[0]:.4f} of the energy at z = 0")
