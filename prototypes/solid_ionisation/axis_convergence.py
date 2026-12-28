# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Does a finer radial grid change the dynamics, or only the first sample's radius?

Written by Claude. Every run's field is synthesised exactly on the axis from its Hankel
spectrum, and the carrier density recomputed there, at planes the runs share. The runs
must have the Rolle parameters with the old avalanche and scale 2.
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
from optmat.solid.ionisation import KeldyshRate, SimpleAvalanche, solid_ionisation
from scipy.constants import c, e, epsilon_0, m_e

from solprop.nonlinear.solid_plasma import carrier_density
from solprop.output import HDF5Output
from solprop.processing import on_axis_power
from solprop.translate.solid_plasma import solid_rate_table

parser = argparse.ArgumentParser()
parser.add_argument("runs", type=Path, nargs="+")
parser.add_argument("--planes", type=float, nargs="+", help="mm")
options = parser.parse_args()
laws = dataclasses.replace(
    solid_ionisation(
        "SiO2", 800e-9, avalanche=SimpleAvalanche(corrected=False, saturates=False)
    ),
    photoionisation=KeldyshRate(800e-9, 9 * e, 0.64 * m_e, 2.0),
    reduced_mass=0.64 * m_e,
    density=2.1e28,
    collision_time=20e-15,
)
table = solid_rate_table(laws, (1e8, 5e10))
print(
    "  z mm  run              I node  I axis    n node    n axis  FWHMr um  fs    loss %"
)
for z in options.planes:
    for path in options.runs:
        with HDF5Output(path, readonly=True) as run:
            planes = np.asarray(run["z"]) * 1e3
            i = int(np.argmin(abs(planes - z)))
            if abs(planes[i] - z) > 1e-4:
                continue
            t, flux = on_axis_power(run, plane=i, oversampling=4)
            row = {k: np.asarray(run["stats/" + k]) for k in
                   ("peak_intensity", "electron_density", "fwhm_r", "energy")}  # fmt: skip
        amplitude = np.sqrt(2 * np.maximum(flux, 0) / (1.4537 * epsilon_0 * c))
        density = carrier_density(laws, amplitude, table(amplitude), t[1] - t[0]).max()
        above = np.flatnonzero(flux > flux.max() / 2)
        print(
            f"{z:6.3f}  {path.stem:15s}{row['peak_intensity'][i] / 1e16:7.1f}"
            f"{flux.max() / 1e16:8.1f}{row['electron_density'][i] / 1e6:11.2e}"
            f"{density / 1e6:10.2e}{row['fwhm_r'][i] * 1e6:8.2f}"
            f"{(above[-1] - above[0]) * (t[1] - t[0]) * 1e15:7.1f}"
            f"{100 * (1 - row['energy'][i] / row['energy'][0]):8.3f}"
        )
