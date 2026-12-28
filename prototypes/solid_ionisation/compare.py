# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare saved filament runs: a table and a working plot. Written by Claude.

Statistics are taken at the saved planes only, so a peak between planes is missed.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("figure", type=Path)
parser.add_argument("runs", type=Path, nargs="+")
options = parser.parse_args()
figure, axes = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
print("run              z of max I  max I     max n      loss    end")
print("                 mm         TW/cm2    cm^-3      %       mm")
for path in options.runs:
    with h5py.File(path, "r") as file:
        z = file["z"][:] * 1e3
        get = {name: file["stats"][name][:] for name in file["stats"]}
    n = min(len(z), *(len(v) for v in get.values()))
    z = z[:n]
    intensity = get["peak_intensity"][:n] / 1e16
    density = get.get("electron_density", np.zeros(n))[:n] / 1e6
    loss = 100 * (1 - get["energy"][:n] / get["energy"][0])
    top = int(np.argmax(intensity))
    print(
        f"{path.stem:16s} {z[top]:6.2f}   {intensity[top]:7.1f}   "
        f"{density.max():9.2e}  {loss[-1]:6.2f}  {z[-1]:6.2f}"
    )
    axes[0].semilogy(z, intensity, label=path.stem)
    axes[1].semilogy(z, np.maximum(density, 1e14))
    axes[2].plot(z, loss)
    axes[3].semilogy(z, get["fwhm_r"][:n] * 1e6)
for axis, name in zip(
    axes,
    (
        "peak intensity (TW/cm²)",
        "peak density (cm⁻³)",
        "energy lost (%)",
        "beam FWHM (µm)",
    ),
    strict=True,
):
    axis.set(xlabel="z (mm)", title=name)
axes[0].legend(fontsize=7)
figure.savefig(options.figure, dpi=130)
