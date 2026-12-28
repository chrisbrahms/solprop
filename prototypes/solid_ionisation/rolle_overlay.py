# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw our runs over panels (a) and (c) of Rolle 2014's Fig. 3. Written by Claude.

The published panels are the paper's own image, shown behind the curves; its axes were
calibrated on the frame and tick marks (good to about a pixel: 0.01 cm, 0.75 TW/cm^2).
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.image as image
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("published", type=Path, help="image of Fig. 3")
parser.add_argument("figure", type=Path)
parser.add_argument("runs", nargs="+", help="path=label, paths from on_axis.py")
options = parser.parse_args()
picture = image.imread(options.published)
left, right = 69, 350
figure, axes = plt.subplots(2, 1, figsize=(10, 9), layout="constrained")
axes[0].imshow(
    picture[42:150, left : right + 1], extent=(0, 2.5, 0, 80), aspect="auto", alpha=0.55
)
axes[1].imshow(
    picture[186:286, left : right + 1],
    extent=(0, 2.5, 15, 22),
    aspect="auto",
    alpha=0.55,
)
colours = ("tab:red", "tab:blue", "tab:green", "tab:orange")
for item, colour in zip(options.runs, colours, strict=False):
    path, label = item.split("=")
    with h5py.File(path, "r") as file:
        z = file["z"][:] * 100
        intensity = file["peak_intensity"][:] / 1e16
        density = np.log10(np.maximum(file["electron_density"][:] / 1e6, 1))
    n = min(map(len, (z, intensity, density)))
    axes[0].plot(z[:n], intensity[:n], colour, lw=1.3, label=label)
    axes[1].plot(z[:n], density[:n], colour, lw=1.3)
axes[0].set(xlim=(0.3, 1.05), ylim=(0, 80), ylabel="on-axis peak intensity (TW/cm²)")
axes[1].set(
    xlim=(0.3, 1.05),
    ylim=(15, 22),
    xlabel="z (cm)",
    ylabel="log₁₀ on-axis peak density (cm⁻³)",
)
axes[0].set_title(
    "Silica: this prototype (colour) over Rolle 2014 Fig. 3a,c (grey/black)"
)
axes[0].legend(loc="upper right")
figure.savefig(options.figure, dpi=130)
