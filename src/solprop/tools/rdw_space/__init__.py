# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Design space of resonant dispersive wave emission in a gas-filled capillary."""

from solprop.tools.rdw_space.constraints import (
    Constraint,
    DamageConstraint,
    FixedConstraint,
    NoConstraint,
    WindowConstraint,
    WindowPreset,
    details,
    distance,
    window_materials,
    window_presets,
)
from solprop.tools.rdw_space.limits import (
    N_MIN_FIXED,
    N_MIN_RULES,
    NMinRule,
    Ratios,
    fission_length,
    loss_length,
    n_max,
    n_min,
    n_min_by_rule,
    ratios,
)
from solprop.tools.rdw_space.soliton_term import (
    DEFAULT_SOLITON_TERM,
    SolitonTerm,
    largest_constituent_power,
    novoa_pr425,
    solprop_half,
    solprop_half_shock,
)
from solprop.tools.rdw_space.solve import Solved, solve_rho
from solprop.tools.rdw_space.space import RdwSpace, SpaceInputs, SpaceResult

__all__ = [
    "DEFAULT_SOLITON_TERM",
    "N_MIN_FIXED",
    "N_MIN_RULES",
    "Constraint",
    "DamageConstraint",
    "FixedConstraint",
    "NMinRule",
    "NoConstraint",
    "Ratios",
    "RdwSpace",
    "SolitonTerm",
    "Solved",
    "SpaceInputs",
    "SpaceResult",
    "WindowConstraint",
    "WindowPreset",
    "details",
    "distance",
    "fission_length",
    "largest_constituent_power",
    "loss_length",
    "n_max",
    "n_min",
    "n_min_by_rule",
    "novoa_pr425",
    "ratios",
    "solprop_half",
    "solprop_half_shock",
    "solve_rho",
    "window_materials",
    "window_presets",
]
