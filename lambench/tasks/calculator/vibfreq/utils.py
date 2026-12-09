from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from lambench.models.ase_models import ASEModel


def attach_molecule_calculator(atoms: Atoms, model: ASEModel, calc: Calculator) -> None:
    if model.model_family == "DP":
        state = np.array([[atoms.info["charge"], atoms.info["spin"]]])
        if getattr(model.model_metadata, "use_separate_spin_charge", False):
            atoms.info["charge_spin"] = state
        elif calc.dp.get_dim_fparam() == 2:
            atoms.info["fparam"] = state
    # ASE's default cache check does not consider atoms.info.
    calc.reset()
    atoms.calc = calc
