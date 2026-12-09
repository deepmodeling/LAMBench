"""Score the GSCDB V30 modes using single-point energies at source geometries."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from ase.io import read

from lambench.tasks.calculator.vibfreq.utils import attach_molecule_calculator

if TYPE_CHECKING:
    from lambench.models.ase_models import ASEModel

HARTREE_EV = 27.211386245988

# Use the conversion constants from the GSCDB analysis.
AMU_KG = 1.66053907e-27
ELECTRON_MASS_KG = 9.10938370e-31
BOHR_ANGSTROM = 0.529177211
HARTREE_PER_WAVENUMBER = 4.55633528e-6
CURVATURE_UNIT_FACTOR = 1 / (AMU_KG / ELECTRON_MASS_KG * (1 / BOHR_ANGSTROM) ** 2)


def _frequency(energy_difference_hartree: float, step: float) -> float:
    curvature = abs(energy_difference_hartree) / step**2 * CURVATURE_UNIT_FACTOR
    wave_number = math.sqrt(curvature) / HARTREE_PER_WAVENUMBER
    return math.copysign(wave_number, energy_difference_hartree)


def run_inference(model: ASEModel, test_data: Path) -> dict[str, float]:
    reference = json.loads((test_data / "reference.json").read_text())
    modes = reference["modes"]
    if (
        not modes
        or len(modes) != reference["observations"]
        or len({mode["id"] for mode in modes}) != len(modes)
    ):
        raise ValueError("Incomplete GSCDB V30 mode labels")

    frames = read(test_data / "structures.traj", index=":")
    frame_ids = {atoms.info["id"] for atoms in frames}
    required = {
        term["structure_id"] for mode in modes for term in mode["stoichiometry"]
    }
    if (
        len(frames) != reference["structures"]
        or len(frame_ids) != len(frames)
        or frame_ids != required
    ):
        raise ValueError("Incomplete GSCDB V30 geometries")

    calc = model.calc
    energies = {}
    for atoms in frames:
        frame_id = atoms.info["id"]
        if atoms.pbc.any():
            raise ValueError(f"Expected a nonperiodic geometry for {frame_id}")
        attach_molecule_calculator(atoms, model, calc)
        energy = float(atoms.get_potential_energy())
        if not math.isfinite(energy):
            raise ValueError(f"Non-finite energy for {frame_id}")
        energies[frame_id] = energy

    errors = []
    for mode in modes:
        # Sum the nearly cancelling total energies before converting units.
        difference_hartree = (
            math.fsum(
                term["coefficient"] * energies[term["structure_id"]]
                for term in mode["stoichiometry"]
            )
            / HARTREE_EV
        )
        prediction = _frequency(difference_hartree, mode["finite_difference_step"])
        errors.append(abs(prediction - mode["reference_value"]))

    return {
        "mae_cm1": math.fsum(errors) / len(errors),
        "rmse_cm1": math.sqrt(math.fsum(error**2 for error in errors) / len(errors)),
        "median_absolute_error_cm1": median(errors),
    }
