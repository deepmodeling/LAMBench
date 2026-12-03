"""Score the GSCDB V30 modes using single-point energies at source geometries."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from lambench.tasks.calculator.molecule_vibration.common import (
    molecule_atoms,
    read_jsonl,
)

if TYPE_CHECKING:
    from lambench.models.ase_models import ASEModel

HARTREE_EV = 27.211386245988


def _frequency(energy_difference_hartree: float, step: float) -> float:
    # Follow the unit conversion and signed curvature convention in GSCDB's analysis.
    factor = 1 / (1.66053907e-27 / 9.10938370e-31 * (1 / 0.529177211) ** 2)
    wave_number = (
        math.sqrt(abs(energy_difference_hartree) / step**2 * factor) / 4.55633528e-6
    )
    return math.copysign(wave_number, energy_difference_hartree)


def _predict_energies(
    model: ASEModel, data: Path, required: set[str], type_map: list[str]
) -> dict[str, float]:
    calc = model.calc
    arrays = {}
    energies = {}
    for frame in read_jsonl(data / "frames.jsonl"):
        frame_id = frame["structure_id"]
        if frame_id not in required:
            continue
        if frame["pbc"] or any(frame["multipole_field"].values()):
            raise ValueError(
                f"Expected a nonperiodic, zero-field geometry for {frame_id}"
            )
        folder = data / frame["system"] / frame["set"]
        if folder not in arrays:
            arrays[folder] = [
                np.load(folder / filename, mmap_mode="r")
                for filename in ("coord.npy", "real_atom_types.npy", "charge_spin.npy")
            ]
        coordinates, types, state = (array[frame["row"]] for array in arrays[folder])
        charge, multiplicity = frame["charge"], frame["multiplicity"]
        if list(state.reshape(2)) != [charge, multiplicity]:
            raise ValueError(f"Inconsistent charge or multiplicity for {frame_id}")
        real = types >= 0
        atoms = molecule_atoms(
            model,
            calc,
            [type_map[index] for index in types[real]],
            coordinates.reshape(-1, 3)[real],
            charge,
            multiplicity,
        )
        energy = float(atoms.get_potential_energy())
        if not math.isfinite(energy):
            raise ValueError(f"Non-finite energy for {frame_id}")
        energies[frame_id] = energy
    if energies.keys() != required:
        raise ValueError("Incomplete GSCDB V30 geometries")
    return energies


def run_gscdb_v30(model: ASEModel, test_data: Path) -> dict:
    manifest = json.loads((test_data / "manifest.json").read_text())
    suites = json.loads((test_data / "suites.json").read_text())
    suite = next(suite for suite in suites if suite["id"] == "V30")
    rows = [
        row
        for row in read_jsonl(test_data / "observables.jsonl")
        if row["dataset"] == "V30"
    ]
    if (
        not rows
        or len({row["id"] for row in rows}) != len(rows)
        or len(rows) != suite["observables"]
    ):
        raise ValueError("Incomplete GSCDB V30 mode labels")
    structures = {term["structure_id"] for row in rows for term in row["stoichiometry"]}
    energies = _predict_energies(model, test_data, structures, manifest["type_map"])

    errors = []
    negative_curvature_modes = 0
    for row in rows:
        # Sum the nearly cancelling total energies before converting units.
        difference_hartree = (
            math.fsum(
                term["coefficient"] * energies[term["structure_id"]]
                for term in row["stoichiometry"]
            )
            / HARTREE_EV
        )
        prediction = _frequency(difference_hartree, row["finite_difference_step"])
        negative_curvature_modes += prediction < 0
        errors.append(abs(prediction - row["reference_value"]))

    return {
        "mae_cm1": math.fsum(errors) / len(errors),
        "rmse_cm1": math.sqrt(math.fsum(error**2 for error in errors) / len(errors)),
        "median_absolute_error_cm1": median(errors),
        "modes": len(errors),
        "frames": len(energies),
        "negative_curvature_modes": negative_curvature_modes,
    }
