"""Evaluate VIBFREQ spectra after relaxing the released molecular geometries."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.io import read
from ase.optimize import BFGS

from lambench.tasks.calculator.vibfreq.utils import attach_molecule_calculator

if TYPE_CHECKING:
    from lambench.models.ase_models import ASEModel

logger = logging.getLogger(__name__)

EV_JOULES = 1.602176634e-19
SQUARE_ANGSTROM_M2 = 1e-20
AMU_KG = 1.66053906660e-27
LIGHT_SPEED_CM_PER_SECOND = 29_979_245_800

# Convert sqrt(eV / Å² / amu) from angular frequency to cm⁻¹.
CM1_FACTOR = math.sqrt(EV_JOULES / (SQUARE_ANGSTROM_M2 * AMU_KG)) / (
    2 * math.pi * LIGHT_SPEED_CM_PER_SECOND
)

GEOMETRY_DISPLACEMENT_NORM_LIMIT_ANGSTROM = 50.0
LINEARITY_TOLERANCE = 1e-4
LINEARITY_SCALE_FLOOR = 1.0
RIGID_MODE_RANK_TOLERANCE = 1e-7
FULL_TURN_DEGREES = 360
HALF_TURN_DEGREES = FULL_TURN_DEGREES / 2


def run_inference(model: ASEModel, test_data: Path) -> dict[str, float | None]:
    reference = json.loads((test_data / "reference.json").read_text())
    molecules = read(test_data / "structures.traj", index=":")
    expected_modes = reference["observations"]
    if (
        len(molecules) != reference["structures"]
        or len({atoms.info["id"] for atoms in molecules}) != len(molecules)
        or not expected_modes
        or sum(len(atoms.info["modes"]) for atoms in molecules) != expected_modes
        or any(atoms.pbc.any() for atoms in molecules)
    ):
        raise ValueError("Incomplete or invalid VIBFREQ release")

    calc = model.calc
    harmonic_errors = []
    experimental_errors = []
    for atoms in molecules:
        try:
            attach_molecule_calculator(atoms, model, calc)
            frequencies = _molecule_frequencies(atoms, reference["protocol"])
        except KeyError as exc:
            if not exc.args or exc.args[0] not in atoms.get_chemical_symbols():
                raise
            logger.warning(
                "VIBFREQ %s failed: unsupported element %s",
                atoms.info["id"],
                exc.args[0],
            )
            continue
        except (ValueError, RuntimeError) as exc:
            logger.warning("VIBFREQ %s failed: %s", atoms.info["id"], exc)
            continue
        for harmonic, mode in zip(
            frequencies.tolist(), atoms.info["modes"], strict=True
        ):
            harmonic_errors.append(abs(harmonic - mode["reference"]))
            experimental_errors.append(abs(harmonic - mode["reference_experimental"]))

    successful_modes = len(harmonic_errors)
    return {
        "harmonic_mae_cm1": mean(harmonic_errors) if successful_modes else None,
        "experimental_mae_cm1": mean(experimental_errors) if successful_modes else None,
        "success_rate": successful_modes / expected_modes,
    }


def _bonds(
    atoms: Atoms, radii: dict[str, float], cutoff: float
) -> list[tuple[int, int]]:
    distances = atoms.get_all_distances()
    symbols = atoms.get_chemical_symbols()
    return [
        (i, j)
        for i in range(len(atoms))
        for j in range(i + 1, len(atoms))
        if distances[i, j] <= cutoff * (radii[symbols[i]] + radii[symbols[j]])
    ]


def _relax(atoms: Atoms, protocol: dict) -> None:
    """Apply the VIBFREQ BFGS protocol with force and displacement thresholds."""
    start = previous = atoms.get_positions()
    max_steps = protocol["max_steps"]
    with BFGS(atoms, logfile=None, maxstep=protocol["max_step_angstrom"]) as optimizer:
        for step in range(max_steps + 1):
            positions = atoms.get_positions()
            if (
                not np.isfinite(positions).all()
                or np.linalg.norm(positions - start)
                > GEOMETRY_DISPLACEMENT_NORM_LIMIT_ANGSTROM
            ):
                raise ValueError("geometry_diverged")
            forces = atoms.get_forces()
            if not np.isfinite(forces).all():
                raise ValueError("nonfinite_forces")
            displacement = positions - previous
            if (
                np.linalg.norm(forces, axis=1).max() <= protocol["fmax_eV_angstrom"]
                and np.sqrt(np.mean(forces**2)) <= protocol["frms_eV_angstrom"]
                and np.abs(displacement).max() <= protocol["displacement_max_angstrom"]
                and np.sqrt(np.mean(displacement**2))
                <= protocol["displacement_rms_angstrom"]
            ):
                return
            if step < max_steps:
                previous = positions
                optimizer.step()
    raise ValueError("optimization_not_converged")


def _finite_hessian(atoms: Atoms, step: float) -> np.ndarray:
    start = atoms.get_positions()
    hessian = np.empty((start.size, start.size))
    displaced = atoms.positions.reshape(-1)
    try:
        for axis, center in enumerate(start.ravel()):
            displaced[axis] = center + step
            force_plus = atoms.get_forces().ravel()
            displaced[axis] = center - step
            force_minus = atoms.get_forces().ravel()
            displaced[axis] = center
            # Forces are the negative energy gradient. The derivative gives a column.
            hessian[:, axis] = (force_minus - force_plus) / (2 * step)
    finally:
        atoms.positions[:] = start
    if not np.isfinite(hessian).all():
        raise ValueError("invalid_Hessian")
    return (hessian + hessian.T) / 2


def _vibrational_spectra(
    atoms: Atoms, linear: bool, steps: list[float]
) -> list[np.ndarray]:
    """Use the same mass weighting and vibrational basis for both step sizes."""
    masses = atoms.get_masses()
    roots = np.sqrt(masses)
    centered = atoms.positions - atoms.get_center_of_mass()
    axes = np.eye(3)
    translations = [np.tile(axis, (len(atoms), 1)) for axis in axes]
    rotations = [np.cross(centered, axis) for axis in axes]
    rigid = [(mode * roots[:, None]).ravel() for mode in translations + rotations]
    vectors, singular, _ = np.linalg.svd(np.stack(rigid, axis=1), full_matrices=True)
    rank = 5 if linear else 6
    linearity_threshold = max(singular[0], LINEARITY_SCALE_FLOOR) * LINEARITY_TOLERANCE
    if linear and singular[-1] > linearity_threshold:
        raise ValueError("linear_reference_became_bent")
    if singular[rank - 1] < singular[0] * RIGID_MODE_RANK_TOLERANCE:
        raise ValueError("rigid_mode_rank_mismatch")

    basis = vectors[:, rank:]
    mass_weights = np.repeat(roots, 3)
    spectra = []
    for step in steps:
        hessian = _finite_hessian(atoms, step)
        weighted = hessian / mass_weights[:, None] / mass_weights[None, :]
        eigenvalues = np.linalg.eigvalsh(basis.T @ weighted @ basis)
        spectra.append(np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * CM1_FACTOR)
    return spectra


def _molecule_frequencies(atoms: Atoms, protocol: dict) -> np.ndarray:
    radii = protocol["radii_angstrom"]
    cutoff = protocol["cutoff_multiplier"]
    source_bonds = sorted(tuple(sorted(pair)) for pair in atoms.info["source_bonds"])
    if _bonds(atoms, radii, cutoff) != source_bonds:
        raise ValueError("starting_geometry_graph_mismatch")
    _relax(atoms, protocol)
    if _bonds(atoms, radii, cutoff) != source_bonds:
        raise ValueError("optimized_connectivity_changed")
    for check in atoms.info.get("conformer_checks", []):
        angle = atoms.get_dihedral(*check["indices"])
        difference = angle - check["target_degrees"]
        error = (difference + HALF_TURN_DEGREES) % FULL_TURN_DEGREES - HALF_TURN_DEGREES
        if abs(error) > check["tolerance_degrees"]:
            raise ValueError("specified_conformer_changed")

    coarse, fine = _vibrational_spectra(
        atoms, atoms.info["linear"], protocol["finite_difference_steps_angstrom"]
    )
    if len(fine) != len(atoms.info["modes"]):
        raise ValueError("vibrational_mode_count_mismatch")
    tolerance = protocol["frequency_convergence_abs_cm1"] + protocol[
        "frequency_convergence_relative"
    ] * np.abs(fine)
    if (np.abs(coarse - fine) > tolerance).any():
        raise ValueError("finite_difference_not_converged")
    if fine.min() < protocol["imaginary_failure_below_cm1"]:
        raise ValueError("imaginary_vibrational_mode")
    return fine
