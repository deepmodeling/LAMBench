"""Evaluate VIBFREQ spectra after relaxing the released molecular geometries."""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.optimize import BFGS

from lambench.tasks.calculator.molecule_vibration.common import (
    molecule_atoms,
    read_jsonl,
)

if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator

    from lambench.models.ase_models import ASEModel

logger = logging.getLogger(__name__)

# Convert sqrt(eV / Å² / amu) from angular frequency to cm⁻¹.
CM1_FACTOR = math.sqrt(1.602176634e-19 / (1e-20 * 1.66053906660e-27)) / (
    2 * math.pi * 29979245800
)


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
    start = previous = atoms.get_positions()
    with BFGS(atoms, logfile=None, maxstep=protocol["max_step_angstrom"]) as optimizer:
        for step in range(protocol["max_steps"] + 1):
            positions = atoms.get_positions()
            if (
                not np.isfinite(positions).all()
                or np.linalg.norm(positions - start) > 50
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
            if step < protocol["max_steps"]:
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


def _frequencies(atoms: Atoms, hessian: np.ndarray, linear: bool) -> np.ndarray:
    masses = atoms.get_masses()
    roots = np.sqrt(masses)
    centered = atoms.positions - atoms.get_center_of_mass()
    axes = np.eye(3)
    translations = [np.tile(axis, (len(atoms), 1)) for axis in axes]
    rotations = [np.cross(centered, axis) for axis in axes]
    rigid = [(mode * roots[:, None]).ravel() for mode in translations + rotations]
    u, singular, _ = np.linalg.svd(np.stack(rigid, axis=1), full_matrices=True)
    rank = 5 if linear else 6
    if linear and singular[-1] > max(singular[0], 1) * 1e-4:
        raise ValueError("linear_reference_became_bent")
    if singular[rank - 1] < singular[0] * 1e-7:
        raise ValueError("rigid_mode_rank_mismatch")

    basis = u[:, rank:]
    mass_weights = np.repeat(roots, 3)
    weighted = hessian / mass_weights[:, None] / mass_weights[None, :]
    eigenvalues = np.linalg.eigvalsh(basis.T @ weighted @ basis)
    return np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * CM1_FACTOR


def _molecule_frequencies(
    model: ASEModel, calc: Calculator, frame: dict, protocol: dict, bond_protocol: dict
) -> np.ndarray:
    atoms = molecule_atoms(
        model,
        calc,
        frame["symbols"],
        frame["positions"],
        frame["charge"],
        frame["multiplicity"],
        masses=frame["masses"],
    )
    radii = bond_protocol["radii_angstrom"]
    cutoff = bond_protocol["cutoff_multiplier"]
    initial_bonds = _bonds(atoms, radii, cutoff)
    if initial_bonds != sorted(tuple(sorted(pair)) for pair in frame["source_bonds"]):
        raise ValueError("starting_geometry_graph_mismatch")
    _relax(atoms, protocol)
    if _bonds(atoms, radii, cutoff) != initial_bonds:
        raise ValueError("optimized_connectivity_changed")
    for check in frame.get("conformer_checks", []):
        angle = atoms.get_dihedral(*check["indices"])
        error = (angle - check["target_degrees"] + 180) % 360 - 180
        if abs(error) > check["tolerance_degrees"]:
            raise ValueError("specified_conformer_changed")

    coarse, fine = [
        _frequencies(atoms, _finite_hessian(atoms, step), frame["linear"])
        for step in protocol["finite_difference_steps_angstrom"]
    ]
    if len(fine) != frame["expected_modes"]:
        raise ValueError("vibrational_mode_count_mismatch")
    tolerance = protocol["frequency_convergence_abs_cm1"] + protocol[
        "frequency_convergence_relative"
    ] * np.abs(fine)
    if (np.abs(coarse - fine) > tolerance).any():
        raise ValueError("finite_difference_not_converged")
    if fine.min() < protocol["imaginary_failure_below_cm1"]:
        raise ValueError("imaginary_vibrational_mode")
    return fine


def run_vibfreq(
    model: ASEModel, test_data: Path, experimental_scale: str = "raw"
) -> dict:
    manifest = json.loads((test_data / "manifest.json").read_text())
    if manifest["suite_id"] != "vibfreq" or manifest["readiness"] != "ready":
        raise ValueError(f"Invalid VIBFREQ release at {test_data}")
    protocol = manifest["protocol"]
    scaling = protocol["experimental_scaling"]
    if experimental_scale not in {"raw", "paper_uniform", "paper_regions"}:
        raise ValueError(f"Unknown VIBFREQ experimental scale: {experimental_scale}")

    labels = defaultdict(list)
    for row in read_jsonl(test_data / "observables.jsonl.gz"):
        labels[row["terms"][0][0]].append(row)
    frames = list(read_jsonl(test_data / "frames.jsonl.gz"))
    mode_ids = {row["id"] for rows in labels.values() for row in rows}
    if (
        len(frames) != manifest["structures"]
        or {frame["id"] for frame in frames} != labels.keys()
        or len(mode_ids) != sum(map(len, labels.values()))
        or len(mode_ids) != manifest["observations"]
        or not mode_ids
    ):
        raise ValueError("Incomplete VIBFREQ release coverage")

    calc = model.calc
    mode_errors = {}
    failures = {}
    for frame in frames:
        molecule_id = frame["id"]
        rows = labels[molecule_id]
        if sorted(row["harmonic_rank"] for row in rows) != list(
            range(frame["expected_modes"])
        ):
            raise ValueError(f"Incomplete VIBFREQ mode labels for {molecule_id}")
        try:
            frequencies = _molecule_frequencies(
                model, calc, frame, protocol, manifest["molecule_count_protocol"]
            )
        except (ValueError, RuntimeError) as exc:
            failures[molecule_id] = str(exc)
            logger.warning("VIBFREQ %s failed: %s", molecule_id, exc)
            continue
        for row in rows:
            harmonic = float(frequencies[row["harmonic_rank"]])
            factor = scaling[experimental_scale]
            if experimental_scale == "paper_regions":
                region = sum(
                    harmonic >= boundary
                    for boundary in scaling["region_boundaries_cm1"]
                )
                factor = factor[region]
            mode_errors[row["id"]] = {
                "harmonic": harmonic - row["reference"],
                "experimental": harmonic * factor - row["reference_experimental"],
            }

    return {
        "harmonic_mae_cm1": mean(
            abs(errors["harmonic"]) for errors in mode_errors.values()
        )
        if mode_errors
        else None,
        "experimental_mae_cm1": mean(
            abs(errors["experimental"]) for errors in mode_errors.values()
        )
        if mode_errors
        else None,
        "success_rate": len(mode_errors) / len(mode_ids),
        "successful_modes": len(mode_errors),
        "expected_modes": len(mode_ids),
        "successful_molecules": len(frames) - len(failures),
        "attempted_molecules": len(frames),
        "experimental_scale": experimental_scale,
        "mode_errors_cm1": mode_errors,
        "failures": failures,
    }
