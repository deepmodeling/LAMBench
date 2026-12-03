from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator

    from lambench.models.ase_models import ASEModel


def read_jsonl(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def molecule_atoms(
    model: ASEModel,
    calc: Calculator,
    symbols: list[str],
    positions: list[list[float]] | np.ndarray,
    charge: int,
    multiplicity: int,
    masses: list[float] | None = None,
) -> Atoms:
    atoms = Atoms(symbols, positions=positions, masses=masses, pbc=False)
    atoms.info.update(charge=charge, spin=multiplicity)
    if model.model_family == "DP":
        if getattr(model.model_metadata, "use_separate_spin_charge", False):
            atoms.info["charge_spin"] = np.array([[charge, multiplicity]])
        elif calc.dp.get_dim_fparam() == 2:
            atoms.info["fparam"] = np.array([[charge, multiplicity]])
    # ASE's default cache check does not consider atoms.info.
    calc.reset()
    atoms.calc = calc
    return atoms
