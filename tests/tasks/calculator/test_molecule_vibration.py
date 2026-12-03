import gzip
import json

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes

from lambench.tasks import CalculatorTask
from lambench.workflow.entrypoint import gather_task_type


class BondSpring(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        assert not atoms.pbc.any()
        assert len(atoms) == 2
        charge, multiplicity = atoms.info["charge_spin"][0]
        assert charge == 0
        stiffness = -4 if multiplicity == 3 else 4
        direction = atoms.positions[1] - atoms.positions[0]
        length = np.linalg.norm(direction)
        force = stiffness * (length - 0.74) * direction / length
        self.results = {
            "energy": 0.5 * stiffness * (length - 0.74) ** 2,
            "forces": np.array([force, -force]),
        }


def _run_task(name, data, model_data, mock_record_count):
    mock_record_count.return_value = 0
    model_data["model_metadata"]["use_separate_spin_charge"] = True
    [(task, model)] = gather_task_type([model_data], CalculatorTask, [name])
    assert model.model_domain == "molecules"
    task.test_data = data
    model.calc = BondSpring()
    return model.evaluate(task)["metrics"]


def _write_jsonl(path, records):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def test_gscdb_uses_energy_difference_and_unpads_frames(
    tmp_path, valid_model_data, mock_record_count
):
    data = tmp_path
    folder = data / "system" / "set.000"
    folder.mkdir(parents=True)
    (data / "manifest.json").write_text('{"type_map": ["H"]}')
    (data / "suites.json").write_text('[{"id": "V30", "observables": 1}]')
    np.save(
        folder / "coord.npy",
        [[[0, 0, 0], [length, 0, 0], [0, 0, 0]] for length in (0.741, 0.739, 0.74)],
    )
    np.save(folder / "real_atom_types.npy", [[0, 0, -1]] * 3)
    np.save(folder / "charge_spin.npy", [[0, 1]] * 3)
    _write_jsonl(
        data / "frames.jsonl",
        [
            {
                "structure_id": key,
                "system": "system",
                "set": "set.000",
                "row": index,
                "charge": 0,
                "multiplicity": 1,
                "pbc": False,
                "multipole_field": {},
            }
            for index, key in enumerate(["plus", "minus", "center"])
        ],
    )
    _write_jsonl(
        data / "observables.jsonl",
        [
            {
                "id": "mode",
                "dataset": "V30",
                "finite_difference_step": 0.001,
                "reference_value": 1042.9416,
                "stoichiometry": [
                    {"structure_id": key, "coefficient": coef}
                    for key, coef in [("plus", 1), ("minus", 1), ("center", -2)]
                ],
            }
        ],
    )

    metrics = _run_task("gscdb_v30", data, valid_model_data, mock_record_count)

    assert metrics["modes"] == 1
    assert metrics["frames"] == 3
    assert metrics["mae_cm1"] == pytest.approx(0, abs=0.01)


def test_vibfreq_projects_rigid_modes_and_records_failed_spectrum(
    tmp_path, valid_model_data, mock_record_count
):
    manifest = {
        "suite_id": "vibfreq",
        "readiness": "ready",
        "structures": 2,
        "observations": 2,
        "molecule_count_protocol": {
            "radii_angstrom": {"H": 0.31},
            "cutoff_multiplier": 1.25,
        },
        "protocol": {
            "max_steps": 100,
            "max_step_angstrom": 0.04,
            "fmax_eV_angstrom": 1e-4,
            "frms_eV_angstrom": 1e-4,
            "displacement_max_angstrom": 1e-5,
            "displacement_rms_angstrom": 1e-5,
            "finite_difference_steps_angstrom": [0.005, 0.0025],
            "frequency_convergence_abs_cm1": 1,
            "frequency_convergence_relative": 0.001,
            "imaginary_failure_below_cm1": -10,
            "experimental_scaling": {"raw": 1},
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _write_jsonl(
        tmp_path / "frames.jsonl.gz",
        [
            {
                "id": key,
                "symbols": ["H", "H"],
                "positions": [[0, 0, 0], [length, 0, 0]],
                "charge": 0,
                "multiplicity": spin,
                "masses": [1, 2],
                "linear": True,
                "source_bonds": [[0, 1]],
                "expected_modes": 1,
            }
            for key, spin, length in [("stable", 1, 0.76), ("unstable", 3, 0.74)]
        ],
    )
    _write_jsonl(
        tmp_path / "observables.jsonl.gz",
        [
            {
                "id": f"{key}/mode_1",
                "terms": [[key, 1]],
                "harmonic_rank": 0,
                "reference": 1000,
                "reference_experimental": 900,
            }
            for key in ("stable", "unstable")
        ],
    )

    metrics = _run_task("vibfreq", tmp_path, valid_model_data, mock_record_count)

    # For a diatomic stretch, the only frequency is proportional to sqrt(k / reduced mass).
    harmonic = 521.4708 * np.sqrt(4 / (2 / 3))
    assert metrics["harmonic_mae_cm1"] == pytest.approx(harmonic - 1000, abs=0.01)
    assert metrics["experimental_mae_cm1"] == pytest.approx(harmonic - 900, abs=0.01)
    assert metrics["success_rate"] == 0.5
    assert metrics["mode_errors_cm1"].keys() == {"stable/mode_1"}
    assert metrics["failures"] == {"unstable": "imaginary_vibrational_mode"}
