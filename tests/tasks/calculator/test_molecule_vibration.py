import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write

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


def _run_task(name, data, model_data, mock_record_count, calculator):
    mock_record_count.return_value = 0
    model_data["model_metadata"]["use_separate_spin_charge"] = True
    [(task, model)] = gather_task_type([model_data], CalculatorTask, [name])
    task.test_data = data
    model.calc = calculator
    return model.evaluate(task)["metrics"]


def test_gscdb_uses_energy_difference_on_trajectory_frames(
    tmp_path, valid_model_data, mock_record_count
):
    write(
        tmp_path / "structures.traj",
        [
            Atoms(
                "H2",
                positions=[[0, 0, 0], [length, 0, 0]],
                info={"id": key, "charge": 0, "spin": 1},
            )
            for key, length in [("plus", 0.741), ("minus", 0.739), ("center", 0.74)]
        ],
    )
    reference = {
        "structures": 3,
        "observations": 1,
        "modes": [
            {
                "id": "mode",
                "finite_difference_step": 0.001,
                "reference_value": 1042.9416,
                "stoichiometry": [
                    {"structure_id": key, "coefficient": coef}
                    for key, coef in [("plus", 1), ("minus", 1), ("center", -2)]
                ],
            }
        ],
    }
    (tmp_path / "reference.json").write_text(json.dumps(reference))

    metrics = _run_task(
        "gscdb_v30", tmp_path, valid_model_data, mock_record_count, BondSpring()
    )

    assert metrics == pytest.approx(
        {"mae_cm1": 0, "rmse_cm1": 0, "median_absolute_error_cm1": 0}, abs=0.01
    )


@pytest.mark.parametrize(
    ("max_steps", "include_unstable", "success_rate"),
    [(100, False, 1.0), (100, True, 0.5), (0, True, 0.0)],
)
def test_vibfreq_requires_relaxation_and_a_stable_spectrum(
    tmp_path,
    valid_model_data,
    mock_record_count,
    caplog,
    max_steps,
    include_unstable,
    success_rate,
):
    molecules = [("stable", 1, 0.76)]
    if include_unstable:
        molecules.append(("unstable", 3, 0.74))
    reference = {
        "structures": len(molecules),
        "observations": len(molecules),
        "protocol": {
            "radii_angstrom": {"H": 0.31},
            "cutoff_multiplier": 1.25,
            "max_steps": max_steps,
            "max_step_angstrom": 0.04,
            "fmax_eV_angstrom": 1e-4,
            "frms_eV_angstrom": 1e-4,
            "displacement_max_angstrom": 1e-5,
            "displacement_rms_angstrom": 1e-5,
            "finite_difference_steps_angstrom": [0.005, 0.0025],
            "frequency_convergence_abs_cm1": 1,
            "frequency_convergence_relative": 0.001,
            "imaginary_failure_below_cm1": -10,
        },
    }
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    write(
        tmp_path / "structures.traj",
        [
            Atoms(
                "H2",
                positions=[[0, 0, 0], [length, 0, 0]],
                masses=[1, 2],
                info={
                    "id": key,
                    "charge": 0,
                    "spin": spin,
                    "linear": True,
                    "source_bonds": [[0, 1]],
                    "modes": [
                        {
                            "id": f"{key}/mode_1",
                            "reference": 1000,
                            "reference_experimental": 900,
                        }
                    ],
                },
            )
            for key, spin, length in molecules
        ],
    )

    calculator = BondSpring()
    calculator.implemented_properties = ["forces"]
    metrics = _run_task(
        "vibfreq", tmp_path, valid_model_data, mock_record_count, calculator
    )

    if include_unstable:
        assert "VIBFREQ unstable failed: imaginary_vibrational_mode" in caplog.text
    if max_steps == 0:
        assert "VIBFREQ stable failed: optimization_not_converged" in caplog.text

    if success_rate == 0:
        assert metrics == {
            "harmonic_mae_cm1": None,
            "experimental_mae_cm1": None,
            "success_rate": success_rate,
        }
        return

    # For a diatomic stretch, the only frequency is proportional to sqrt(k / reduced mass).
    harmonic = 521.4708 * np.sqrt(4 / (2 / 3))
    assert metrics == pytest.approx(
        {
            "harmonic_mae_cm1": harmonic - 1000,
            "experimental_mae_cm1": harmonic - 900,
            "success_rate": success_rate,
        },
        abs=0.01,
    )
