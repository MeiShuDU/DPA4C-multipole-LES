"""Run three native CLI E/F steps on tiny synthetic periodic water frames."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# The synthetic CLI smoke is deliberately not one of the campaign inputs in
# ``examples/``: those reference the perchlorate dataset by absolute path and
# a 263,000-update budget, while this script writes its own six-atom water
# frames and runs three steps. Keeping the base inline avoids implying that a
# shipped example is meant to be edited in place.
SYNTHETIC_BASE = {
    "model": {
        "type": "dpa4_les",
        "type_map": ["O", "H"],
        "descriptor": {"type": "dpa4"},
        "fitting_net": {"type": "dpa4_ener", "precision": "float64", "seed": 1},
        "long_range": {
            "charge_net": {
                "neuron": [32, 16],
                "activation_function": "silu",
                "precision": "float64",
                "seed": 2,
            },
            "reciprocal": {"method": "ewald", "alpha": 0.4},
        },
    },
    "learning_rate": {
        "type": "exp",
        "start_lr": 0.001,
        "stop_lr": 1e-6,
        "decay_steps": 500,
    },
    "loss": {
        "type": "ener",
        "start_pref_e": 0.02,
        "limit_pref_e": 1.0,
        "start_pref_f": 1000.0,
        "limit_pref_f": 1.0,
    },
    "training": {
        "training_data": {"systems": ["data/train"], "batch_size": 1},
        "validation_data": {
            "systems": ["data/valid"],
            "batch_size": 1,
            "numb_btch": 1,
        },
        "numb_steps": 100000,
        "seed": 3,
        "disp_file": "lcurve.out",
        "disp_freq": 100,
        "save_freq": 1000,
        "save_ckpt": "model.ckpt",
        "enable_ema": True,
        "ema_decay": 0.999,
    },
}


def write_dataset(path, coordinates, reference, cell):
    path.mkdir(parents=True)
    (path / "type.raw").write_text("0 1 1 0 1 1\n")
    (path / "type_map.raw").write_text("O\nH\n")
    data = path / "set.000"
    data.mkdir()
    displacement = coordinates - reference
    np.save(data / "coord.npy", coordinates.reshape(len(coordinates), -1))
    np.save(data / "box.npy", np.tile(cell.reshape(1, 9), (len(coordinates), 1)))
    np.save(data / "energy.npy", 0.5 * (displacement**2).sum(axis=(1, 2)))
    np.save(data / "force.npy", -displacement.reshape(len(coordinates), -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel", choices=["ewald", "les"], default="ewald")
    parser.add_argument("--native-tensors", action="store_true")
    parser.add_argument(
        "--tensor-precision", choices=["float64", "float32"], default="float64"
    )
    parser.add_argument(
        "--alpha-representation",
        choices=["native", "explicit_l2", "equivariant_linear_l2", "mace_linear"],
        default="native",
    )
    parser.add_argument(
        "--dipole-representation",
        choices=["native", "equivariant_linear"],
        default="native",
    )
    args = parser.parse_args()
    if not args.native_tensors and (
        args.alpha_representation != "native" or args.dipole_representation != "native"
    ):
        parser.error("Tensor representations require --native-tensors")
    if args.native_tensors and args.kernel != "les":
        parser.error("--native-tensors requires --kernel les")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit(f"Use an empty smoke output directory: {output}")

    for key, value in {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "DP_INTRA_OP_PARALLELISM_THREADS": "2",
        "DP_INTER_OP_PARALLELISM_THREADS": "1",
    }.items():
        os.environ[key] = value

    config = json.loads(json.dumps(SYNTHETIC_BASE))
    config["model"]["descriptor"].update(
        {
            "sel": 20,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 2,
        }
    )
    config["model"]["long_range"]["charge_net"]["neuron"] = [8, 4]
    config["model"]["long_range"]["reciprocal"] = (
        {"method": "les", "dl": 2.0, "sigma": 1.0}
        if args.kernel == "les"
        else {"method": "ewald", "alpha": 0.4}
    )
    if args.kernel == "les":
        config["model"]["long_range"]["multipole_net"] = {
            "max_order": 2,
            "neuron": [8, 4],
            "seed": 17,
        }
    if args.native_tensors:
        config["model"]["long_range"].pop("multipole_net", None)
        config["model"]["long_range"]["tensor_fitting"] = {
            "dipole": {
                "neuron": [8, 4],
                "precision": args.tensor_precision,
                "seed": 17,
            },
            "polarizability": {
                "neuron": [8, 4],
                "precision": args.tensor_precision,
                "seed": 19,
                "fit_diag": False,
                "output_scale": 0.01,
            },
        }
    if args.dipole_representation == "equivariant_linear":
        dipole = config["model"]["long_range"]["tensor_fitting"]["dipole"]
        dipole.pop("neuron")
        dipole["representation"] = args.dipole_representation
    if args.alpha_representation != "native":
        config["model"]["descriptor"].update(lmax=2, mmax=2)
        polar = config["model"]["long_range"]["tensor_fitting"]["polarizability"]
        polar.pop("fit_diag")
        polar["representation"] = args.alpha_representation
        if args.alpha_representation != "explicit_l2":
            polar.pop("neuron")
    config["model"]["data_stat_nbatch"] = 2
    config["training"].update(
        {
            "numb_steps": 3,
            "disp_freq": 1,
            "save_freq": 1,
        }
    )
    config["learning_rate"]["decay_steps"] = 3
    config["loss"].update({"start_pref_f": 1.0, "limit_pref_f": 1.0})

    reference = np.array(
        [
            [1.1, 1.2, 1.3],
            [2.06, 1.2, 1.3],
            [0.86, 2.13, 1.3],
            [4.4, 4.1, 4.7],
            [5.36, 4.1, 4.7],
            [4.16, 5.03, 4.7],
        ],
        dtype=np.float64,
    )
    cell = np.array([[8.2, 0, 0], [0.3, 8.4, 0], [0.1, 0.2, 8.6]], dtype=np.float64)
    rng = np.random.default_rng(20261028)
    for split, count in (("train", 4), ("valid", 2)):
        coordinates = reference + rng.normal(0, 0.03, (count, 6, 3))
        path = output / "data" / split
        write_dataset(path, coordinates, reference, cell)
        key = "training_data" if split == "train" else "validation_data"
        config["training"][key]["systems"] = [str(path)]
    (output / "input.json").write_text(json.dumps(config, indent=2) + "\n")
    with (output / "train.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-m", "deepmd", "--pt-expt", "train", "input.json"],
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )

    import torch
    from deepmd.pt_expt.model import get_model
    from deepmd.pt_expt.train.wrapper import ModelWrapper

    checkpoint = torch.load(
        output / "model.ckpt.pt", weights_only=False, map_location="cpu"
    )
    state = checkpoint["model"]
    params = state["_extra_state"]["model_params"]
    model = get_model(params)
    wrapper = ModelWrapper(model, model_params=params)
    wrapper.load_state_dict(state, strict=True)
    assert wrapper.train_infos["step"] == 3
    wrapper.eval()
    coord = torch.tensor(reference[None], dtype=torch.float64)
    atype = torch.tensor([[0, 1, 1, 0, 1, 1]])
    prediction = model(coord, atype, box=torch.tensor(cell[None], dtype=torch.float64))
    for key in ("energy", "force", "virial", "charge"):
        assert torch.isfinite(prediction[key]).all(), key
    assert abs(prediction["charge"].sum().item()) < 1e-10
    if args.kernel == "les":
        for key in (
            ("dipole", "polarizability")
            if args.native_tensors
            else ("dipole", "quadrupole")
        ):
            assert torch.isfinite(prediction[key]).all(), key
            assert prediction[key].abs().max().item() > 0, key

    diagnostics = {}
    if args.native_tensors:
        from deepmd.pt_expt.model.model import BaseModel

        portable = BaseModel.deserialize(model.serialize()).eval()
        actual = portable(
            coord, atype, box=torch.tensor(cell[None], dtype=torch.float64)
        )
        for key in prediction:
            torch.testing.assert_close(actual[key], prediction[key])
        # Log every response head and each E/F gradient path on the trained model.
        for key in ("charge", "permanent_dipole", "induced_dipole", "polarizability"):
            diagnostics[key + "_max_abs"] = prediction[key].abs().max().item()
        eigenvalues = torch.linalg.eigvalsh(prediction["polarizability"].detach())
        diagnostics["alpha_eigenvalue_min"] = eigenvalues.min().item()
        diagnostics["alpha_eigenvalue_max"] = eigenvalues.max().item()
        diagnostics["isotropic_polarizability_volume_A3"] = prediction[
            "isotropic_polarizability_volume"
        ].item()
        diagnostics["portable_reload"] = True
        model.train()
        for loss_key in ("energy", "force"):
            model.zero_grad(set_to_none=True)
            out = model(coord, atype, box=torch.tensor(cell[None], dtype=torch.float64))
            out[loss_key].square().sum().backward()
            for name, head in (
                ("charge", model.charge_fitting),
                ("dipole", model.multipole_fitting),
                ("alpha", model.alpha_fitting),
                ("descriptor", model.atomic_model.descriptor),
            ):
                grads = [p.grad for p in head.parameters() if p.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads)
                magnitude = sum(g.abs().sum().item() for g in grads)
                assert magnitude > 0, (loss_key, name)
                diagnostics[f"{loss_key}_gradient_L1_{name}"] = magnitude
        model.eval()
        # Native EMA checkpoints must carry the extra fitting modules too.
        ema_checkpoint = torch.load(
            output / "model_ema.ckpt-3.pt", weights_only=False, map_location="cpu"
        )
        ema_params = ema_checkpoint["model"]["_extra_state"]["model_params"]
        ema_model = get_model(ema_params)
        ema_wrapper = ModelWrapper(ema_model, model_params=ema_params)
        ema_wrapper.load_state_dict(ema_checkpoint["model"], strict=True)
        ema_wrapper.eval()
        assert torch.isfinite(
            ema_model(coord, atype, box=torch.tensor(cell[None], dtype=torch.float64))[
                "force"
            ]
        ).all()
        diagnostics["ema_strict_reload"] = True

    from ase import Atoms

    from deepmd_dpa4_les.ase import LongRangeCalculator

    atoms = Atoms("OHHOHH", positions=reference, cell=cell, pbc=True)
    atoms.calc = LongRangeCalculator(str(output / "model.ckpt.pt"), device="cpu")
    np.testing.assert_allclose(
        atoms.get_potential_energy(),
        prediction["energy"].item(),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        atoms.get_forces(),
        prediction["force"].detach().numpy()[0],
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.isfinite(atoms.get_stress()).all()
    assert abs(atoms.get_charges().sum()) < 1e-10
    result = {
        "model_type": params["type"],
        "kernel": args.kernel,
        "native_tensors": args.native_tensors,
        "dipole_representation": args.dipole_representation
        if args.native_tensors
        else None,
        "alpha_representation": args.alpha_representation
        if args.native_tensors
        else None,
        "tensor_precision": args.tensor_precision if args.native_tensors else None,
        "step": wrapper.train_infos["step"],
        "strict_checkpoint_reload": True,
        "ase_checkpoint_reload": True,
        "energy_eV": prediction["energy"].item(),
        "energy_lr_eV": prediction["energy_long_range"].item(),
        "total_charge_e": prediction["charge"].sum().item(),
        "force_max_eV_per_A": prediction["force"].abs().max().item(),
        "note": "Synthetic labels and three steps test execution, not accuracy.",
        "native_tensor_diagnostics": diagnostics,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
