"""Run complete multipole-LES MD using DPA4C-LES/nvalchemiops GPU dynamics."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from deepmd_dpa4_les.nvalchemi import build_evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("structure", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--timestep-fs", type=float, default=0.25)
    parser.add_argument("--temperature-K", type=float, default=300.0)
    parser.add_argument("--ensemble", choices=["nve", "langevin", "nhc"], default="nve")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--friction-per-fs", type=float, default=0.01)
    parser.add_argument("--tdamp-fs", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--trajectory-interval", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    args = parser.parse_args()
    if args.steps < 1 or args.timestep_fs <= 0:
        parser.error("steps and timestep must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    atoms = read(args.structure, index=args.index)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=args.temperature_K, rng=np.random.default_rng(args.seed)
    )
    Stationary(atoms)
    evaluator = build_evaluator(str(args.checkpoint), atoms, device=args.device)
    from deepmd_dpa4_les.nvalchemi import Langevin, NoseHooverChainNVT, VelocityVerlet

    started = time.monotonic()

    def eta(md):
        return (
            (time.monotonic() - started)
            * max(args.steps - md.nsteps, 0)
            / max(md.nsteps, 1)
        )

    options = dict(
        timestep=args.timestep_fs * units.fs,
        logfile=str(args.output / "md.log"),
        loginterval=args.log_interval,
        trajectory=str(args.output / "md.traj"),
        traj_interval=args.trajectory_interval,
        trajectory_properties=("energy", "forces", "charges", "velocities"),
        checkpoint=str(args.output / "md_state.npz"),
        checkpoint_interval=args.checkpoint_interval,
        extra_columns={
            "ETA[s]": eta,
            "E_SR[eV]": lambda md: evaluator.results["energy_short_range"],
            "E_LES[eV]": lambda md: evaluator.results["energy_long_range"],
        },
    )
    if args.ensemble == "nve":
        dynamics = VelocityVerlet(evaluator, atoms, **options)
    elif args.ensemble == "langevin":
        dynamics = Langevin(
            evaluator,
            atoms,
            temperature_K=args.temperature_K,
            friction=args.friction_per_fs / units.fs,
            seed=args.seed,
            **options,
        )
    else:
        dynamics = NoseHooverChainNVT(
            evaluator,
            atoms,
            temperature_K=args.temperature_K,
            tdamp=args.tdamp_fs * units.fs,
            **options,
        )
    metadata = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "structure_sha256": hashlib.sha256(args.structure.read_bytes()).hexdigest(),
        "atoms": len(atoms),
        "gpu": torch.cuda.get_device_name(),
        "model": type(evaluator.model).__name__,
        "kernel": evaluator.long_range_energy.serialize(),
        "scope": "one whole-system uncompressed GPU graph, complete LES",
        "status": "running",
    }
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        dynamics.run(args.steps)
        dynamics.save_checkpoint()
        metadata.update(
            status="completed",
            elapsed_seconds=time.monotonic() - started,
            steps=dynamics.nsteps,
            ms_per_step=1000 * dynamics.seconds_per_step,
        )
    except Exception as error:
        metadata.update(status="failed", error=repr(error), steps=dynamics.nsteps)
        raise
    finally:
        dynamics.close()
        (args.output / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
