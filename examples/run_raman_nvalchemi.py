"""Fixed-density paper-protocol Raman MD with full-rate alpha and restart state."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import signal
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.io import read, write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from deepmd_dpa4_les.nvalchemi import build_evaluator
from deepmd_dpa4_les.raman import RamanRecorder


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def utc():
    return datetime.now(UTC).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--equilibration-steps", type=int, default=80000)
    parser.add_argument("--production-steps", type=int, default=400000)
    parser.add_argument("--dt-fs", type=float, default=0.25)
    parser.add_argument("--temperature-K", type=float, default=300.0)
    parser.add_argument("--tdamp-fs", type=float, default=10.0)
    parser.add_argument("--epsilon-infty", type=float, default=1.78)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--relax-steps", type=int, default=2000)
    parser.add_argument("--relax-fmax", type=float, default=0.03)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--trajectory-every", type=int, default=100)
    parser.add_argument("--atomic-alpha-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--flush-every", type=int, default=100)
    parser.add_argument("--max-temperature-K", type=float, default=1500.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.production_steps,
            args.dt_fs,
            args.log_every,
            args.trajectory_every,
            args.checkpoint_every,
            args.flush_every,
        )
        <= 0
        or args.equilibration_steps < 0
    ):
        parser.error("invalid positive schedule or interval")
    if args.checkpoint_every % args.flush_every:
        parser.error("checkpoint interval must be divisible by alpha flush interval")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(
        force=True,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log")],
    )
    manifest_path = output / "manifest.json"
    cfg = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "resume"
    }
    if args.resume:
        manifest = json.loads(manifest_path.read_text())
        if cfg != manifest["arguments"]:
            raise ValueError("resume arguments differ from recorded MD protocol")
        if sha256(args.checkpoint) != manifest["checkpoint_sha256"]:
            raise ValueError("model weights changed since the original MD launch")
        logging.info("Resuming run: previous phase=%s", manifest.get("phase"))
    else:
        if manifest_path.exists():
            raise FileExistsError("existing run requires --resume")
        source = Path(__file__).resolve().parents[1] / "deepmd_dpa4_les"
        manifest = dict(
            schema="nvalchemi-raman-water-1",
            status="initializing",
            phase="setup",
            created_utc=utc(),
            arguments=cfg,
            checkpoint_sha256=sha256(args.checkpoint),
            initial_sha256=sha256(args.initial),
            alpha_supervision=False,
            source_sha256={p.name: sha256(p) for p in source.glob("*.py")},
            script_sha256=sha256(__file__),
            gpu=torch.cuda.get_device_name(),
            completed_phases=[],
            production_steps=args.production_steps,
            equilibration_steps=args.equilibration_steps,
            timestep_fs=args.dt_fs,
            temperature_K=args.temperature_K,
            thermostat="nvalchemi NoseHooverChainNVT, tchain=3",
            density="fixed at initial cell; source scaled to experimental density",
            alpha_sampling_interval_fs=args.dt_fs,
            alpha_sample_step_zero=False,
        )
        atomic_json(manifest_path, manifest)
    interrupted = {"signal": None, "md": None}

    def stop(signum, frame):
        interrupted["signal"] = signum
        if interrupted["md"] is not None:
            interrupted["md"].stop()
        logging.warning(
            "Signal %d: stop at next complete timestep and checkpoint", signum
        )

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    atoms = read(args.initial)
    manifest.update(
        atoms=len(atoms),
        molecules=len(atoms) // 3,
        density_g_cm3=atoms.get_masses().sum() * 1.66053906660 / atoms.get_volume(),
        cell_A=atoms.cell.array.tolist(),
        volume_A3=atoms.get_volume(),
    )
    evaluator = build_evaluator(str(args.checkpoint), atoms, device=args.device)
    from deepmd_dpa4_les.nvalchemi import FIRE, NoseHooverChainNVT

    manifest.update(
        model_class=type(evaluator.model).__name__,
        les_kernel=evaluator.long_range_energy.serialize(),
    )
    try:
        if "relaxation" not in manifest["completed_phases"]:
            manifest.update(status="running", phase="relaxation", updated_utc=utc())
            atomic_json(manifest_path, manifest)
            logging.info(
                "Starting fixed-cell relaxation: atoms=%d density=%.6f fmax=%.3f",
                len(atoms),
                manifest["density_g_cm3"],
                args.relax_fmax,
            )
            if args.relax_steps:
                relax = FIRE(
                    evaluator,
                    atoms,
                    logfile=str(output / "relaxation.log"),
                    loginterval=10,
                    maxstep=0.03,
                    trajectory=str(output / "relaxation.traj"),
                )
                converged = relax.run(fmax=args.relax_fmax, steps=args.relax_steps)
                if not converged:
                    raise RuntimeError("initial positional relaxation did not converge")
            MaxwellBoltzmannDistribution(
                atoms,
                temperature_K=args.temperature_K,
                rng=np.random.default_rng(args.seed),
            )
            Stationary(atoms)
            write(output / "relaxed_initial.extxyz", atoms)
            manifest["completed_phases"].append("relaxation")
            manifest["relaxation_finished_utc"] = utc()
            atomic_json(manifest_path, manifest)
        else:
            atoms = read(output / "relaxed_initial.extxyz")
        for phase, target in [
            ("equilibration", args.equilibration_steps),
            ("production", args.production_steps),
        ]:
            if phase in manifest["completed_phases"]:
                if phase == "equilibration":
                    atoms = read(output / "equilibrated.extxyz")
                continue
            if interrupted["signal"]:
                break
            phase_dir = output / phase
            phase_dir.mkdir(exist_ok=True)
            checkpoint = phase_dir / "md_state.npz"
            metadata = dict(
                logfile=str(phase_dir / "md.log"),
                loginterval=args.log_every,
                trajectory=str(phase_dir / "md.traj"),
                traj_interval=args.trajectory_every,
                trajectory_properties=("energy", "forces", "charges", "velocities"),
                checkpoint=str(checkpoint),
                checkpoint_interval=args.checkpoint_every,
                max_temperature=args.max_temperature_K,
            )
            resumed = args.resume and checkpoint.exists()
            if resumed:
                md = NoseHooverChainNVT.from_checkpoint(evaluator, atoms, checkpoint)
            else:
                # Restart an interrupted phase with no saved state from its known
                # initial geometry; files from the partial phase are superseded.
                if phase == "production":
                    atoms = read(output / "equilibrated.extxyz")
                md = NoseHooverChainNVT(
                    evaluator,
                    atoms,
                    timestep=args.dt_fs * units.fs,
                    temperature_K=args.temperature_K,
                    tdamp=args.tdamp_fs * units.fs,
                    **metadata,
                )
            interrupted["md"] = md
            begin_step = md.nsteps
            phase_start = time.monotonic()
            total_start = phase_start
            recorder = None
            if phase == "production":
                path = output / "alpha.h5"
                if path.exists() and not resumed:
                    path.replace(output / f"alpha.uncommitted.{time.time_ns()}.h5")
                recorder = RamanRecorder(
                    path,
                    atoms=len(atoms),
                    dt_fs=args.dt_fs,
                    volume_A3=evaluator.volume,
                    epsilon_infty=args.epsilon_infty,
                    atomic_interval=args.atomic_alpha_every,
                    flush_interval=args.flush_every,
                    resume_step=md.nsteps if resumed else None,
                )
                md.attach(recorder.record, interval=1, sync_atoms=False, md=md)
            manifest.update(
                status="running",
                phase=phase,
                updated_utc=utc(),
                stage_step=md.nsteps,
                stage_target=target,
                alpha_frames=0 if recorder is None else recorder.last_step,
            )
            atomic_json(manifest_path, manifest)
            logging.info(
                "%s starts at %d/%d steps, dt=%.3f fs, tdamp=%.1f fs",
                phase,
                md.nsteps,
                target,
                args.dt_fs,
                args.tdamp_fs,
            )

            def heartbeat(
                md=md,
                recorder=recorder,
                phase=phase,
                target=target,
                begin_step=begin_step,
                phase_start=phase_start,
            ):
                elapsed = time.monotonic() - phase_start
                done = md.nsteps - begin_step
                rate = elapsed / max(done, 1)
                remaining = target - md.nsteps
                later = args.production_steps if phase == "equilibration" else 0
                forces = evaluator.forces
                force_max = float(forces.norm(dim=-1).max().cpu())
                payload = dict(
                    phase=phase,
                    step=md.nsteps,
                    target=target,
                    time_ps=md.nsteps * args.dt_fs / 1000,
                    temperature_K=md.thermo.temperature,
                    energy_eV=md.thermo.energy,
                    ms_per_step=1000 * rate,
                    eta_stage_hours=remaining * rate / 3600,
                    eta_total_hours=(remaining + later) * rate / 3600,
                    max_force_eV_A=force_max,
                    alpha_frames=0 if recorder is None else recorder.last_step,
                    updated_utc=utc(),
                    pid=os.getpid(),
                )
                atomic_json(output / "progress.json", payload)
                if md.nsteps % args.log_every == 0:
                    logging.info(
                        "%s %d/%d T=%.2f K E=%.6f eV ms/step=%.1f ETA=%.2f h alpha=%d",
                        phase,
                        md.nsteps,
                        target,
                        payload["temperature_K"],
                        payload["energy_eV"],
                        payload["ms_per_step"],
                        payload["eta_total_hours"],
                        payload["alpha_frames"],
                    )

            md.attach(heartbeat, interval=args.log_every, sync_atoms=False)
            try:
                md.run(max(target - md.nsteps, 0))
                if recorder is not None:
                    recorder.flush()
                md.save_checkpoint()
                if md.nsteps != target:
                    manifest.update(status="interrupted", stage_step=md.nsteps)
                    atomic_json(manifest_path, manifest)
                    break
                write(output / f"{phase}_final.extxyz", atoms)
                if phase == "equilibration":
                    write(output / "equilibrated.extxyz", atoms)
                manifest["completed_phases"].append(phase)
                manifest.update(
                    stage_step=target,
                    alpha_frames=0 if recorder is None else recorder.last_step,
                    updated_utc=utc(),
                )
                logging.info(
                    "%s completed: %d steps in %.1f s",
                    phase,
                    target,
                    time.monotonic() - total_start,
                )
                atomic_json(manifest_path, manifest)
            finally:
                if recorder is not None:
                    recorder.close()
                md.close()
                interrupted["md"] = None
        if "production" in manifest["completed_phases"]:
            manifest.update(
                status="completed",
                phase="completed",
                finished_utc=utc(),
                alpha_frames=args.production_steps,
            )
        else:
            manifest.update(
                status="interrupted", signal=interrupted["signal"], updated_utc=utc()
            )
        atomic_json(manifest_path, manifest)
    except Exception as error:
        manifest.update(status="failed", error=repr(error), updated_utc=utc())
        atomic_json(manifest_path, manifest)
        logging.exception(
            "Raman MD failed; checkpoint and committed alpha samples are retained"
        )
        raise


if __name__ == "__main__":
    main()
