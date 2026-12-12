"""Durable full-rate cell polarizability for the water Raman MD protocol."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

EPSILON_NATIVE = 0.00552635
ALPHA_FACTOR = 90.4756 / (2 * np.pi)


def convert_alpha(raw, volume, epsilon_infty=1.78):
    """Convert post-scale native cell alpha using the source extract.py convention."""
    raw = np.asarray(raw, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    if raw.shape[-2:] != (3, 3) or not np.isfinite(raw).all():
        raise ValueError("expected finite native alpha tensors with final shape 3x3")
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError("cell volume must be finite and positive")
    chi = np.trace(raw, axis1=-2, axis2=-1) / (3 * volume * EPSILON_NATIVE)
    denominator = 1 + chi
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise FloatingPointError(
            "invalid dielectric denominator 1+chi; frame retained as failure"
        )
    correction = epsilon_infty / denominator
    return (
        raw * (ALPHA_FACTOR * correction)[..., None, None],
        chi,
        denominator,
        correction,
    )


def device_result(results, key):
    """Read the tensor behind the evaluator's lazy host view without downloading it."""
    return dict.__getitem__(results, key)


class RamanRecorder:
    """Append one alpha tensor per production step; atom snapshots are sparse.

    The committed_rows marker is advanced only after all datasets are flushed.
    On resume the caller gives the integrator checkpoint's step and truncates
    any observables ahead of that state, so alpha and MD cannot drift apart.
    """

    def __init__(
        self,
        path,
        *,
        atoms,
        dt_fs,
        volume_A3,
        epsilon_infty=1.78,
        atomic_interval=100,
        flush_interval=100,
        resume_step=None,
    ):
        self.path = Path(path)
        self.dt_fs, self.volume = float(dt_fs), float(volume_A3)
        self.epsilon = float(epsilon_infty)
        self.atomic_interval, self.flush_interval = (
            int(atomic_interval),
            int(flush_interval),
        )
        self.buffer = []
        if self.flush_interval < 1 or self.dt_fs <= 0 or self.volume <= 0:
            raise ValueError(
                "alpha flush interval, timestep and volume must be positive"
            )
        self.last_step = 0
        self.file = h5py.File(self.path, "r+" if resume_step is not None else "x")
        f = self.file
        if resume_step is None:
            f.attrs.update(
                schema="les-raman-1",
                dt_fs=self.dt_fs,
                atoms=atoms,
                epsilon_infty=self.epsilon,
                epsilon_native=EPSILON_NATIVE,
                alpha_factor=ALPHA_FACTOR,
                component_order="xx xy xz yx yy yz zx zy zz",
                alpha_native="post-output-scale tensor entering LES; sum over atoms",
                alpha_volume_units="Angstrom^3 per cell",
                committed_rows=0,
                sampling="production steps 1..N, one sample every MD timestep",
                no_alpha_refit=True,
            )
            for name, shape, dtype in [
                ("step", (), "i8"),
                ("time_fs", (), "f8"),
                ("volume_A3", (), "f8"),
                ("alpha_raw", (3, 3), "f8"),
                ("alpha_volume_A3", (3, 3), "f8"),
                ("chi", (), "f8"),
                ("denominator", (), "f8"),
                ("epsilon_correction", (), "f8"),
                ("energy_eV", (), "f8"),
                ("energy_sr_eV", (), "f8"),
                ("energy_les_eV", (), "f8"),
            ]:
                f.create_dataset(
                    name,
                    shape=(0, *shape),
                    maxshape=(None, *shape),
                    chunks=(min(self.flush_interval, 1024), *shape),
                    dtype=dtype,
                )
            g = f.create_group("atomic_snapshots")
            g.create_dataset(
                "step", shape=(0,), maxshape=(None,), chunks=True, dtype="i8"
            )
            g.create_dataset(
                "alpha_raw",
                shape=(0, atoms, 3, 3),
                maxshape=(None, atoms, 3, 3),
                chunks=(1, atoms, 3, 3),
                compression="lzf",
                dtype="f8",
            )
        else:
            if (
                f.attrs["schema"] != "les-raman-1"
                or float(f.attrs["dt_fs"]) != self.dt_fs
            ):
                f.close()
                raise ValueError("Raman file schema/timestep mismatch on resume")
            committed = int(f.attrs["committed_rows"])
            steps = f["step"][:committed]
            keep = int(np.searchsorted(steps, resume_step, side="right"))
            if resume_step > 0 and (keep == 0 or steps[keep - 1] != resume_step):
                f.close()
                raise ValueError(
                    "alpha samples do not cover the MD checkpoint; "
                    "refusing incomplete continuation"
                )
            for ds in f.values():
                if isinstance(ds, h5py.Dataset):
                    ds.resize(keep, axis=0)
            g = f["atomic_snapshots"]
            count = int(np.searchsorted(g["step"][:], resume_step, side="right"))
            for ds in g.values():
                ds.resize(count, axis=0)
            f.attrs["committed_rows"] = keep
            self.last_step = int(resume_step)
            f.flush()

    def record(self, md):
        step = int(md.nsteps)
        if step == 0 or step == self.last_step:
            return
        if step != self.last_step + 1:
            raise ValueError(
                f"non-contiguous alpha sampling: previous={self.last_step}, now={step}"
            )
        alpha = device_result(md.evaluator.results, "polarizability")
        if not isinstance(alpha, torch.Tensor) or alpha.shape != (
            md.thermo.n_atoms,
            3,
            3,
        ):
            raise ValueError("expected one 3x3 post-scale native alpha for each atom")
        raw = alpha.sum(dim=0).detach().cpu().double().numpy()
        physical, chi, denominator, correction = convert_alpha(
            raw, self.volume, self.epsilon
        )
        rows = dict(
            step=step,
            time_fs=step * self.dt_fs,
            volume_A3=self.volume,
            alpha_raw=raw,
            alpha_volume_A3=physical,
            chi=chi,
            denominator=denominator,
            epsilon_correction=correction,
            energy_eV=md.thermo.energy,
            energy_sr_eV=float(
                device_result(md.evaluator.results, "energy_short_range").cpu()
            ),
            energy_les_eV=float(
                device_result(md.evaluator.results, "energy_long_range").cpu()
            ),
        )
        self.buffer.append(rows)
        self.last_step = step
        if self.atomic_interval > 0 and step % self.atomic_interval == 0:
            g = self.file["atomic_snapshots"]
            index = len(g["step"])
            g["step"].resize(index + 1, axis=0)
            g["alpha_raw"].resize(index + 1, axis=0)
            g["step"][index] = step
            g["alpha_raw"][index] = alpha.detach().cpu().double().numpy()
        if len(self.buffer) >= self.flush_interval:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        start = int(self.file.attrs["committed_rows"])
        end = start + len(self.buffer)
        for name in self.buffer[0]:
            ds = self.file[name]
            ds.resize(end, axis=0)
            ds[start:end] = np.asarray([row[name] for row in self.buffer])
        self.file.flush()
        self.file.attrs["committed_rows"] = end
        self.file.flush()
        self.buffer.clear()

    def close(self):
        self.flush()
        self.file.close()

    def write_status(self, path, **metadata):
        payload = {
            **metadata,
            "alpha_samples": self.last_step,
            "alpha_file": str(self.path),
        }
        target = Path(path)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n")
        temp.replace(target)
