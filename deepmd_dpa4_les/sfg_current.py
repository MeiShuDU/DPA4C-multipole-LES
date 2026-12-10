"""同步保存 BEC 电流和原生 alpha；每批只下载小型观测量。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .bec import contract_born_current


def planar_current_windows(positions, cell, *, center_A, inner_A, outer_A):
    """返回总量、上界面、下界面和法向翻转合并窗口。

    以固定平面原点定义周期最小像高度，在 inner 到 outer 间使用余弦过渡。
    窗口仅选择 BEC 的位移原子，不向 BEC 引入窗口导数。
    固液体系的 center/inner/outer 应由调用者按固体位置设置，不能照抄水膜参数。
    """
    if not np.isfinite([inner_A, outer_A]).all() or not 0 <= inner_A < outer_A:
        raise ValueError("窗口必须满足 0 <= inner_A < outer_A 且参数有限")
    if not isinstance(center_A, torch.Tensor) and not np.isfinite(center_A):
        raise ValueError("center_A 必须有限")
    box = torch.as_tensor(cell, dtype=positions.dtype, device=positions.device).reshape(
        3, 3
    )
    if not torch.allclose(box, torch.diag(box.diag())):
        raise ValueError("平面周期窗口要求轴对齐正交盒")
    length = box[2, 2]
    if outer_A >= float(length) / 2:
        raise ValueError("outer_A 必须小于盒子 z 长度的一半")
    depth = (
        torch.remainder(positions[:, 2] - center_A + length / 2, length) - length / 2
    )
    fraction = ((depth.abs() - inner_A) / (outer_A - inner_A)).clamp(0, 1)
    amplitude = 0.5 - 0.5 * torch.cos(torch.pi * fraction)
    upper = amplitude * (depth >= 0).to(positions.dtype)
    lower = amplitude * (depth < 0).to(positions.dtype)
    return torch.stack([torch.ones_like(depth), upper, lower, upper - lower])


class SFGCurrentRecorder:
    """可与已有 OH-self recorder 同时 attach 的独立 HDF5 观测器。

    weights(positions, cell) 返回 (W,N)，window_names 明确标出各窗口。
    每个原子的 BEC 保留在设备内存，只保存收缩后的电流与全体系原生 alpha。
    resume_step 要求文件已提交到该步；提前停止后可裁掉超出积分器断点的记录。
    """

    def __init__(
        self,
        path,
        *,
        dt_fs,
        weights=None,
        window_names=("total",),
        flush_every=1024,
        resume_step=None,
        metadata=None,
    ):
        import h5py

        if (
            not np.isfinite(dt_fs)
            or dt_fs <= 0
            or int(flush_every) != flush_every
            or flush_every < 1
        ):
            raise ValueError("dt_fs 与 flush_every 必须为正，后者须为整数")
        if not window_names or len(set(window_names)) != len(window_names):
            raise ValueError("window_names 必须非空且不重复")
        if weights is None and tuple(window_names) != ("total",):
            raise ValueError("自定义窗口需要提供 weights 回调")
        self.path = Path(path)
        self.dt_fs = float(dt_fs)
        self.weights = weights
        self.window_names = tuple(window_names)
        self.flush_every = int(flush_every)
        self.metadata = {} if metadata is None else metadata
        self.buffer = []
        self.last_step = -1
        self.rows = 0
        self.axes = None
        self._checked_evaluator = False
        self.file = h5py.File(self.path, "x" if resume_step is None else "r+")
        if resume_step is None:
            self.file.attrs.update(
                schema="multipole-bec-current-1",
                dt_fs=self.dt_fs,
                window_names=json.dumps(self.window_names),
                metadata=json.dumps(self.metadata, sort_keys=True),
                committed_rows=0,
                current_units=(
                    "model charge * angstrom / fs, including fixed sqrt(eps_inf)"
                ),
                alpha_units="native LES alpha head; no dielectric/volume conversion",
                response_convention=(
                    "Eq27 finite reciprocal k; weights on displaced atoms; "
                    "no window derivatives"
                ),
            )
            self.file.flush()
        else:
            try:
                if (
                    self.file.attrs["schema"] != "multipole-bec-current-1"
                    or self.file.attrs["dt_fs"] != self.dt_fs
                    or tuple(json.loads(self.file.attrs["window_names"]))
                    != self.window_names
                    or json.loads(self.file.attrs["metadata"]) != self.metadata
                ):
                    raise ValueError("重启观测定义与文件不一致")
                count = int(self.file.attrs["committed_rows"])
                if count <= resume_step or resume_step < 0:
                    raise ValueError("观测提交落后于积分器断点")
                steps = self.file["step"][: resume_step + 1]
                if not np.array_equal(steps, np.arange(resume_step + 1)):
                    raise ValueError("观测时间步存在缺失或重复")
                self.rows = resume_step + 1
                self.last_step = resume_step
                self.axes = np.asarray(self.file.attrs["born_axes"])
                for ds in self.file.values():
                    ds.resize(self.rows, axis=0)
                self.file.attrs.modify("committed_rows", self.rows)
                self.file.flush()
            except Exception:
                self.file.close()
                raise

    @property
    def sample_count(self):
        return self.rows + len(self.buffer)

    def sample(self, md):
        """只在整步积分结束后调用，使用同一构型和整步速度。"""
        import warp as wp
        from ase import units

        if md.nsteps == self.last_step:
            return
        if md.nsteps != self.last_step + 1:
            raise ValueError("BEC 时序必须逐步连续采样")
        if not md.thermo.fresh:
            raise RuntimeError("积分器的构型与 evaluator 结果不同步")
        ev = md.evaluator
        if not ev.compute_born or "born_charge" not in ev.results:
            raise RuntimeError("需要 compute_born=True 的多极 evaluator")
        if not self._checked_evaluator:
            if not np.isclose(md.timestep / units.fs, self.dt_fs, rtol=1e-12, atol=0):
                raise ValueError("记录的 dt_fs 与积分器时间步不一致")
            options = ev._multipole_born_options
            if self.axes is not None and (
                list(self.axes) != list(options["born_axes"])
                or self.file.attrs["eps_inf"] != ev.eps_inf
                or self.file.attrs["born_harmonic"] != options["born_harmonic"]
            ):
                raise ValueError("重启 BEC 分量、介电标度或波矢倍数不一致")
            self._checked_evaluator = True

        # 不读取惰性 numpy 属性；只在 flush 时传输小型电流和 alpha。
        def raw(key):
            return dict.__getitem__(getattr(ev, "_bec_readout", ev.results), key)

        born = raw("born_charge")
        pos = wp.to_torch(md.thermo.positions).reshape(-1, 3)
        velocity = wp.to_torch(md.thermo.velocities).reshape(-1, 3) * units.fs
        cell = ev._cell_dev.reshape(3, 3)
        weights = None if self.weights is None else self.weights(pos, cell)
        current = contract_born_current(born, velocity, weights)
        if current.ndim == 1:
            current = current.unsqueeze(0)
        axes = (
            raw("born_axes").detach().cpu().numpy() if self.axes is None else self.axes
        )
        if self.axes is None:
            self.axes = axes
            self.file.attrs["born_axes"] = axes
            self.file.attrs["eps_inf"] = ev.eps_inf
            self.file.attrs["born_harmonic"] = ev._multipole_born_options[
                "born_harmonic"
            ]
        if current.shape != (len(self.window_names), len(axes)):
            raise ValueError("窗口数量或 BEC 分量数不匹配")
        alpha = raw("polarizability").reshape(-1, 3, 3).sum(dim=0)
        values = torch.cat(
            [
                current.flatten(),
                alpha.flatten(),
                raw("born_wavevectors").flatten(),
                raw("born_acoustic_sum").flatten(),
            ]
        ).detach()
        self.buffer.append((md.nsteps, values))
        self.last_step = md.nsteps
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self):
        """先写完整数据并刷新，再推进已提交行数。"""
        if not self.buffer:
            return
        steps = np.array([item[0] for item in self.buffer], dtype=np.int64)
        values = torch.stack([item[1] for item in self.buffer]).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("BEC/alpha 观测含非有限数，不提交该批数据")
        n, nw, na = len(steps), len(self.window_names), len(self.axes)
        i = nw * na
        fields = {
            "step": steps,
            "time_fs": steps * self.dt_fs,
            "current": values[:, :i].reshape(n, nw, na),
            "alpha_native": values[:, i : i + 9].reshape(n, 3, 3),
            "wavevectors_Ainv": values[:, i + 9 : i + 9 + na],
            "acoustic_sum": values[:, i + 9 + na :].reshape(n, na, 3),
        }
        for name, data in fields.items():
            if name not in self.file:
                self.file.create_dataset(
                    name,
                    shape=(0, *data.shape[1:]),
                    maxshape=(None, *data.shape[1:]),
                    chunks=(self.flush_every, *data.shape[1:]),
                    dtype=data.dtype,
                )
            ds = self.file[name]
            ds.resize(self.rows + n, axis=0)
            ds[self.rows : self.rows + n] = data
        self.file.flush()
        self.rows += n
        self.file.attrs.modify("committed_rows", self.rows)
        self.file.flush()
        self.buffer.clear()

    def close(self):
        """提交最后不足一批的数据，并保证关闭文件。"""
        if self.file:
            try:
                self.flush()
            finally:
                self.file.close()
