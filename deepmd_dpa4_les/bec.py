"""周期多极 BEC 的完整响应与电流收缩，不采用单跳电荷近似。"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import torch


def validate_born_options(axes=(0, 1, 2), harmonic=1):
    """仅允许明确的笛卡尔分量与正整数倒格矢倍数。"""
    try:
        axes = tuple(operator.index(a) for a in axes)
        harmonic = operator.index(harmonic)
    except TypeError as exc:
        raise ValueError("born_axes/ born_harmonic 必须为整数") from exc
    if not axes or len(set(axes)) != len(axes) or any(a not in (0, 1, 2) for a in axes):
        raise ValueError("born_axes 必须为非空、不重复的 x/y/z 索引")
    if harmonic < 1:
        raise ValueError("born_harmonic 必须为正整数")
    return axes, harmonic


def periodic_multipole_born(
    coord: torch.Tensor,
    cell: torch.Tensor,
    charge: torch.Tensor,
    permanent_dipole: torch.Tensor,
    induced_dipole: torch.Tensor,
    gradient: Callable[[torch.Tensor], torch.Tensor],
    *,
    axes=(0, 1, 2),
    harmonic=1,
    eps_inf=1.0,
    components=False,
):
    r"""计算原文 Eq.27 的有限倒格矢近似，结果顺序为原子/极化轴/位移轴。

    电荷项为 q_i delta_ab + sum_j sin[k(r_ja-r_ia)]/k dq_j/dr_ib。
    偶极项包含所有原子的固有和诱导偶极对每个坐标的完整导数。
    gradient 必须同时回传描述符边、投影电荷和全局 LES 的坐标响应。
    相位去除在求导后施加于目标原子，不允许对目标相位再次求导。
    当前仅支持轴对齐正交盒，k=2*pi*harmonic/L，不声称已达到 k->0。
    eps_inf 为固定观测标度，仅乘 sqrt(eps_inf)，不改变势能和力。
    """
    axes, harmonic = validate_born_options(axes, harmonic)
    scale = math.sqrt(float(eps_inf)) if float(eps_inf) > 0 else float("nan")
    if not math.isfinite(scale):
        raise ValueError("eps_inf 必须有限且为正")
    pos = coord.reshape(-1, 3)
    box = cell.reshape(3, 3).detach()
    diagonal = torch.diag(torch.diag(box))
    if not torch.allclose(box, diagonal, atol=1e-10, rtol=1e-10) or not bool(
        (box.diagonal() > 0).all()
    ):
        raise NotImplementedError(
            "周期 BEC 当前要求轴对齐正交盒；不可将斜盒倒格矢误作笛卡尔轴"
        )
    q = charge.reshape(-1)
    permanent = permanent_dipole.reshape(-1, 3)
    induced = induced_dipole.reshape(-1, 3)
    if len(q) != len(pos) or permanent.shape != pos.shape or induced.shape != pos.shape:
        raise ValueError("电荷、偶极和坐标的原子数必须相同")
    eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
    monopole_rows, dipole_rows, permanent_rows, induced_rows = [], [], [], []
    wavevectors = []
    for axis in axes:
        k = 2 * math.pi * harmonic / box[axis, axis]
        phase = k * pos[:, axis].detach()
        cos_phase, sin_phase = phase.cos(), phase.sin()
        # 相位的显式坐标导数即 q_i delta_ab，另行加入以减少导数图。
        grad_sin = gradient((q * sin_phase).sum()).reshape(-1, 3)
        grad_cos = gradient((q * cos_phase).sum()).reshape(-1, 3)
        zq = (
            q.detach()[:, None] * eye[axis]
            + (cos_phase[:, None] * grad_sin - sin_phase[:, None] * grad_cos) / k
        )
        monopole_rows.append(zq)
        if components:
            zu = gradient(permanent[:, axis].sum()).reshape(-1, 3)
            zi = gradient(induced[:, axis].sum()).reshape(-1, 3)
            permanent_rows.append(zu)
            induced_rows.append(zi)
            dipole_rows.append(zu + zi)
        else:
            dipole_rows.append(
                gradient((permanent[:, axis] + induced[:, axis]).sum()).reshape(-1, 3)
            )
        wavevectors.append(k)
    zq = torch.stack(monopole_rows, dim=1).detach() * scale
    zu = torch.stack(dipole_rows, dim=1).detach() * scale
    result = {
        "born_charge": zq + zu,
        "born_axes": torch.tensor(axes, dtype=torch.int64, device=pos.device),
        "born_wavevectors": torch.stack(wavevectors),
        "born_acoustic_sum": (zq + zu).sum(dim=0),
    }
    if components:
        result.update(
            born_monopole=zq,
            born_permanent_dipole=torch.stack(permanent_rows, dim=1).detach() * scale,
            born_induced_dipole=torch.stack(induced_rows, dim=1).detach() * scale,
        )
    return result


def contract_born_current(born, velocities, weights=None):
    """J_a=sum_i,b Z_iab v_ib w_i；速度单位由调用者明确给定。

    权重乘在目标位移原子上，与原文表面选择一致，不计算窗口的时间导数。
    weights 可为 (N,) 或 (W,N)，后者同时返回多种窗口的 (W,A) 电流。
    """
    if not isinstance(born, torch.Tensor) or born.ndim != 3 or born.shape[-1] != 3:
        raise ValueError("born 必须是 (N,A,3) 张量")
    velocity = torch.as_tensor(velocities, dtype=born.dtype, device=born.device)
    if velocity.shape != (born.shape[0], 3):
        raise ValueError("velocities 必须为 (N,3)，不能省略分量或原子")
    atomic = torch.einsum("nab,nb->na", born, velocity)
    if weights is None:
        return atomic.sum(dim=0)
    weight = torch.as_tensor(weights, dtype=born.dtype, device=born.device)
    if weight.ndim not in (1, 2) or weight.shape[-1] != born.shape[0]:
        raise ValueError("weights 必须为 (N,) 或 (W,N)")
    return torch.einsum("...n,na->...a", weight, atomic)
