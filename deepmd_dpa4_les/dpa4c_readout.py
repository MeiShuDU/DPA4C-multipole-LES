"""Opt-in equivariant property readout for the DPA4C descriptor."""

from __future__ import annotations

import contextvars
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DPA4CDP
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
from deepmd.pt_expt.utils.env import GLOBAL_PT_FLOAT_PRECISION
from torch import nn


@dataclass(frozen=True)
class DPA4CGraphFeatures:
    """Invariant descriptor and equivariant moments from one graph pass."""

    scalar: torch.Tensor
    vector_l1: torch.Tensor
    tensor_l2: torch.Tensor
    rot_mat: Any = None


_ACTIVE_CAPTURE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "dpa4c_moment_capture", default=None
)
_PATCHED = False


def install_dpa4c_moment_capture() -> None:
    """Install an aggregation observer without changing DPA4C's public ABI."""
    global _PATCHED
    if _PATCHED:
        return
    original = DPA4CDP.aggregate_moments
    original_call_graph = DescrptDPA4C.call_graph

    def aggregate_moments(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        state = _ACTIVE_CAPTURE.get()
        if state is not None and state["descriptor"] is self and "moments" not in state:
            state["moments"], state["divisors"] = result
        return result

    aggregate_moments.__name__ = "aggregate_moments"
    aggregate_moments.__doc__ = original.__doc__
    aggregate_moments._dpa4c_capture_patch = True
    DPA4CDP.aggregate_moments = aggregate_moments

    def call_graph(self, graph, atype, *args, **kwargs):
        result = original_call_graph(self, graph, atype, *args, **kwargs)
        state = _ACTIVE_CAPTURE.get()
        if state is not None and state["descriptor"] is self:
            if self.compress:
                # 压缩算子沿用边的精度，拟合头仍使用常规描述符的全局接口精度。
                result = result[0].to(GLOBAL_PT_FLOAT_PRECISION), result[1]
            if "scalar" not in state:
                state["scalar"], state["rot_mat"], state["atype"] = (
                    result[0],
                    result[1],
                    atype,
                )
            if self.compress and "moments" not in state:
                table = state.get("moment_table")
                if table is None:
                    raise RuntimeError(
                        "compressed DPA4C readout requires its radial moment table"
                    )
                state["moments"] = table(
                    graph, atype, condition=state.get("condition")
                )
        return result

    call_graph.__name__ = "call_graph"
    call_graph.__doc__ = original_call_graph.__doc__
    call_graph._dpa4c_capture_patch = True
    DescrptDPA4C.call_graph = call_graph
    _PATCHED = True


@contextmanager
def capture_dpa4c_moments(
    descriptor: DescrptDPA4C,
    *,
    moment_table=None,
    condition: tuple[float, float] | None = None,
):
    """Capture raw moments from the next graph pass through ``descriptor``."""
    install_dpa4c_moment_capture()
    state: dict[str, Any] = {
        "descriptor": descriptor,
        "moment_table": moment_table,
        "condition": condition,
    }
    token = _ACTIVE_CAPTURE.set(state)
    try:
        yield state
    finally:
        _ACTIVE_CAPTURE.reset(token)


def active_dpa4c_capture(descriptor: DescrptDPA4C) -> dict[str, Any] | None:
    """Return this forward's active descriptor capture, if it matches."""
    state = _ACTIVE_CAPTURE.get()
    return state if state is not None and state["descriptor"] is descriptor else None


def graph_features_from_capture(
    descriptor: DescrptDPA4C,
    scalar: torch.Tensor,
    rot_mat: Any,
    atype: torch.Tensor,
    state: dict[str, Any],
) -> DPA4CGraphFeatures:
    """Build the auxiliary feature bundle from an already-run graph pass."""
    if "moments" not in state:
        raise RuntimeError(
            "DPA4C did not expose raw moments during call_graph; "
            "the active backend may bypass aggregate_moments"
        )
    channels = tuple(int(width) for width in descriptor.degree_channels)
    if len(channels) < 3:
        raise ValueError("DPA4C dipole and polarizability require lmax >= 2")
    moments = state["moments"]
    offsets = descriptor.degree_offsets
    n_nodes = atype.shape[0]
    c1, c2 = channels[1], channels[2]
    vector_l1 = moments[:, offsets[1] : offsets[2]].reshape(n_nodes, 3, c1)
    vector_l1 = vector_l1.transpose(1, 2)
    tensor_l2 = moments[:, offsets[2] : offsets[3]].reshape(n_nodes, 5, c2)
    tensor_l2 = tensor_l2.transpose(1, 2)
    return DPA4CGraphFeatures(scalar, vector_l1, tensor_l2, rot_mat)


def call_graph_with_moments(
    descriptor: DescrptDPA4C,
    graph: Any,
    atype: torch.Tensor,
    *args: Any,
    moment_table=None,
    condition: tuple[float, float] | None = None,
    **kwargs: Any,
) -> DPA4CGraphFeatures:
    """捕获描述符的标量特征和张量矩；压缩模式从径向表恢复张量矩。"""
    channels = tuple(int(width) for width in descriptor.degree_channels)
    if len(channels) < 3:
        raise ValueError("DPA4C dipole and polarizability require lmax >= 2")
    if descriptor.compress and moment_table is None:
        raise RuntimeError(
            "compressed DPA4C equivariant readout requires a radial moment table"
        )

    with capture_dpa4c_moments(
        descriptor, moment_table=moment_table, condition=condition
    ) as state:
        scalar, rot_mat = descriptor.call_graph(graph, atype, *args, **kwargs)
    return graph_features_from_capture(descriptor, scalar, rot_mat, atype, state)


def _packed_l2_to_stf(packed: torch.Tensor) -> torch.Tensor:
    """Convert DPA4C's orthonormal five-component l=2 basis to STF matrices."""
    inv_sqrt_two = 1.0 / (2.0**0.5)
    inv_sqrt_six = 1.0 / (6.0**0.5)
    q0, q1, q2, q3, q4 = packed.unbind(dim=-1)
    qxy, qyz, qxz = q0 * inv_sqrt_two, q1 * inv_sqrt_two, q3 * inv_sqrt_two
    qxx = -q2 * inv_sqrt_six + q4 * inv_sqrt_two
    qyy = -q2 * inv_sqrt_six - q4 * inv_sqrt_two
    qzz = 2.0 * q2 * inv_sqrt_six
    return torch.stack(
        (
            torch.stack((qxx, qxy, qxz), dim=-1),
            torch.stack((qxy, qyy, qyz), dim=-1),
            torch.stack((qxz, qyz, qzz), dim=-1),
        ),
        dim=-2,
    )


class DPA4CEquivariantReadout(nn.Module):
    """Invariant-conditioned scalar gates contracted with DPA4C l=1/l=2 bases.

    The output is an atomic intrinsic dipole and a symmetric atomic
    polarizability tensor. This module does not define molecular aggregation,
    charge-position dipoles, units, or dielectric scaling.
    """

    def __init__(
        self,
        scalar_dim: int,
        l1_channels: int,
        l2_channels: int,
        hidden: tuple[int, ...] = (64, 64),
        precision: str = "float64",
    ) -> None:
        super().__init__()
        if min(scalar_dim, l1_channels, l2_channels) <= 0:
            raise ValueError("feature dimensions and channel counts must be positive")
        if not hidden or any(width <= 0 for width in hidden):
            raise ValueError("hidden must contain positive layer widths")
        if precision not in {"float32", "float64"}:
            raise ValueError("precision must be 'float32' or 'float64'")
        self.scalar_dim = int(scalar_dim)
        self.l1_channels = int(l1_channels)
        self.l2_channels = int(l2_channels)
        self.hidden = tuple(int(width) for width in hidden)
        self.precision = precision
        output_width = self.l1_channels + 1 + self.l2_channels
        widths = (self.scalar_dim, *self.hidden, output_width)
        layers: list[nn.Module] = []
        for index, (n_in, n_out) in enumerate(
            zip(widths[:-1], widths[1:], strict=True)
        ):
            layers.append(nn.Linear(n_in, n_out))
            if index < len(widths) - 2:
                layers.append(nn.SiLU())
        self.coefficients = nn.Sequential(*layers)
        self.to(dtype=getattr(torch, precision))

    def forward(
        self,
        scalar: torch.Tensor | DPA4CGraphFeatures,
        vector_l1: torch.Tensor | None = None,
        tensor_l2: torch.Tensor | None = None,
        *,
        polarizability_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        if isinstance(scalar, DPA4CGraphFeatures):
            if vector_l1 is not None or tensor_l2 is not None:
                raise ValueError("pass either DPA4CGraphFeatures or separate tensors")
            scalar, vector_l1, tensor_l2 = (
                scalar.scalar,
                scalar.vector_l1,
                scalar.tensor_l2,
            )
        if vector_l1 is None or tensor_l2 is None:
            raise ValueError("l=1 and l=2 moments are required")
        if scalar.ndim != 2 or scalar.shape[-1] != self.scalar_dim:
            raise ValueError("scalar must have shape (N, scalar_dim)")
        n_atoms = scalar.shape[0]
        if vector_l1.shape != (n_atoms, self.l1_channels, 3):
            raise ValueError("vector_l1 must have shape (N, C1, 3)")
        if tensor_l2.shape != (n_atoms, self.l2_channels, 5):
            raise ValueError("tensor_l2 must have shape (N, C2, 5)")

        parameter = next(self.parameters())
        scalar = scalar.to(dtype=parameter.dtype)
        vector_l1 = vector_l1.to(dtype=parameter.dtype)
        tensor_l2 = tensor_l2.to(dtype=parameter.dtype)
        coeff = self.coefficients(scalar)
        a1, a0, a2 = torch.split(coeff, (self.l1_channels, 1, self.l2_channels), dim=-1)
        alpha_l2 = torch.einsum("nc,ncij->nij", a2, _packed_l2_to_stf(tensor_l2))
        alpha_iso = a0[..., 0]
        identity = torch.eye(3, dtype=parameter.dtype, device=parameter.device)
        polarizability = alpha_l2 + alpha_iso[:, None, None] * identity
        result = {
            "polarizability": polarizability,
            "alpha_iso": alpha_iso,
            "alpha_l2": alpha_l2,
        }
        if not polarizability_only:
            result["dipole"] = torch.einsum("nc,nci->ni", a1, vector_l1)
        return result


def _stf_basis(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return DPA4C's orthonormal real l=2 basis as Cartesian matrices."""
    root2 = 2.0**0.5
    root6 = 6.0**0.5
    basis = torch.zeros((5, 3, 3), dtype=dtype)
    basis[0, 0, 1] = basis[0, 1, 0] = 1.0 / root2
    basis[1, 1, 2] = basis[1, 2, 1] = 1.0 / root2
    basis[2] = torch.diag(torch.tensor([-1.0, -1.0, 2.0], dtype=dtype)) / root6
    basis[3, 0, 2] = basis[3, 2, 0] = 1.0 / root2
    basis[4] = torch.diag(torch.tensor([1.0, -1.0, 0.0], dtype=dtype)) / root2
    return basis


def _cg_tensor(output_l: int, input_l1: int, input_l2: int) -> torch.Tensor:
    """Construct a normalized real CG tensor for the retained 0/1/2 paths."""
    dims = {0: 1, 1: 3, 2: 5}
    basis = _stf_basis()
    identity = torch.eye(3, dtype=basis.dtype)
    if (output_l, input_l1, input_l2) == (0, 0, 0):
        coeff = torch.ones((1, 1, 1), dtype=basis.dtype)
    elif (output_l, input_l1, input_l2) == (0, 1, 1):
        coeff = identity.unsqueeze(0) / (3.0**0.5)
    elif (output_l, input_l1, input_l2) == (0, 2, 2):
        coeff = torch.eye(5, dtype=basis.dtype).unsqueeze(0) / (5.0**0.5)
    elif output_l == 1 and input_l1 == 0 and input_l2 == 1:
        coeff = torch.eye(3, dtype=basis.dtype).unsqueeze(1)
    elif output_l == 1 and input_l1 == 1 and input_l2 == 0:
        coeff = torch.eye(3, dtype=basis.dtype).unsqueeze(2)
    elif (output_l, input_l1, input_l2) == (1, 1, 2):
        coeff = basis.permute(2, 1, 0) * (3.0 / 5.0) ** 0.5
    elif (output_l, input_l1, input_l2) == (1, 2, 1):
        coeff = basis.permute(1, 0, 2) * (3.0 / 5.0) ** 0.5
    elif output_l == 2 and input_l1 == 0 and input_l2 == 2:
        coeff = torch.eye(5, dtype=basis.dtype).unsqueeze(1)
    elif output_l == 2 and input_l1 == 2 and input_l2 == 0:
        coeff = torch.eye(5, dtype=basis.dtype).unsqueeze(2)
    elif (output_l, input_l1, input_l2) == (2, 1, 1):
        coeff = torch.einsum("mij->mij", basis)
    elif (output_l, input_l1, input_l2) == (2, 2, 2):
        product = torch.einsum("aik,bkj->abij", basis, basis)
        symmetric = 0.5 * (product + product.transpose(-1, -2))
        trace = torch.einsum("abii->ab", symmetric) / 3.0
        symmetric = symmetric - trace[..., None, None] * identity
        coeff = torch.einsum("mij,abij->mab", basis, symmetric)
    else:
        raise ValueError(f"unsupported CG path {input_l1} x {input_l2} -> {output_l}")

    if coeff.shape != (dims[output_l], dims[input_l1], dims[input_l2]):
        raise RuntimeError("internal CG coefficient shape mismatch")
    # Each output component has unit coefficient norm, matching an orthonormal
    # real CG convention and fixing the path amplitude independently of basis.
    norm = coeff.square().sum(dim=(-1, -2))
    target = torch.ones_like(norm)
    if not torch.allclose(norm, target, atol=1e-12, rtol=1e-12):
        coeff = coeff / norm.mean().sqrt()
    return coeff


class _CGPath(nn.Module):
    def __init__(self, in1: int, in2: int, out: int, cg: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out, in1, in2))
        nn.init.normal_(self.weight, mean=0.0, std=0.1 / (in1 * in2) ** 0.5)
        self.register_buffer("cg", cg)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nci,ndj,kij,ocd->nok", left, right, self.cg, self.weight)


_CG_PATHS = {
    0: ((0, 0), (1, 1), (2, 2)),
    1: ((0, 1), (1, 0), (1, 2), (2, 1)),
    2: ((0, 2), (2, 0), (1, 1), (2, 2)),
}


def parse_hidden_irreps(value: str) -> tuple[int, int, int]:
    """Parse the deliberately restricted ``Mx0e + Mx1o + Mx2e`` syntax."""
    if not isinstance(value, str):
        raise TypeError("hidden_irreps must be a string")
    matches = re.fullmatch(
        r"\s*(\d+)\s*x\s*0e\s*\+\s*(\d+)\s*x\s*1o\s*\+\s*(\d+)\s*x\s*2e\s*",
        value,
    )
    if matches is None:
        raise ValueError("hidden_irreps must be written as 'Mx0e + Mx1o + Mx2e'")
    widths = tuple(int(item) for item in matches.groups())
    if min(widths) <= 0:
        raise ValueError("hidden_irreps multiplicities must be positive")
    return widths


class _CGBlock(nn.Module):
    """One local tensor-product block with scalar-conditioned equivariant gates."""

    def __init__(self, multiplicities: tuple[int, int, int]) -> None:
        super().__init__()
        self.multiplicities = multiplicities
        self.paths = nn.ModuleDict()
        for output_l, paths in _CG_PATHS.items():
            for input_l1, input_l2 in paths:
                key = f"{output_l}_{input_l1}_{input_l2}"
                self.paths[key] = _CGPath(
                    multiplicities[input_l1],
                    multiplicities[input_l2],
                    multiplicities[output_l],
                    _cg_tensor(output_l, input_l1, input_l2),
                )
        self.skip = nn.ModuleList(
            [nn.Linear(width, width, bias=False) for width in multiplicities]
        )
        for layer in self.skip:
            nn.init.eye_(layer.weight)
        self.gates = nn.ModuleList(
            [nn.Linear(multiplicities[0], multiplicities[order]) for order in (1, 2)]
        )
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)

    def forward(
        self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = []
        for output_l, pairs in _CG_PATHS.items():
            pieces = [
                self.paths[f"{output_l}_{left}_{right}"](state[left], state[right])
                for left, right in pairs
            ]
            product = torch.stack(pieces).sum(dim=0) / len(pieces) ** 0.5
            skip = self.skip[output_l](state[output_l].transpose(1, 2)).transpose(1, 2)
            outputs.append(product + skip)

        scalar = torch.nn.functional.silu(outputs[0])
        scalar_channels = scalar.squeeze(-1)
        vector_gate = 2.0 * torch.sigmoid(self.gates[0](scalar_channels))
        tensor_gate = 2.0 * torch.sigmoid(self.gates[1](scalar_channels))
        vector = outputs[1] * vector_gate.unsqueeze(-1)
        tensor = outputs[2] * tensor_gate.unsqueeze(-1)
        return scalar, vector, tensor


class DPA4CCGEquivariantReadout(nn.Module):
    """Two-layer real-CG readout for intrinsic dipoles and polarizability."""

    architecture_version = 1
    normalization = "orthonormal_cg_path_rms"

    def __init__(
        self,
        scalar_dim: int,
        l1_channels: int,
        l2_channels: int,
        hidden_irreps: tuple[int, int, int] = (8, 8, 8),
        precision: str = "float64",
        isotropic_bias: bool = False,
    ) -> None:
        super().__init__()
        if min(scalar_dim, l1_channels, l2_channels, *hidden_irreps) <= 0:
            raise ValueError("feature dimensions and multiplicities must be positive")
        if precision not in {"float32", "float64"}:
            raise ValueError("precision must be 'float32' or 'float64'")
        self.scalar_dim = int(scalar_dim)
        self.l1_channels = int(l1_channels)
        self.l2_channels = int(l2_channels)
        self.hidden_irreps = tuple(int(width) for width in hidden_irreps)
        self.precision = precision
        scalar_width, vector_width, tensor_width = self.hidden_irreps
        self.input_scalar = nn.Linear(scalar_dim, scalar_width)
        self.input_vector = nn.Linear(l1_channels, vector_width, bias=False)
        self.input_tensor = nn.Linear(l2_channels, tensor_width, bias=False)
        self.blocks = nn.ModuleList(
            [_CGBlock(self.hidden_irreps), _CGBlock(self.hidden_irreps)]
        )
        self.output_vector = nn.Linear(vector_width, 1, bias=False)
        self.output_scalar = nn.Linear(scalar_width, 1, bias=isotropic_bias)
        self.output_tensor = nn.Linear(tensor_width, 1, bias=False)
        self.to(dtype=getattr(torch, precision))

    def forward(
        self,
        scalar: torch.Tensor | DPA4CGraphFeatures,
        vector_l1: torch.Tensor | None = None,
        tensor_l2: torch.Tensor | None = None,
        *,
        polarizability_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        if isinstance(scalar, DPA4CGraphFeatures):
            if vector_l1 is not None or tensor_l2 is not None:
                raise ValueError("pass either DPA4CGraphFeatures or separate tensors")
            scalar, vector_l1, tensor_l2 = (
                scalar.scalar,
                scalar.vector_l1,
                scalar.tensor_l2,
            )
        if vector_l1 is None or tensor_l2 is None:
            raise ValueError("l=1 and l=2 moments are required")
        n_atoms = scalar.shape[0]
        if scalar.shape != (n_atoms, self.scalar_dim):
            raise ValueError("scalar must have shape (N, scalar_dim)")
        if vector_l1.shape != (n_atoms, self.l1_channels, 3):
            raise ValueError("vector_l1 must have shape (N, C1, 3)")
        if tensor_l2.shape != (n_atoms, self.l2_channels, 5):
            raise ValueError("tensor_l2 must have shape (N, C2, 5)")

        dtype = next(self.parameters()).dtype
        scalar = self.input_scalar(scalar.to(dtype=dtype))
        vector = self.input_vector(vector_l1.to(dtype=dtype).transpose(1, 2)).transpose(
            1, 2
        )
        tensor = self.input_tensor(tensor_l2.to(dtype=dtype).transpose(1, 2)).transpose(
            1, 2
        )
        state = (scalar.unsqueeze(-1), vector, tensor)
        for block in self.blocks:
            state = block(state)
        scalar, vector, tensor = state

        alpha_iso = self.output_scalar(scalar.squeeze(-1)).squeeze(-1)
        alpha_l2_packed = self.output_tensor(tensor.transpose(1, 2)).squeeze(-1)
        alpha_l2 = _packed_l2_to_stf(alpha_l2_packed)
        identity = torch.eye(3, dtype=dtype, device=scalar.device)
        polarizability = alpha_l2 + alpha_iso[:, None, None] * identity / (3.0**0.5)
        result = {
            "polarizability": polarizability,
            "alpha_iso": alpha_iso,
            "alpha_l2": alpha_l2,
        }
        if not polarizability_only:
            result["dipole"] = self.output_vector(vector.transpose(1, 2)).squeeze(-1)
        return result
