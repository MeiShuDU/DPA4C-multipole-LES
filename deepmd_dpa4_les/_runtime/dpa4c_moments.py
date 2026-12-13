# SPDX-License-Identifier: MIT
"""Tabulated DPA4C l=1/l=2 features for compressed inference.

The compressed DeePMD descriptor returns its invariant representation but does
not expose the degree-wise moments consumed by the LES tensor readout. This
module tabulates only the descriptor's per-edge radial contribution and the
l=1/l=2 normalizer. Every configuration still evaluates its own edge vectors,
angular basis, interpolation, and center reduction.

The implementation is adapted from AM3GroupHub/deepmd-lr's MomentTable at
revision 272e63ba6b97b98ad5943fffc4051f9d322ab4e2. See THIRD_PARTY_NOTICES.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DPA4CDP
from deepmd.dpmodel.descriptor.dpa4c_nn.geometry import build_angular_basis
from deepmd.dpmodel.utils.neighbor_graph import NeighborGraph

from .dpa4c_moment_kernel import interpolate_moments, triton_available

DEFAULT_RADIAL_TABLE_STRIDE = 0.01


class DPA4CMomentTable:
    """Radial interpolation table that reconstructs DPA4C's l=1/l=2 moments.

    The table is a deterministic inference cache, not a module or checkpoint
    parameter. It is rebuilt when descriptor tensors, device, or the folded
    charge/spin condition changes. All real type pairs are built once to avoid
    per-step host synchronization on GPU.
    """

    def __init__(
        self,
        descriptor: Any,
        *,
        lmax: int = 2,
        radial_stride: float = DEFAULT_RADIAL_TABLE_STRIDE,
    ) -> None:
        if lmax not in (1, 2):
            raise ValueError("DPA4C moment table supports lmax 1 or 2")
        if not math.isfinite(radial_stride) or radial_stride <= 0:
            raise ValueError("radial_stride must be positive and finite")
        degrees = tuple(int(width) for width in descriptor.degree_channels)
        if len(degrees) <= lmax:
            raise ValueError(f"DPA4C descriptor must retain lmax >= {lmax}")
        self.descriptor = descriptor
        self.lmax = int(lmax)
        self.widths = degrees[1 : lmax + 1]
        self.scalar_width = int(descriptor.degree_offsets[1])
        self.ntypes = int(descriptor.get_ntypes())
        self.rcut = float(descriptor.get_rcut())
        self.knots = int(math.ceil(self.rcut / radial_stride))
        self.stride = self.rcut / self.knots
        self.floor = float(descriptor._DEGREE_NORM_FLOOR)
        self.eps = float(descriptor._EPS)
        self.table: torch.Tensor | None = None
        self.pair_slot: torch.Tensor | None = None
        self._condition: tuple[float, float] | None = None

    def ensure(self, condition: tuple[float, float] | None = None) -> None:
        """Build or refresh the immutable inference table when needed.

        A compressed descriptor is an eval-only frozen snapshot. The cache key
        is therefore its device/dtype and folded frame condition, not a costly
        per-step walk over every model parameter.
        """
        condition = None if condition is None else tuple(map(float, condition))
        parameter = next(self.descriptor.parameters(), None)
        if parameter is None:
            raise RuntimeError(
                "DPA4C descriptor has no source parameters for moment tabulation"
            )
        if (
            self.table is not None
            and self.pair_slot is not None
            and self._condition == condition
            and self.table.device == parameter.device
            and self.table.dtype == parameter.dtype
        ):
            return
        self.build(tuple(range(self.ntypes)), condition)
        self._condition = condition

    def build(
        self,
        atom_types: tuple[int, ...],
        condition: tuple[float, float] | None,
    ) -> None:
        """Tabulate each ordered type-pair radial function and its slope."""
        descriptor = self.descriptor
        parameter = next(descriptor.parameters())
        device, dtype = parameter.device, parameter.dtype
        n_types = len(atom_types)
        n_pairs = n_types * n_types
        n_radii = self.knots + 1
        center_type = torch.as_tensor(atom_types, dtype=torch.int64, device=device)
        center_type = center_type.repeat_interleave(n_types)
        neighbor_type = torch.as_tensor(atom_types, dtype=torch.int64, device=device)
        neighbor_type = neighbor_type.repeat(n_types)
        atype = torch.stack((center_type, neighbor_type), dim=1).reshape(-1)

        radius = torch.arange(n_radii, dtype=torch.float64, device=device)
        radius = (radius * self.stride).to(dtype).repeat(n_pairs)
        edge_vec = torch.zeros((n_pairs * n_radii, 3), dtype=dtype, device=device)
        edge_vec[:, 0] = radius
        edge_vec.requires_grad_(True)
        pair = torch.arange(n_pairs, dtype=torch.int64, device=device)
        pair = pair.repeat_interleave(n_radii)
        graph = NeighborGraph(
            n_node=torch.tensor([2 * n_pairs], dtype=torch.int64, device=device),
            edge_index=torch.stack((2 * pair + 1, 2 * pair)),
            edge_vec=edge_vec,
            edge_mask=torch.ones(n_pairs * n_radii, dtype=torch.bool, device=device),
        )
        frame_condition = None
        if condition is not None:
            frame_condition = torch.as_tensor([condition], dtype=dtype, device=device)

        if getattr(descriptor, "spin", None) is not None:
            raise NotImplementedError(
                "compressed DPA4C LES moments do not yet support "
                "spin-conditioned descriptors"
            )

        with torch.enable_grad():
            conditioned = descriptor.require_charge_spin(
                frame_condition, 1, edge_vec
            )
            edge_bias = None
            if descriptor.charge_spin_embedding is not None:
                _, edge_bias = descriptor.charge_spin_embedding.call(conditioned)
                edge_bias = edge_bias.expand(n_pairs * n_radii, -1)
            pair_latent = descriptor.pair_film.pair_latent(
                descriptor.type_embedding.call()
            )
            # Use the source descriptor's radial/type edge stage directly. It
            # avoids invoking either the compressed kernel or scalar readout.
            amplitude, _, envelope, _ = DPA4CDP.build_edge_features(
                descriptor, graph, atype, pair_latent, edge_bias
            )
            columns = torch.cat(
                (
                    amplitude[:, : self.widths[0]] * envelope[:, None],
                    envelope.pow(4)[:, None],
                ),
                dim=1,
            )
            slopes = []
            for index in range(columns.shape[1]):
                (gradient,) = torch.autograd.grad(
                    columns[:, index].sum(),
                    edge_vec,
                    retain_graph=index + 1 < columns.shape[1],
                )
                slopes.append(gradient[:, 0])
            slope = torch.stack(slopes, dim=1)

        self.table = torch.stack((columns.detach(), slope.detach()), dim=1)
        self.table = self.table.reshape(
            n_pairs, n_radii, 2, self.widths[0] + 1
        ).contiguous()
        pair_slot = torch.full(
            ((self.ntypes + 1) ** 2,), -1, dtype=torch.int64, device=device
        )
        pair_slot[
            center_type * (self.ntypes + 1) + neighbor_type
        ] = torch.arange(n_pairs, dtype=torch.int64, device=device)
        self.pair_slot = pair_slot

    def __call__(
        self,
        graph: NeighborGraph,
        atype: torch.Tensor,
        condition: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        """Return flat DPA4C moments with zero-filled scalar channels."""
        self.ensure(condition)
        edge_vec = graph.edge_vec
        if self.table is None or self.pair_slot is None:
            raise RuntimeError("moment table was not constructed")
        source, destination = graph.edge_index
        kinds = atype.clamp(min=0, max=self.ntypes)
        slots = self.pair_slot[kinds[destination] * (self.ntypes + 1) + kinds[source]]
        valid = graph.edge_mask & (slots >= 0)
        first_row = slots.clamp(min=0) * (self.knots + 1)
        table = self.table.reshape(-1, 2, self.widths[0] + 1).to(edge_vec.dtype)
        if (
            edge_vec.is_cuda
            and edge_vec.dtype == torch.float32
            and not self.descriptor.training
            and triton_available()
        ):
            reduced = interpolate_moments(
                edge_vec,
                destination,
                first_row,
                valid,
                table,
                atype.shape[0],
                list(self.widths),
                self.stride,
                self.knots,
                self.eps,
            )
        else:
            reduced = self._torch_reduce(
                edge_vec, destination, first_row, valid, table, atype.shape[0]
            )
        equivariant = reduced[:, 1:] / torch.sqrt(reduced[:, :1] + self.floor)
        scalar = equivariant.new_zeros((atype.shape[0], self.scalar_width))
        return torch.cat((scalar, equivariant), dim=1)

    def _torch_reduce(
        self,
        edge_vec: torch.Tensor,
        destination: torch.Tensor,
        first_row: torch.Tensor,
        valid: torch.Tensor,
        table: torch.Tensor,
        n_nodes: int,
    ) -> torch.Tensor:
        distance = torch.sqrt(edge_vec.square().sum(dim=-1) + self.eps**2)
        position = (distance / self.stride).clamp(max=self.knots)
        cell = position.detach().floor().to(torch.int64).clamp(max=self.knots - 1)
        fraction = (position - cell).unsqueeze(-1)
        index = first_row + cell
        low, high = table[index], table[index + 1]
        u = fraction
        v = 1.0 - u
        radial_values = (
            low[:, 0]
            + (high[:, 0] - low[:, 0]) * (u.square() * (3.0 - 2.0 * u))
            + self.stride * u * v * (v * low[:, 1] - u * high[:, 1])
        )
        radial_values = radial_values * valid[:, None].to(edge_vec.dtype)
        radial, weight = radial_values[:, :-1], radial_values[:, -1:]
        harmonics = build_angular_basis(edge_vec / distance[:, None], self.lmax)
        payload = [weight, (harmonics[:, 1:4, None] * radial[:, None, :]).flatten(1)]
        if self.lmax >= 2:
            tensor_radial = radial[:, None, : self.widths[1]]
            payload.append((harmonics[:, 4:9, None] * tensor_radial).flatten(1))
        values = torch.cat(payload, dim=1)
        return values.new_zeros((n_nodes, values.shape[1])).index_add_(
            0, destination, values
        )
