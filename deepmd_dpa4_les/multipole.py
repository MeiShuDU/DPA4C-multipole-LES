"""Covariant moment fitting and an adapter to the installed multipole LES."""

import copy
import math

import numpy as np
import torch
from les.module.ewald import Ewald
from torch import nn


class LESMultipoleEnergy(nn.Module):
    """Use LES's own q/u/Q kernel, in e, e*angstrom and e*angstrom**2.

    Atomic energies are an equal share over active atoms, purely an attribution.
    Only their sum, and derivatives of that sum, have physical meaning here.
    """

    method = "les"

    def __init__(
        self,
        *,
        boundary="periodic",
        dl=2.0,
        sigma=1.0,
        remove_self_interaction=True,
        norm_factor=90.4756,
    ):
        super().__init__()
        if boundary not in {"periodic", "isolated"}:
            raise ValueError("LES boundary must be 'periodic' or 'isolated'")
        for name, value in (("dl", dl), ("sigma", sigma), ("norm_factor", norm_factor)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"LES {name} must be finite and positive")
        self.boundary = boundary
        self.kernel = Ewald(
            dl=dl,
            sigma=sigma,
            remove_self_interaction=remove_self_interaction,
            norm_factor=norm_factor,
            use_epsilon_r_scaling=False,
        )

    @property
    def needs_cell(self):
        return self.boundary == "periodic"

    @property
    def pbc(self):
        """Boundary protocol used by the maintained nvalchemi evaluator."""
        return (self.needs_cell,) * 3

    def set_k_vectors(self, cell):
        """LES constructs its own reciprocal vectors in the energy graph.

        The scalar backend's cache API is intentionally a no-op here: caching
        detached vectors would lose the cell derivative of the multipole sum.
        """

    def serialize(self):
        return {
            "method": self.method,
            "boundary": self.boundary,
            "dl": self.kernel.dl,
            "sigma": self.kernel.sigma,
            "remove_self_interaction": self.kernel.remove_self_interaction,
            "norm_factor": self.kernel.norm_factor,
        }

    def forward(
        self,
        coord,
        charge,
        cell,
        *,
        mask=None,
        u=None,
        quad=None,
        alpha=None,
        return_response=False,
    ):
        nf, nloc = charge.shape
        if coord.shape != (nf, nloc, 3):
            raise ValueError("LES coordinates must have shape (nf, nloc, 3)")
        if self.needs_cell:
            if cell is None:
                raise ValueError("Periodic LES requires a cell")
            if cell.shape != (nf, 3, 3) or not bool(
                (torch.linalg.det(cell.detach()) > 1e-6).all()
            ):
                raise ValueError("LES requires nonsingular right-handed periodic cells")
        if u is not None and u.shape != (nf, nloc, 3):
            raise ValueError("LES dipoles must have shape (nf, nloc, 3)")
        if quad is not None and quad.shape != (nf, nloc, 3, 3):
            raise ValueError("LES quadrupoles must have shape (nf, nloc, 3, 3)")
        if alpha is not None and alpha.shape != (nf, nloc, 3, 3):
            raise ValueError("LES polarizabilities must have shape (nf, nloc, 3, 3)")
        active = (
            torch.ones_like(charge, dtype=torch.bool) if mask is None else mask.bool()
        )
        if active.shape != charge.shape:
            raise ValueError("LES mask must have the same shape as charge")
        frames, responses = [], []
        for frame in range(nf):
            keep = active[frame]
            # Keep the empty case attached to geometry for force/virial autograd.
            zero = coord[frame].sum() * 0 + charge[frame].sum() * 0
            if self.needs_cell:
                zero = zero + cell[frame].sum() * 0
            if not bool(keep.any()):
                frames.append(torch.zeros_like(charge[frame, :, None]) + zero)
                responses.append(torch.zeros_like(coord[frame]) + zero)
                continue
            # 在坐标精度下计算 LES；类型转换保留各拟合头的反向传播。
            energy, _, induced = self.kernel(
                q=charge[frame, keep].to(coord.dtype),
                r=coord[frame, keep],
                cell=cell[frame : frame + 1] if self.needs_cell else None,
                u=None if u is None else u[frame, keep].to(coord.dtype),
                quad=None if quad is None else quad[frame, keep].to(coord.dtype),
                alpha=None if alpha is None else alpha[frame, keep].to(coord.dtype),
            )
            shares = keep.to(coord.dtype) / keep.sum()
            frames.append(shares[:, None] * (energy.sum() + zero))
            response = torch.zeros_like(coord[frame])
            if induced is not None:
                response = response.index_copy(0, keep.nonzero().flatten(), induced)
            responses.append(response)
        energies = torch.stack(frames)
        return (energies, torch.stack(responses)) if return_response else energies


class MultipoleFitting(nn.Module):
    """Fit invariant edge coefficients, then sum covariant geometric bases.

    u_i = sum_j c1_ij fcut(r_ij) r_ij
    Q_i = sum_j c2_ij fcut(r_ij) [r_ij r_ij^T - r_ij^2 I/3].
    The coefficients see both scalar DPA4 features, element types and distance.
    The traceless tensor also matches LES's quadrupole self-energy convention.
    """

    def __init__(
        self,
        dim_descrpt,
        ntypes,
        rcut,
        *,
        max_order=2,
        neuron=None,
        precision="float64",
        seed=17,
    ):
        super().__init__()
        if max_order not in (1, 2):
            raise ValueError("MultipoleFitting max_order must be 1 or 2")
        if precision not in {"float32", "float64"}:
            raise ValueError("multipole_net precision must be float32 or float64")
        neuron = [32, 16] if neuron is None else list(neuron)
        if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in neuron):
            raise ValueError("multipole_net neuron entries must be positive integers")
        self.config = {
            "dim_descrpt": dim_descrpt,
            "ntypes": ntypes,
            "rcut": rcut,
            "max_order": max_order,
            "neuron": neuron,
            "precision": precision,
            "seed": seed,
        }
        self.ntypes = ntypes
        self.rcut = rcut
        self.max_order = max_order
        dtype = getattr(torch, precision)
        dims = [2 * dim_descrpt + 2 * ntypes + 1, *neuron, max_order]
        layers = []
        # A local seed must not change native DPA4's initialization stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for index, (nin, nout) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
                layer = nn.Linear(nin, nout, dtype=dtype, device="cpu")
                if index == len(dims) - 2:
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                    nn.init.zeros_(layer.bias)
                layers.append(layer)
                if index < len(dims) - 2:
                    layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def _edge_coefficients(
        self, features, atype, edge_vec, edge_index, edge_mask, mask
    ):
        src, dst = edge_index.long()
        valid_type = (atype >= 0) & (atype < self.ntypes)
        active = valid_type if mask is None else valid_type & mask.reshape(-1).bool()
        valid = edge_mask.bool() & active[src] & active[dst]
        vectors = torch.where(valid[:, None], edge_vec, torch.zeros_like(edge_vec))
        radius_sq = vectors.square().sum(-1)
        distance = radius_sq.clamp_min(1e-24).sqrt()
        x = (distance / self.rcut).clamp(max=1)
        cutoff = (1 - 10 * x**3 + 15 * x**4 - 6 * x**5) * valid
        dtype = next(self.net.parameters()).dtype
        types = torch.nn.functional.one_hot(
            atype.clamp(0, self.ntypes - 1), self.ntypes
        )
        inputs = torch.cat(
            (features[src], features[dst], types[src], types[dst], x[:, None]), dim=-1
        ).to(dtype)
        coeff = self.net(inputs).to(edge_vec.dtype) * cutoff[:, None]
        return coeff, vectors, radius_sq, dst

    def forward(self, features, atype, edge_vec, edge_index, edge_mask, mask):
        n = features.shape[0]
        coeff, vectors, radius_sq, dst = self._edge_coefficients(
            features, atype, edge_vec, edge_index, edge_mask, mask
        )
        u = vectors.new_zeros((n, 3)).index_add(0, dst, coeff[:, :1] * vectors)
        quad = None
        if self.max_order == 2:
            basis = vectors[:, :, None] * vectors[:, None, :] - (
                radius_sq[:, None, None]
                * torch.eye(3, device=vectors.device, dtype=vectors.dtype)
                / 3
            )
            quad = vectors.new_zeros((n, 3, 3)).index_add(
                0, dst, coeff[:, 1, None, None] * basis
            )
        return u, quad

    def serialize(self):
        return {
            **copy.deepcopy(self.config),
            "@variables": {
                k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()
            },
        }

    @classmethod
    def deserialize(cls, data):
        data = copy.deepcopy(data)
        weights = data.pop("@variables")
        model = cls(**data)
        model.load_state_dict(
            {k: torch.as_tensor(np.asarray(v)) for k, v in weights.items()}
        )
        return model


class PolarizabilityFitting(MultipoleFitting):
    """Fit symmetric Cartesian alpha with both trace and anisotropy.

    alpha_i = output_scale * sum_j fcut(r_ij) [a_ij I + b_ij r_ij r_ij^T].
    Like CACE-uiu this imposes neither positivity nor an atomic baseline.
    LES applies its native one-step field response, not a self-consistent solve.
    """

    def __init__(self, dim_descrpt, ntypes, rcut, *, output_scale=1.0, **kwargs):
        if not math.isfinite(output_scale) or output_scale <= 0:
            raise ValueError("alpha_net output_scale must be finite and positive")
        super().__init__(dim_descrpt, ntypes, rcut, max_order=2, **kwargs)
        self.config.pop("max_order")
        self.output_scale = float(output_scale)
        self.config["output_scale"] = self.output_scale

    def forward(self, features, atype, edge_vec, edge_index, edge_mask, mask):
        coeff, vectors, _, dst = self._edge_coefficients(
            features, atype, edge_vec, edge_index, edge_mask, mask
        )
        identity = torch.eye(3, dtype=vectors.dtype, device=vectors.device)
        basis = vectors[:, :, None] * vectors[:, None, :]
        tensors = coeff[:, 0, None, None] * identity + coeff[:, 1, None, None] * basis
        return (
            vectors.new_zeros((features.shape[0], 3, 3)).index_add(0, dst, tensors)
            * self.output_scale
        )
