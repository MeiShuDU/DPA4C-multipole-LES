"""MACE-style equivariant channel readouts, without a runtime MACE dependency."""

import copy
import math

import numpy as np
import torch
from torch import nn

from .l2_fitting import l2_to_cartesian


class _LinearTensorFitting(nn.Module):
    """Shared precision, shape, initialization and portable state contracts."""

    def __init__(self, *, channels, precision="float64", seed=17, exclude_types=()):
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
            raise ValueError("channels must be a positive integer")
        if precision not in {"float32", "float64"}:
            raise ValueError("Linear tensor precision must be float32 or float64")
        self.channels = channels
        self.exclude_types = list(exclude_types)
        self.config = dict(
            channels=channels,
            precision=precision,
            seed=seed,
            exclude_types=list(exclude_types),
        )
        self._dtype = getattr(torch, precision)

    def _weight(self, *shape):
        return nn.Parameter(torch.randn(*shape, dtype=self._dtype, device="cpu"))

    def _inputs(self, features, vector=None, tensor_l2=None):
        if features.ndim != 2 or features.shape[1] != self.channels:
            raise ValueError("Scalar features must have shape (N, channels)")
        n = features.shape[0]
        ref = next(self.parameters())
        if vector is not None and vector.shape != (n, self.channels, 3):
            raise ValueError("Vector features must have shape (N, channels, 3)")
        if tensor_l2 is not None and tensor_l2.shape != (n, self.channels, 5):
            raise ValueError("DPA4 l=2 features must have shape (N, channels, 5)")
        return tuple(
            None if x is None else x.to(dtype=ref.dtype)
            for x in (features, vector, tensor_l2)
        )

    def serialize(self):
        return {
            "type": self.serialization_type,
            "@version": 1,
            **copy.deepcopy(self.config),
            "@variables": {
                key: value.detach().cpu().numpy().copy()
                for key, value in self.state_dict().items()
            },
        }

    @classmethod
    def deserialize(cls, data):
        data = copy.deepcopy(data)
        if data.pop("type") != cls.serialization_type or data.pop("@version") != 1:
            raise ValueError("Unsupported linear tensor serialization")
        variables = data.pop("@variables")
        result = cls(**data)
        result.load_state_dict(
            {
                key: torch.as_tensor(np.asarray(value))
                for key, value in variables.items()
            },
            strict=True,
        )
        return result


class DPA4L1LinearDipoleFitting(_LinearTensorFitting):
    """One bias-free l=1 projection, with e3nn's 1/sqrt(C) normalization."""

    representation = "equivariant_linear"
    serialization_type = "dpa4_l1_linear_dipole"
    needs_vector = True
    needs_tensor_l2 = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config["seed"])
            self.weight = self._weight(self.channels)

    def call_graph(self, features, atype, gr=None, *, vector=None):
        if vector is None:
            raise ValueError("The linear dipole head requires named vector features")
        _, vector, _ = self._inputs(features, vector)
        dipole = torch.einsum("c,ncj->nj", self.weight, vector) / math.sqrt(
            self.channels
        )
        return {"dipole": dipole}


class DPA4LinearPolarFitting(_LinearTensorFitting):
    """Direct 0e+2e, optionally plus MACE's scalar and vector-dyadic branches.

    The direct scalar is the orthonormal 0e coefficient, multiplying I/sqrt(3).
    The optional separate scalar branch instead multiplies I, exactly as MACE.
    The dyadic branch uses linear scalar/vector mixing and a scalar affine map;
    its outer product is nonlinear in the features, but contains no deep MLP.
    """

    serialization_type = "dpa4_linear_polarizability"

    def __init__(
        self,
        *,
        representation="equivariant_linear_l2",
        alpha_irreps="0e+1o+2e",
        alpha_1o_linear_w_pos=False,
        scalar_bias=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if representation not in {"equivariant_linear_l2", "mace_linear"}:
            raise ValueError("Invalid linear polarizability representation")
        if not isinstance(scalar_bias, bool) or not isinstance(
            alpha_1o_linear_w_pos, bool
        ):
            raise TypeError("scalar_bias and alpha_1o_linear_w_pos must be boolean")
        if not isinstance(alpha_irreps, str):
            raise TypeError("alpha_irreps must be a string")
        terms = alpha_irreps.split("+")
        if (
            not terms
            or len(set(terms)) != len(terms)
            or set(terms) - {"0e", "1o", "2e"}
        ):
            raise ValueError(
                "alpha_irreps must contain distinct 0e, 1o and/or 2e terms"
            )
        if representation == "equivariant_linear_l2" and (
            alpha_irreps != "0e+1o+2e" or alpha_1o_linear_w_pos
        ):
            raise ValueError("alpha_irreps/alpha_1o_linear_w_pos require mace_linear")
        self.representation = representation
        self.direct = representation == "equivariant_linear_l2" or "2e" in terms
        self.dyadic = representation == "mace_linear" and "1o" in terms
        self.isotropic = representation == "mace_linear" and "0e" in terms
        self.needs_vector = self.dyadic
        self.needs_tensor_l2 = self.direct
        self.positive_weights = alpha_1o_linear_w_pos
        self.config.update(
            representation=representation,
            alpha_irreps=alpha_irreps,
            alpha_1o_linear_w_pos=alpha_1o_linear_w_pos,
            scalar_bias=scalar_bias,
        )
        c = self.channels
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config["seed"])
            if self.direct:
                self.scalar_weight = self._weight(c)
                self.tensor_weight = self._weight(c)
            if self.isotropic:
                self.isotropic_weight = self._weight(c)
            if scalar_bias:
                self.scalar_bias = nn.Parameter(
                    torch.zeros((), dtype=self._dtype, device="cpu")
                )
            else:
                self.register_parameter("scalar_bias", None)
            if self.dyadic:
                # e3nn 的矩阵维度为 (输入通道, 输出通道)，各角分量共用权重。
                self.dyadic_scalar_weight = self._weight(c, c)
                self.dyadic_vector_weight = self._weight(c, c)
                self.scalar_to_weight = nn.Linear(c, c, dtype=self._dtype, device="cpu")

    def components(self, features, *, vector=None, tensor_l2=None):
        if self.needs_vector and vector is None:
            raise ValueError("MACE dyadic alpha requires named vector features")
        if self.needs_tensor_l2 and tensor_l2 is None:
            raise ValueError("Linear l=2 alpha requires named tensor_l2 features")
        scalar, vector, tensor_l2 = self._inputs(features, vector, tensor_l2)
        c = math.sqrt(self.channels)
        eye = torch.eye(3, dtype=scalar.dtype, device=scalar.device)
        zero = scalar.new_zeros((scalar.shape[0], 3, 3))
        parts = dict(direct=zero, isotropic=zero, dyadic=zero)
        if self.direct:
            a = (scalar @ self.scalar_weight) / (c * math.sqrt(3))
            z = torch.einsum("c,nck->nk", self.tensor_weight, tensor_l2) / c
            parts["direct"] = a[:, None, None] * eye + l2_to_cartesian(z)
        if self.isotropic:
            a = (scalar @ self.isotropic_weight) / c
            parts["isotropic"] = a[:, None, None] * eye
        if self.scalar_bias is not None:
            parts["isotropic"] = parts["isotropic"] + self.scalar_bias * eye
        if self.dyadic:
            s = scalar @ self.dyadic_scalar_weight / c
            v = torch.einsum("nci,cd->ndi", vector, self.dyadic_vector_weight) / c
            w = self.scalar_to_weight(s)
            if self.positive_weights:
                w = w.square()
            parts["dyadic"] = torch.einsum("nc,nci,ncj->nij", w, v, v)
        return parts

    def call_graph(self, features, atype, gr=None, *, vector=None, tensor_l2=None):
        parts = self.components(features, vector=vector, tensor_l2=tensor_l2)
        return {"polarizability": sum(parts.values())}


def deserialize_linear_head(data):
    cls = {
        DPA4L1LinearDipoleFitting.serialization_type: DPA4L1LinearDipoleFitting,
        DPA4LinearPolarFitting.serialization_type: DPA4LinearPolarFitting,
    }.get(data.get("type"))
    return None if cls is None else cls.deserialize(data)
