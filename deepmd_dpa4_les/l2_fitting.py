"""Scalar-gated, explicit l=2 polarizability readout for DPA4-LES."""

import copy

import torch
from deepmd.pt_expt.fitting.invar_fitting import InvarFitting


def dpmodel_stf_basis(reference):
    """Orthonormal STF map for dpmodel/pt_expt's packed l=2 convention."""
    s, t = 2**-0.5, 6**-0.5
    # 基底由一般 SO(3) 旋转协变测试核实；旧 pt 后端的约定不能直接复用。
    return reference.new_tensor(
        [
            [[0, -s, 0], [-s, 0, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 0, s], [0, s, 0]],
            [[-t, 0, 0], [0, -t, 0], [0, 0, 2 * t]],
            [[0, 0, -s], [0, 0, 0], [-s, 0, 0]],
            [[s, 0, 0], [0, -s, 0], [0, 0, 0]],
        ]
    )


def l2_to_cartesian(tensor_l2):
    """Map (..., 5) real components to a symmetric traceless (..., 3, 3)."""
    return torch.einsum("...k,kij->...ij", tensor_l2, dpmodel_stf_basis(tensor_l2))


class DPA4L2PolarFitting(torch.nn.Module):
    """Alpha = scalar * I + STF(sum_c invariant_gate_c * feature_l2_c)."""

    representation = "explicit_l2"

    def __init__(self, *, channels, **kwargs):
        super().__init__()
        self.channels = channels
        self.coefficients = InvarFitting(
            var_name="tensor_coefficients", dim_out=channels + 1, **kwargs
        )

    @property
    def exclude_types(self):
        return self.coefficients.exclude_types

    def call_graph(self, features, atype, gr=None, *, tensor_l2=None):
        if tensor_l2 is None:
            raise ValueError("The explicit_l2 head requires named DPA4 l=2 features")
        if tensor_l2.shape != (features.shape[0], self.channels, 5):
            raise ValueError("DPA4 l=2 features must have shape (N, channels, 5)")
        weights = self.coefficients.call_graph(features, atype)["tensor_coefficients"]
        tensor_l2 = tensor_l2.to(weights.dtype)
        # 同一个通道权重作用于全部五个角分量，保留 l=2 的旋转变换律。
        anisotropic = torch.einsum("nc,nck->nk", weights[:, 1:], tensor_l2)
        alpha = l2_to_cartesian(anisotropic)
        identity = torch.eye(3, device=alpha.device, dtype=alpha.dtype)
        alpha = alpha + weights[:, :1, None] * identity
        return {"polarizability": alpha}

    def serialize(self):
        return {
            "type": "dpa4_l2_polarizability",
            "@version": 1,
            "channels": self.channels,
            "coefficients": self.coefficients.serialize(),
        }

    @classmethod
    def deserialize(cls, data):
        data = copy.deepcopy(data)
        if data.pop("type") != "dpa4_l2_polarizability" or data.pop("@version") != 1:
            raise ValueError("Unsupported explicit_l2 polarizability serialization")
        instance = cls.__new__(cls)
        torch.nn.Module.__init__(instance)
        instance.channels = data["channels"]
        instance.coefficients = InvarFitting.deserialize(data["coefficients"])
        if instance.coefficients.dim_out != instance.channels + 1:
            raise ValueError("Serialized explicit_l2 coefficient width is inconsistent")
        return instance
