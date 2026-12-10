"""Native l=1 fitters and explicit l=2 alpha on shared DPA4 features."""

import copy
import math

import torch
from deepmd.pt_expt.fitting.dipole_fitting import DipoleFitting
from deepmd.pt_expt.fitting.polarizability_fitting import PolarFitting

from .l2_fitting import DPA4L2PolarFitting
from .linear_fitting import DPA4L1LinearDipoleFitting, DPA4LinearPolarFitting
from .tensor_features import install_tensor_feature_patch

ALPHA_VOLUME_FACTOR = 90.4756 / (2.0 * math.pi)


def build_native_heads(config, descriptor, type_map):
    """Create tensor modules and validate representation/type selections."""
    install_tensor_feature_patch()
    heads, scales = [], []
    alpha_constraint = {"positive_definite": False, "eigenvalue_floor": 1e-6}
    for name, cls in (("dipole", DipoleFitting), ("polarizability", PolarFitting)):
        block = copy.deepcopy(config.get(name))
        if block is None:
            heads.append(None)
            scales.append(1.0)
            continue
        enabled = block.pop("enabled", True)
        if not isinstance(enabled, bool):
            raise TypeError(f"tensor_fitting.{name}.enabled must be boolean")
        if not enabled:
            heads.append(None)
            scales.append(1.0)
            continue
        representation = block.pop("representation", "native")
        allowed = (
            {"native", "equivariant_linear"}
            if name == "dipole"
            else {"native", "explicit_l2", "equivariant_linear_l2", "mace_linear"}
        )
        if representation not in allowed:
            raise ValueError(f"Unknown {name} tensor representation {representation!r}")
        explicit_l2 = representation == "explicit_l2"
        linear = representation in {
            "equivariant_linear",
            "equivariant_linear_l2",
            "mace_linear",
        }
        needs_l2 = (
            explicit_l2
            or representation == "equivariant_linear_l2"
            or (
                representation == "mace_linear"
                and "2e" in block.get("alpha_irreps", "0e+1o+2e")
            )
        )
        needs_vector = (
            name == "dipole"
            or representation == "native"
            or (
                representation == "mace_linear"
                and "1o" in block.get("alpha_irreps", "0e+1o+2e")
            )
        )
        degree = 2 if needs_l2 else int(needs_vector)
        if descriptor.node_readout_lmax < degree:
            raise ValueError(f"Tensor fitting requires final node lmax >= {degree}")
        scale = block.pop("output_scale", 1.0)
        if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"tensor_fitting.{name}.output_scale must be positive")
        if name == "polarizability":
            alpha_constraint = {
                "positive_definite": block.pop("positive_definite", False),
                "eigenvalue_floor": block.pop("eigenvalue_floor", 1e-6),
            }
            if not isinstance(alpha_constraint["positive_definite"], bool):
                raise TypeError("polarizability.positive_definite must be boolean")
            floor = alpha_constraint["eigenvalue_floor"]
            if isinstance(floor, bool) or not math.isfinite(floor) or floor <= 0:
                raise ValueError("polarizability.eigenvalue_floor must be positive")
        ntypes = descriptor.get_ntypes()
        selected = block.pop("sel_type", None)
        selected = [selected] if isinstance(selected, int) else selected
        excluded = set(block.pop("exclude_types", []))
        if selected is not None:
            if any(t not in range(ntypes) for t in selected):
                raise ValueError(f"tensor_fitting.{name}.sel_type is out of range")
            excluded.update(set(range(ntypes)) - set(selected))
        if any(t not in range(ntypes) for t in excluded):
            raise ValueError(f"tensor_fitting.{name}.exclude_types is out of range")
        common = dict(
            ntypes=ntypes,
            dim_descrpt=descriptor.get_dim_out(),
            mixed_types=descriptor.mixed_types(),
            type_map=copy.deepcopy(type_map),
            exclude_types=sorted(excluded),
        )
        if linear:
            # 归一化器会填入历史默认值；只接受这些默认占位值或空 neuron。
            for key, default in (
                ("neuron", [120, 120, 120]),
                ("activation_function", "tanh"),
                ("resnet_dt", True),
            ):
                value = block.pop(key, default)
                if value != default and not (key == "neuron" and value == []):
                    raise ValueError(
                        f"{key} is an MLP-only option for {representation}"
                    )
            if name == "polarizability":
                for key, default in (
                    ("fit_diag", True),
                    ("shift_diag", True),
                    ("scale", 1.0),
                ):
                    if block.pop(key, default) != default:
                        raise ValueError(
                            f"{key} is only supported by native PolarFitting"
                        )
            allowed_options = {"precision", "seed"}
            if name == "polarizability":
                allowed_options |= {
                    "alpha_irreps",
                    "alpha_1o_linear_w_pos",
                    "scalar_bias",
                }
            if unknown := set(block) - allowed_options:
                raise ValueError(f"Unknown {representation} options: {sorted(unknown)}")
            options = dict(
                channels=descriptor.channels, exclude_types=sorted(excluded), **block
            )
            head = (
                DPA4L1LinearDipoleFitting(**options)
                if name == "dipole"
                else DPA4LinearPolarFitting(representation=representation, **options)
            )
        elif explicit_l2:
            for key, default in (
                ("fit_diag", True),
                ("shift_diag", True),
                ("scale", 1.0),
            ):
                if block.pop(key, default) != default:
                    raise ValueError(f"{key} is only supported by native PolarFitting")
            head = DPA4L2PolarFitting(channels=descriptor.channels, **common, **block)
        else:
            head = cls(embedding_width=descriptor.channels, **common, **block)
        heads.append(head)
        scales.append(float(scale))
    return heads, scales, alpha_constraint


def evaluate_native_head(
    head,
    features,
    atype,
    basis,
    mask,
    output_scale,
    key,
    *,
    positive_definite=False,
    eigenvalue_floor=1e-6,
    tensor_l2=None,
    vector=None,
):
    """Apply masks after fitting, including the native polar isotropic shift."""
    valid = atype >= 0
    if mask is not None:
        valid = valid & mask.reshape(-1)
    for excluded in head.exclude_types:
        valid = valid & (atype != excluded)
    kwargs = {"tensor_l2": tensor_l2} if isinstance(head, DPA4L2PolarFitting) else {}
    if isinstance(head, (DPA4L1LinearDipoleFitting, DPA4LinearPolarFitting)):
        kwargs = {"vector": vector}
        if isinstance(head, DPA4LinearPolarFitting):
            kwargs["tensor_l2"] = tensor_l2
    result = head.call_graph(features, atype.clamp_min(0), gr=basis, **kwargs)[key]
    if positive_definite:
        if key != "polarizability":
            raise ValueError("The positive-definite transform requires polarizability")
        # 原生输出作为协变因子；先构造 Gram 矩阵，再施加输出尺度和正定下界。
        result = output_scale * (result @ result.transpose(-1, -2))
        result = result + eigenvalue_floor * torch.eye(
            3, dtype=result.dtype, device=result.device
        )
    else:
        result = result * output_scale
    valid = valid.reshape((-1,) + (1,) * (result.ndim - 1))
    return result * valid
