"""DPA4 标量与 l=2 特征的独立极化率读出。"""

import copy

import numpy as np
import torch
from deepmd.dpmodel.output_def import FittingOutputDef, OutputVariableDef
from deepmd.pt_expt.fitting import BaseFitting
from deepmd.utils.version import check_version_compatibility

from .linear_fitting import DPA4LinearPolarFitting


@BaseFitting.register("dpa4_polar")
class DPA4PolarFitting(torch.nn.Module, BaseFitting):
    """仅预测对称原子张量；元素偏置为各向同性，不引入 LES 响应。"""

    def __init__(
        self,
        ntypes,
        dim_descrpt,
        type_map,
        mixed_types=True,
        precision="float64",
        seed=19,
        shift_diag=True,
        exclude_types=(),
    ):
        super().__init__()
        if not mixed_types:
            raise ValueError("dpa4_polar requires a mixed-type DPA4 descriptor")
        if len(type_map) != ntypes or len(set(type_map)) != ntypes:
            raise ValueError("type_map must contain ntypes unique names")
        if not isinstance(shift_diag, bool):
            raise TypeError("shift_diag must be boolean")
        self.ntypes = ntypes
        self.dim_descrpt = dim_descrpt
        self.type_map = list(type_map)
        self.shift_diag = shift_diag
        self.precision = precision
        self.seed = seed
        self.head = DPA4LinearPolarFitting(
            channels=dim_descrpt, precision=precision, seed=seed, scalar_bias=False
        )
        self.type_bias = torch.nn.Parameter(
            torch.zeros(ntypes, dtype=getattr(torch, precision)),
            requires_grad=shift_diag,
        )
        self.reinit_exclude(exclude_types)

    def output_def(self):
        return FittingOutputDef(
            [
                OutputVariableDef(
                    "polarizability",
                    [3, 3],
                    reducible=True,
                    r_differentiable=False,
                    c_differentiable=False,
                )
            ]
        )

    def forward(
        self,
        descriptor,
        atype,
        gr=None,
        g2=None,
        h2=None,
        fparam=None,
        aparam=None,
        *,
        tensor_l2=None,
    ):
        """拒绝缺失张量特征的调用，避免误用普通 polar 的旋转矩阵。"""
        if tensor_l2 is None:
            raise ValueError("dpa4_polar requires named DPA4 tensor_l2 features")
        if fparam is not None or aparam is not None:
            raise NotImplementedError("dpa4_polar does not accept fparam/aparam")
        if descriptor.ndim != 2 or atype.ndim != 1:
            raise ValueError("dpa4_polar fitting expects flat graph node inputs")
        ret = self.head.call_graph(descriptor, atype, tensor_l2=tensor_l2)
        alpha = ret["polarizability"]
        if self.shift_diag:
            alpha = alpha + self.type_bias[atype, None, None] * torch.eye(
                3, dtype=alpha.dtype, device=alpha.device
            )
        valid = atype >= 0
        for excluded in self.exclude_types:
            valid = valid & (atype != excluded)
        return {"polarizability": alpha * valid[:, None, None]}

    call_graph = forward

    def get_type_map(self):
        return list(self.type_map)

    def change_type_map(self, type_map, model_with_new_type_stat=None):
        """支持已有元素的重新排列；新增元素需要重新建立训练分支。"""
        if len(type_map) != self.ntypes or set(type_map) != set(self.type_map):
            raise NotImplementedError("dpa4_polar only supports type-map permutations")
        remap = [self.type_map.index(name) for name in type_map]
        excluded_names = {self.type_map[t] for t in self.exclude_types}
        with torch.no_grad():
            self.type_bias.copy_(self.type_bias[remap].clone())
        self.type_map = list(type_map)
        self.reinit_exclude(
            [i for i, name in enumerate(type_map) if name in excluded_names]
        )

    def reinit_exclude(self, exclude_types=()):
        excluded = list(exclude_types)
        if any(
            isinstance(t, bool) or not isinstance(t, int) or t not in range(self.ntypes)
            for t in excluded
        ):
            raise ValueError("exclude_types must contain valid integer type indices")
        self.exclude_types = sorted(set(excluded))

    def get_sel_type(self):
        return [i for i in range(self.ntypes) if i not in self.exclude_types]

    def get_dim_fparam(self):
        return 0

    def get_dim_aparam(self):
        return 0

    def has_default_fparam(self):
        return False

    def get_default_fparam(self):
        return None

    def compute_input_stats(self, *args, **kwargs):
        """没有额外输入参数；描述符与输出统计由原子模型管理。"""

    def get_param_stats(self):
        return {}

    def compute_output_stats(self, *args, **kwargs):
        raise NotImplementedError("output statistics belong to the atomic model")

    def serialize(self):
        return {
            "type": "dpa4_polar",
            "@version": 1,
            "ntypes": self.ntypes,
            "dim_descrpt": self.dim_descrpt,
            "type_map": self.get_type_map(),
            "mixed_types": True,
            "precision": self.precision,
            "seed": self.seed,
            "shift_diag": self.shift_diag,
            "exclude_types": self.exclude_types.copy(),
            "head": self.head.serialize(),
            "@variables": {"type_bias": self.type_bias.detach().cpu().numpy().copy()},
        }

    @classmethod
    def deserialize(cls, data):
        data = copy.deepcopy(data)
        check_version_compatibility(data.pop("@version"), 1, 1)
        if data.pop("type") != "dpa4_polar":
            raise ValueError("not a dpa4_polar fitting record")
        head = data.pop("head")
        variables = data.pop("@variables")
        result = cls(**data)
        restored = DPA4LinearPolarFitting.deserialize(head)
        # 不接受内部读出配置被替换或通道数不一致的序列化记录。
        if restored.config != result.head.config:
            raise ValueError("inconsistent dpa4_polar head configuration")
        result.head.load_state_dict(restored.state_dict(), strict=True)
        value = torch.as_tensor(
            np.asarray(variables["type_bias"]), dtype=result.type_bias.dtype
        )
        if value.shape != result.type_bias.shape:
            raise ValueError("invalid dpa4_polar type_bias shape")
        with torch.no_grad():
            result.type_bias.copy_(value)
        return result
