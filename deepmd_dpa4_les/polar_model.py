"""通过原生张量训练流程连接 DPA4 l=0+l=2，不计算能量或 LES。"""

import copy

import torch
from deepmd.dpmodel.atomic_model.dp_atomic_model import DPAtomicModel
from deepmd.dpmodel.descriptor.dpa4 import _graph_from_padded_nlist
from deepmd.dpmodel.model.dp_model import DPModelCommon
from deepmd.dpmodel.model.model_factory import get_model_components
from deepmd.pt_expt.descriptor import BaseDescriptor
from deepmd.pt_expt.fitting import BaseFitting
from deepmd.pt_expt.model.make_model import make_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.pt_expt.model.polar_model import PolarModel

from .polar_fitting import DPA4PolarFitting


class DPA4PolarAtomicModel(DPAtomicModel):
    """保留标准邻居图、输出掩码与统计，仅替换图上的张量读出。"""

    base_descriptor_cls = BaseDescriptor
    base_fitting_cls = BaseFitting

    def __init__(self, descriptor, fitting, type_map, **kwargs):
        if not isinstance(fitting, DPA4PolarFitting):
            raise TypeError("DPA4PolarAtomicModel requires DPA4PolarFitting")
        if not hasattr(descriptor, "call_graph_with_tensor_features"):
            raise TypeError("dpa4_polar requires a DPA4 tensor-feature descriptor")
        if descriptor.node_readout_lmax < 2:
            raise ValueError("dpa4_polar requires final node lmax >= 2")
        super().__init__(descriptor, fitting, type_map, **kwargs)

    def forward_atomic(
        self,
        extended_coord,
        extended_atype,
        nlist,
        mapping=None,
        fparam=None,
        aparam=None,
        comm_dict=None,
        charge_spin=None,
    ):
        """原生 polar 默认使用 nlist lower，转换为 DPA4 同一局部图。"""
        if comm_dict is not None:
            raise NotImplementedError("dpa4_polar nlist lower is single-rank only")
        nf, nloc, _ = nlist.shape
        coord = extended_coord.reshape(nf, -1, 3).to(
            dtype=getattr(torch, self.descriptor.compute_precision)
        )
        graph, atype = _graph_from_padded_nlist(coord, extended_atype, nlist, mapping)
        result = self.forward_atomic_graph(
            graph, atype, fparam=fparam, aparam=aparam, charge_spin=charge_spin
        )
        return {key: value.reshape(nf, nloc, 3, 3) for key, value in result.items()}

    def forward_atomic_graph(
        self,
        graph,
        atype,
        fparam=None,
        aparam=None,
        charge_spin=None,
        spin=None,
        comm_dict=None,
    ):
        if spin is not None or fparam is not None or aparam is not None:
            raise NotImplementedError(
                "dpa4_polar supports geometry and atom types only"
            )
        features = self.descriptor.call_graph_with_tensor_features(
            graph,
            atype,
            comm_dict=comm_dict,
            charge_spin=charge_spin,
            include_vector=False,
            include_tensor_l2=True,
        )
        return self.fitting_net.call_graph(
            features.scalar, atype, tensor_l2=features.tensor_l2
        )

    def apply_out_stat(self, ret, atype):
        """只加元素平均迹对应的标量偏置，保持旋转协变。"""
        if self.fitting_net.shift_diag:
            bias, _ = self._fetch_out_stat(["polarizability"])
            scalar = bias["polarizability"].diagonal(dim1=-2, dim2=-1).mean(-1)
            alpha = ret["polarizability"]
            ret["polarizability"] = alpha + scalar[atype, None, None] * torch.eye(
                3, device=alpha.device, dtype=alpha.dtype
            )
        return ret


_DPA4PolarModel = make_model(DPA4PolarAtomicModel, T_Bases=(BaseModel,))


@BaseModel.register("dpa4_polar")
class DPA4PolarModel(DPModelCommon, _DPA4PolarModel):
    """独立极化率模型，与原生 PolarModel 使用同一公开输出协议。"""

    def __init__(self, *args, **kwargs):
        DPModelCommon.__init__(self)
        _DPA4PolarModel.__init__(self, *args, **kwargs)

    forward = PolarModel.forward
    forward_lower = PolarModel.forward_lower
    translated_output_def = PolarModel.translated_output_def

    @classmethod
    def get_model(cls, model_params):
        data = copy.deepcopy(model_params)
        data.pop("type", None)
        for key in ("long_range", "spin", "modifier", "use_srtab", "lora"):
            if data.get(key) is not None:
                raise ValueError(f"dpa4_polar does not support {key}")
        data.setdefault("descriptor", {}).setdefault("type", "dpa4")
        data.setdefault("fitting_net", {}).setdefault("type", "dpa4_polar")
        if data["descriptor"]["type"] not in {"dpa4", "DPA4", "sezm", "SeZM"}:
            raise ValueError("dpa4_polar requires a DPA4 descriptor")
        if data["fitting_net"]["type"] != "dpa4_polar":
            raise ValueError("dpa4_polar requires fitting_net.type=dpa4_polar")
        descriptor, fitting, _ = get_model_components(
            data,
            descriptor_base=BaseDescriptor,
            fitting_base=BaseFitting,
            backend_name="pt_expt",
        )
        return cls(
            descriptor=descriptor,
            fitting=fitting,
            type_map=data["type_map"],
            atom_exclude_types=data.get("atom_exclude_types", []),
            pair_exclude_types=data.get("pair_exclude_types", []),
        )

    def serialize(self):
        data = super().serialize()
        data["type"] = "dpa4_polar"
        return data
