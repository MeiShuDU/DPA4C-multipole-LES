"""Opt-in DPA4 tensor interfaces installed at runtime, without source edits.

The Cartesian maps in this module are verified for dpmodel/pt_expt.
The separate legacy pt backend uses a different packed convention.
"""

from dataclasses import dataclass
from typing import Any

import array_api_compat
from deepmd.dpmodel.common import get_xp_precision
from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4


@dataclass(frozen=True)
class DPA4TensorFeatures:
    """Named graph outputs; the flat node axis contains owned atoms only."""

    scalar: Any  # (N, C), after the scalar readout
    vector: Any = None  # (N, C, 3), Cartesian l=1 before scalar readout
    tensor_l2: Any = None  # (N, C, 5), backend-specific real SH components
    convention: str = "dpmodel"


def _check_degree(descriptor, vector, tensor_l2):
    required = 2 if tensor_l2 else int(vector)
    if descriptor.node_readout_lmax < required:
        raise ValueError(f"DPA4 tensor features require final node lmax >= {required}")


def _call_graph_with_tensor_features(
    self,
    graph,
    atype,
    type_embedding=None,
    comm_dict=None,
    spin=None,
    charge_spin=None,
    *,
    include_vector=True,
    include_tensor_l2=True,
):
    """Return named scalar/l=1/l=2 outputs from exactly one DPA4 trunk pass."""
    _check_degree(self, include_vector, include_tensor_l2)
    charge_spin = self._canonicalize_charge_spin(
        charge_spin, nf=graph.n_node.shape[0], ref=graph.edge_vec
    )
    scalar, packed = self._run_graph(
        graph,
        atype,
        nf=graph.n_node.shape[0],
        charge_spin=charge_spin,
        spin=spin,
        comm_dict=comm_dict,
    )
    xp = array_api_compat.array_namespace(scalar)
    dtype = get_xp_precision(xp, "global")
    vector, tensor_l2 = None, None
    if include_vector:
        # dpmodel 的 packed l=1 为 (-y, -z, x)，不能套用旧 pt 的映射。
        vector = xp.stack(
            [packed[:, 3, 0, :], -packed[:, 1, 0, :], -packed[:, 2, 0, :]],
            axis=-1,
        )
        vector = xp.astype(vector, dtype)
    if include_tensor_l2:
        tensor_l2 = xp.permute_dims(packed[:, 4:9, 0, :], (0, 2, 1))
        tensor_l2 = xp.astype(tensor_l2, dtype)
    return DPA4TensorFeatures(
        scalar=xp.reshape(scalar, (atype.shape[0], self.channels)),
        vector=vector,
        tensor_l2=tensor_l2,
    )


def install_tensor_feature_patch():
    """Install idempotently on dpmodel; pt_expt inherits these methods."""
    if getattr(DescrptDPA4.call_graph, "_les_tensor_patch", False):
        return
    original = DescrptDPA4.call_graph

    def call_graph(self, *args, return_vector_basis=False, **kwargs):
        if not return_vector_basis:
            return original(self, *args, **kwargs)
        outputs = self.call_graph_with_tensor_features(
            *args, include_vector=True, include_tensor_l2=False, **kwargs
        )
        return outputs.scalar, outputs.vector

    # 不改变默认两返回值接口；新增高阶特征通过独立的命名接口提供。
    call_graph.__name__ = "call_graph"
    call_graph.__doc__ = original.__doc__
    call_graph._les_tensor_patch = True
    DescrptDPA4.call_graph = call_graph
    DescrptDPA4.call_graph_with_tensor_features = _call_graph_with_tensor_features
