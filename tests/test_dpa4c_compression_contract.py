"""Compression remains inference-only and owns an ephemeral moment-table cache."""

import pytest
import torch
from deepmd.kernels.cuda.dpa4c import graph_compress
from deepmd.pt_expt.utils.env import GLOBAL_PT_FLOAT_PRECISION
from test_dpa4c_moment_table import build_model
from test_model import frame

from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast
from deepmd_dpa4_les.dpa4c_readout import capture_dpa4c_moments


def test_dpa4c_readout_can_be_constructed_before_compression():
    model = build_model()
    assert model.dpa4c_readout is not None
    assert model._compressed_moment_table is None
    assert model.training is False


def test_compression_requires_the_compiled_operator(monkeypatch):
    model = build_model()
    monkeypatch.setattr(graph_compress, "op_available", lambda: False)
    with pytest.raises(RuntimeError, match="compression needs the compiled operator"):
        model.enable_compression()


def test_compressed_dispatch_preserves_fitting_precision_and_moments(monkeypatch):
    model = build_model(descriptor_precision="float32")
    descriptor = model.atomic_model.descriptor
    coord, atype, cell = frame()
    graph = build_neighbor_graph_fast(
        coord.float(), atype, cell.float(), descriptor.get_rcut(),
        method="dense", with_csr=True,
    )
    descriptor.compress = True
    model._compressed_moment_table_stride = 0.03
    table = model._get_compressed_moment_table()
    assert model._get_compressed_moment_table() is table
    called = []

    def compressed_descriptor(desc, input_graph, types, spin):
        assert desc is descriptor and input_graph is graph and spin is None
        called.append(True)
        return torch.zeros(types.numel(), desc.get_dim_out(), dtype=torch.float32)

    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setattr(graph_compress, "op_available", lambda: True)
    monkeypatch.setattr(graph_compress, "dpa4c_graph_compress", compressed_descriptor)
    with capture_dpa4c_moments(descriptor, moment_table=table) as capture:
        scalar, _ = descriptor.call_graph(graph, atype.flatten())
    assert called == [True]
    assert scalar is capture["scalar"]
    assert scalar.dtype == GLOBAL_PT_FLOAT_PRECISION
    torch.testing.assert_close(capture["moments"], table(graph, atype.flatten()))
