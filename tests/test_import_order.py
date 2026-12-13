"""Check clean DPA4-LES discovery without the legacy deepmd-lr entry point."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "deepmd_dpa4_les",
        "deepmd_dpa4_les.model",
        "deepmd_dpa4_les.argcheck",
        "deepmd_dpa4_les.register",
        "deepmd_dpa4_les.nvalchemi",
    ],
)
def test_first_import_without_deepmd_lr(module):
    code = f"""
import importlib.abc
import importlib.metadata as metadata
import sys
class BlockLegacyDeepmdLR(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "deepmd_lr" or fullname.startswith("deepmd_lr."):
            raise ModuleNotFoundError("legacy deepmd-lr import blocked", name=fullname)
sys.meta_path.insert(0, BlockLegacyDeepmdLR())
original_entry_points = metadata.entry_points
def entry_points_without_deepmd_lr(*args, **kwargs):
    result = original_entry_points(*args, **kwargs)
    group = kwargs.get("group")
    if group == "deepmd.pt_expt":
        return [ep for ep in result if ep.name != "deepmd_lr"]
    if group is None and hasattr(result, "items"):
        return {{
            key: [ep for ep in values if not (
                key == "deepmd.pt_expt" and ep.name == "deepmd_lr"
            )]
            for key, values in result.items()
        }}
    return result
metadata.entry_points = entry_points_without_deepmd_lr
import {module}
import sys
from deepmd.pt_expt.model.model import BaseModel
from deepmd_dpa4_les.model import DPA4LESModel
from deepmd_dpa4_les.dpa4c_model import DPA4CReadoutModel
from deepmd.utils.argcheck import model_args_plugin
assert not any(
    name == "deepmd_lr" or name.startswith("deepmd_lr.") for name in sys.modules
)
assert BaseModel.get_class_by_type("dpa4_les") is DPA4LESModel
assert BaseModel.get_class_by_type("dp_lr_dpa4c_readout") is DPA4CReadoutModel
assert BaseModel.get_class_by_type("dpa4c_les") is DPA4CReadoutModel
assert model_args_plugin.get_argument("dpa4_les") is not None
assert model_args_plugin.get_argument("dpa4c_les") is not None
"""
    # Keep the subprocess completely fresh so Python's module cache cannot hide
    # accidental dependency imports.
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-4000:]
