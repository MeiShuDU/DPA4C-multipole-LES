"""Check plugin discovery from fresh interpreters, including direct imports."""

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
        "deepmd_lr.model.lr_model",
    ],
)
def test_first_import(module):
    code = (
        f"import {module}\n"
        "from deepmd.pt_expt.model.model import BaseModel\n"
        "from deepmd_dpa4_les.model import DPA4LESModel\n"
        "from deepmd.utils.argcheck import model_args_plugin\n"
        "assert BaseModel.get_class_by_type('dpa4_les') is DPA4LESModel\n"
        "assert BaseModel.get_class_by_type('dp_lr') is not DPA4LESModel\n"
        "assert model_args_plugin.get_argument('dpa4_les') is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-4000:]
