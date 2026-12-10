"""Imported automatically by DeePMD-kit's ``deepmd.pt_expt`` entry point."""

# Load the dependency first so either entry-point discovery order is valid.
from deepmd_lr import register as _lr_register  # noqa: F401

from .tensor_features import install_tensor_feature_patch

install_tensor_feature_patch()

from . import argcheck as _argcheck  # noqa: E402, F401
from . import dpa4c_model as _dpa4c_model  # noqa: E402, F401
from . import model as _model  # noqa: E402, F401
from . import polar_model as _polar_model  # noqa: E402, F401
from .alpha_training import install_alpha_training_patch  # noqa: E402
from .native_schedule import install_native_schedule_patch  # noqa: E402

install_native_schedule_patch()
install_alpha_training_patch()
