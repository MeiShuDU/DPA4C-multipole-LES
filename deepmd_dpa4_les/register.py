"""Register DPA4(C)-LES without importing the legacy deepmd-lr package."""

from ._runtime import charge as _charge  # noqa: F401  register charge fitting
from ._runtime.compress import install as _install_compression
from ._runtime.ema_default import install as _install_ema_defaults
from .tensor_features import install_tensor_feature_patch

# Install shared DeePMD seams before the model and schema modules register.
_install_ema_defaults()
_install_compression()
install_tensor_feature_patch()

from . import argcheck as _argcheck  # noqa: E402, F401
from . import dpa4c_model as _dpa4c_model  # noqa: E402, F401
from . import model as _model  # noqa: E402, F401
from . import polar_model as _polar_model  # noqa: E402, F401
from .alpha_training import install_alpha_training_patch  # noqa: E402
from .native_schedule import install_native_schedule_patch  # noqa: E402

install_native_schedule_patch()
install_alpha_training_patch()
