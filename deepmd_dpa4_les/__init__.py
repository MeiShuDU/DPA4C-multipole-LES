"""DPA4-LES plugin registered by the backend entry point."""

__version__ = "0.1.0"
MODEL_TYPE = "dpa4_les"

# Finish entry-point registration before any plugin submodule imports the backend.
import deepmd.pt_expt  # noqa: E402, F401
