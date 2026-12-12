"""Full-forward ASE inference with the LES kernel's boundary selection."""

import numpy as np

from deepmd_dpa4_les._runtime.ase import (
    LongRangeCalculator as _LongRangeCalculator,
)
from deepmd_dpa4_les._runtime.ase import (
    load_model,
    select_neighbor_graph_method,
)

__all__ = ["LongRangeCalculator", "load_model", "select_neighbor_graph_method"]


class LongRangeCalculator(_LongRangeCalculator):
    """Select periodic or isolated LES before the calculator boundary checks."""

    def _check_pbc(self, atoms):
        if getattr(self.model, "uses_multipole_les", False):
            self.model.adapt_long_range(np.asarray(atoms.get_cell()), atoms.pbc)
        return super()._check_pbc(atoms)
