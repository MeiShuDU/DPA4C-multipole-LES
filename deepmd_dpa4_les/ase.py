"""Full-forward ASE inference with the LES kernel's boundary selection."""

import numpy as np
from deepmd_lr.ase import LongRangeCalculator as ReferenceCalculator


class LongRangeCalculator(ReferenceCalculator):
    """Select periodic or isolated LES before the reference boundary checks."""

    def _check_pbc(self, atoms):
        if getattr(self.model, "uses_multipole_les", False):
            self.model.adapt_long_range(np.asarray(atoms.get_cell()), atoms.pbc)
        return super()._check_pbc(atoms)
