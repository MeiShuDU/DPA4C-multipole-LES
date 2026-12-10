"""Audit proper/improper transformations before and after activating DPA4 residuals.

Run from the patch directory in the DPA4 environment with CPU thread limits.
This uses the smoke-test fixture, not a fitted production checkpoint.
"""

# ruff: noqa: E402
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from deepmd.pt_expt.model import get_model
from test_linear_readout import linear_config
from test_model import frame
from test_native_tensor import activate_backbone
from test_tensor_features import graph_features, rotation

from deepmd_dpa4_les.l2_fitting import l2_to_cartesian

results = []
for active in [False, True]:
    config = linear_config()
    model = get_model(config).eval()
    if active:
        model = activate_backbone(model)
    r, types, cell = frame()
    desc = model.atomic_model.descriptor
    features = graph_features(desc, r, types, cell)
    original = model(r, types, box=cell)
    for improper in [False, True]:
        R = (-1 if improper else 1) * rotation(0)
        new_cell = (-cell if improper else cell) @ R.T
        rotated = graph_features(desc, r @ R.T, types, new_cell)
        predicted = model(r @ R.T, types, box=new_cell)
        expected = dict(
            scalar=features.scalar,
            vector=features.vector @ R.T,
            tensor_l2=R @ l2_to_cartesian(features.tensor_l2) @ R.T,
        )
        actual = dict(
            scalar=rotated.scalar,
            vector=rotated.vector,
            tensor_l2=l2_to_cartesian(rotated.tensor_l2),
        )
        features_error = {
            k: float((actual[k] - v).detach().abs().max()) for k, v in expected.items()
        }
        expected_outputs = {
            k: original[k] @ R.T
            for k in ("permanent_dipole", "induced_dipole", "dipole", "force")
        }
        expected_outputs.update(
            energy=original["energy"],
            energy_short_range=original["energy_short_range"],
            charge=original["charge"],
            polarizability=R @ original["polarizability"] @ R.T,
        )
        errors = {
            k: float((predicted[k] - v).detach().abs().max())
            for k, v in expected_outputs.items()
        }
        results.append(
            dict(
                activated_residuals=active,
                improper=improper,
                features_max_abs_error=features_error,
                outputs_max_abs_error=errors,
            )
        )
print(json.dumps(results, indent=2))
with open("smoke_linear_readout/backbone_reflection_audit.json", "w") as f:
    json.dump(results, f, indent=2)
