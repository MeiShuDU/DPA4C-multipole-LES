"""Coordinate and symmetric-strain finite differences for production checkpoints."""

import argparse
import json

import torch
from ase.io import read

from deepmd_dpa4_les.nvalchemi import build_evaluator

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("structure")
parser.add_argument(
    "--step",
    type=float,
    default=0.002,
    help="Mixed precision needs a finite-difference step above float32 noise",
)
args = parser.parse_args()
atoms = read(args.structure)
evaluator = build_evaluator(
    args.checkpoint, atoms, device="cuda:0", compute_virial=True
)
model, atype, box = evaluator.model, evaluator._atype.reshape(1, -1), evaluator._cell
coord = torch.tensor(atoms.positions[None], dtype=torch.float64, device="cuda:0")
with torch.enable_grad():
    base = model(coord, atype, box=box)
force = base["force"].detach()
virial = base["virial"].reshape(3, 3).detach()
h = args.step
force_errors = []
for atom, axis in ((0, 0), (15, 1), (50, 2), (100, 0), (191, 2)):
    plus, minus = coord.clone(), coord.clone()
    plus[0, atom, axis] += h
    minus[0, atom, axis] -= h
    with torch.enable_grad():
        ep = model(plus, atype, box=box)["energy"].detach()
        em = model(minus, atype, box=box)["energy"].detach()
    fd = float((-(ep - em) / (2 * h)).cpu())
    pred = float(force[0, atom, axis].cpu())
    force_errors.append(
        {
            "atom": atom,
            "axis": axis,
            "analytic": pred,
            "finite_difference": fd,
            "abs_error": abs(pred - fd),
            "rel_error": abs(pred - fd) / max(abs(fd), 1e-12),
        }
    )
virial_errors = []
for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2)):
    strain = torch.zeros((3, 3), dtype=torch.float64, device="cuda:0")
    if a == b:
        strain[a, a] = h
    else:
        strain[a, b] = strain[b, a] = h / 2
    plus, minus = (
        torch.eye(3, dtype=torch.float64, device="cuda:0") + strain,
        torch.eye(3, dtype=torch.float64, device="cuda:0") - strain,
    )
    cp, cm = coord @ plus.T, coord @ minus.T
    hp, hm = box @ plus.T, box @ minus.T
    with torch.enable_grad():
        ep = model(cp, atype, box=hp)["energy"].detach()
        em = model(cm, atype, box=hm)["energy"].detach()
    fd = float((-(ep - em) / (2 * h)).cpu())
    pred = float(virial[a, b].cpu())
    virial_errors.append(
        {
            "component": f"{a}{b}",
            "analytic": pred,
            "finite_difference": fd,
            "abs_error": abs(pred - fd),
            "rel_error": abs(pred - fd) / max(abs(fd), 1e-12),
        }
    )
result = {
    "checkpoint": args.checkpoint,
    "structure": args.structure,
    "atoms": len(atoms),
    "step": h,
    "force": force_errors,
    "virial": virial_errors,
    "max_force_abs_error": max(x["abs_error"] for x in force_errors),
    "max_virial_abs_error": max(x["abs_error"] for x in virial_errors),
}
print(json.dumps(result, indent=2), flush=True)
