"""Exercise the actual checkpoint-to-nvalchemi entry point."""

import argparse

from ase.io import read
from deepmd_lr.nvalchemi import build_evaluator

import deepmd_dpa4_les  # noqa: F401
from deepmd_dpa4_les.nvalchemi import install_nvalchemi_patch

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("structure")
parser.add_argument(
    "--unpatched",
    action="store_true",
    help="Reproduce the original scalar-driver limitation",
)
args = parser.parse_args()
if not args.unpatched:
    install_nvalchemi_patch()
atoms = read(args.structure)
evaluator = build_evaluator(args.checkpoint, atoms, devices=["cuda:0"])
energy, forces = evaluator(atoms.positions)
print(energy, forces.norm().item())
