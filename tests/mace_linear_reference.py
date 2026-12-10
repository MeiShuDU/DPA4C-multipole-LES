# ruff: noqa: B905
"""Run the real MACE-LES readouts in their originating Python environment."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

# Older e3nn stores trusted angular constants containing Python slices.
torch.serialization.add_safe_globals([slice])

from e3nn import o3  # noqa: E402
from e3nn.io import CartesianTensor  # noqa: E402
from mace.modules.blocks import LinearReadoutBlock  # noqa: E402
from mace.modules.extensions import _copy_mace_readout, _copy_mace_readout_tp  # noqa: E402
from mace.tools.torch_tools import spherical_to_cartesian  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    data = np.load(args.input)
    torch.set_default_dtype(torch.float64)
    c = data["scalar"].shape[1]
    irreps = o3.Irreps(f"{c}x0e + {c}x1o + {c}x2e")
    template = LinearReadoutBlock(irreps)
    dipole = _copy_mace_readout(template, change_irrep_out="1x1o").double()
    direct = _copy_mace_readout(template, change_irrep_out="1x0e + 1x2e").double()
    isotropic = _copy_mace_readout(template).double()
    dyadic = _copy_mace_readout_tp(
        template,
        use_nonlinear_readout=False,
        make_w_pos=bool(data["positive_weights"]),
    ).double()
    with torch.no_grad():
        dipole.linear.weight.copy_(torch.from_numpy(data["dipole.weight"]))
        for _, instruction, view in direct.linear.weight_views(yield_instruction=True):
            key = "scalar_weight" if instruction.i_in == 0 else "tensor_weight"
            view.copy_(torch.from_numpy(data["alpha." + key]).reshape_as(view))
        isotropic.linear.weight.copy_(torch.from_numpy(data["alpha.isotropic_weight"]))
        for _, instruction, view in dyadic.linear.weight_views(yield_instruction=True):
            # MACE also allocates an unused l=2 -> l=2 map in the dyadic branch.
            if instruction.i_in in (0, 1):
                key = (
                    "dyadic_scalar_weight"
                    if instruction.i_in == 0
                    else "dyadic_vector_weight"
                )
                view.copy_(torch.from_numpy(data["alpha." + key]))
        dyadic.scalar_to_weight_1o.weight.copy_(
            torch.from_numpy(data["alpha.scalar_to_weight.weight"])
        )
        dyadic.scalar_to_weight_1o.bias.copy_(
            torch.from_numpy(data["alpha.scalar_to_weight.bias"])
        )
    s = torch.from_numpy(data["scalar"]).requires_grad_(True)
    v = torch.from_numpy(data["vector"]).requires_grad_(True)
    t = torch.from_numpy(data["tensor_l2"]).requires_grad_(True)
    cart = torch.einsum("nck,kij->ncij", t, torch.from_numpy(data["dpmodel_basis"]))
    basis = CartesianTensor("ij=ji").reduced_tensor_products().change_of_basis
    spherical_l2 = torch.einsum("ncij,kij->nck", cart, basis[1:])
    x = torch.cat((s, v.flatten(1), spherical_l2.flatten(1)), dim=-1)
    outputs = dict(
        dipole=dipole(x),
        direct=spherical_to_cartesian(direct(x), basis),
        isotropic=isotropic(x)[:, :, None] * torch.eye(3),
        dyadic=dyadic(x),
    )
    outputs["alpha"] = outputs["direct"] + outputs["isotropic"] + outputs["dyadic"]
    loss = outputs["dipole"].square().sum() + outputs["alpha"].square().sum()
    grads = torch.autograd.grad(loss, (s, v, t))
    arrays = {key: value.detach().numpy() for key, value in outputs.items()}
    arrays.update(
        {
            "grad_" + key: value.numpy()
            for key, value in zip(("scalar", "vector", "tensor_l2"), grads)
        }
    )
    np.savez(args.output, **arrays)
    files = [inspect.getfile(LinearReadoutBlock), inspect.getfile(_copy_mace_readout)]
    Path(args.output).with_suffix(".json").write_text(
        json.dumps(
            {
                "torch": torch.__version__,
                "channels": c,
                "source_sha256": {
                    path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    for path in files
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
