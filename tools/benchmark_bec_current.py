"""对实际检查点测量完整力、法向 BEC 和全 BEC；CPU 仅用邻居参考图。"""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from ase.io import read

from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast
from deepmd_dpa4_les.ase import load_model
from deepmd_dpa4_les.nvalchemi import evaluate_multipole_partitioned


def dense_partition_graph(part, coord, atype, rcut, device, dtype, **kwargs):
    """CPU 冒烟替换搜索后端，不替换模型或 LES 实际响应。"""
    node = coord.detach().reshape(1, -1, 3).clone().requires_grad_(True)
    types = torch.as_tensor(atype, dtype=torch.int64).reshape(1, -1)
    box = torch.as_tensor(part.cell, dtype=dtype).reshape(1, 3, 3)
    graph = build_neighbor_graph_fast(node, types, box, rcut, method="dense")
    return graph, types.reshape(-1), node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("structure", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(str(args.checkpoint)).cpu().eval()
    atoms = read(args.structure, index=0)
    types = torch.tensor(
        [model.get_type_map().index(s) for s in atoms.get_chemical_symbols()]
    )
    coord = torch.tensor(atoms.positions, dtype=torch.float64)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64)
    results = {}
    for name, options in [
        ("force_only", {}),
        ("normal_bec", {"compute_born": True, "born_axes": (2,)}),
        ("full_bec", {"compute_born": True}),
    ]:
        with patch(
            "deepmd_dpa4_les.nvalchemi.driver.partition_graph",
            dense_partition_graph,
        ):
            start = time.perf_counter()
            out = evaluate_multipole_partitioned(model, coord, types, cell, **options)
            elapsed = time.perf_counter() - start
        results[name] = {"seconds_single_call": elapsed, "energy": float(out["energy"])}
        assert all(torch.isfinite(v).all() for v in out.values())
        if name == "force_only":
            baseline = out
        else:
            torch.testing.assert_close(
                out["force"], baseline["force"], atol=1e-9, rtol=1e-9
            )
            results[name].update(
                force_max_difference=float(
                    (out["force"] - baseline["force"]).abs().max()
                ),
                born_shape=list(out["born_charge"].shape),
                born_abs_max=float(out["born_charge"].abs().max()),
                acoustic_sum=out["born_acoustic_sum"].tolist(),
                wavevectors_Ainv=out["born_wavevectors"].tolist(),
            )
            if name == "normal_bec":
                normal = out["born_charge"]
            else:
                torch.testing.assert_close(normal, out["born_charge"][:, 2:3])
        print(name, results[name], flush=True)
    payload = dict(
        checkpoint=str(args.checkpoint.resolve()),
        atoms=len(atoms),
        results=results,
        scope=(
            "CPU reference neighbor graph, real checkpoint; single-call timings "
            "include warm-up and are not GPU throughput estimates"
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
