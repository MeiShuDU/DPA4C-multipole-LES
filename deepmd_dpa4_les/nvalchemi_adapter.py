"""Multipole LES adaptation of the maintained nvalchemi GPU MD engine.

All integration, neighbor search, buffering, logging and restart machinery is
provided by the upstream nvalchemiops integration. Only the model-specific
LES evaluation is
implemented here. No ASE calculator is invoked during a force evaluation.
"""

from __future__ import annotations

import functools
from contextvars import ContextVar
from os import PathLike

import torch

from .bec import (
    contract_born_current,
    periodic_multipole_born,
    validate_born_options,
)

# 每个 evaluator 的参数通过上下文传递，避免修改共享模型或另一条 MD。
_BORN_OPTIONS = ContextVar("multipole_born_options", default=None)


def is_multipole_les(model):
    from .multipole import LESMultipoleEnergy

    return isinstance(getattr(model, "long_range_energy", None), LESMultipoleEnergy)


def _global_les(
    model,
    positions,
    cell,
    atype,
    local,
    condition,
    term,
    charge_filter,
    compute_virial,
    eps_inf,
    retain_response=False,
):
    from deepmd_dpa4_les._runtime.born import screening_factor
    from deepmd_dpa4_les._runtime.charge import (
        charge_mask,
        filter_charges,
        project_to_total_charge,
    )
    from deepmd_dpa4_les._runtime.lr_model import _symmetric_strain

    # Independent leaves on the home device prevent autograd links across GPUs.
    inputs = {
        name: value.detach().clone().requires_grad_(True)
        for name, value in local.items()
        if value is not None
    }
    coord = positions.detach().reshape(1, -1, 3).clone().requires_grad_(True)
    box = cell.detach().reshape(1, 3, 3)
    eps = None
    if compute_virial:
        eps, strain = _symmetric_strain(coord.dtype, coord.device)
        transform = strain.T.unsqueeze(0)
        coord_in, box_in = coord @ transform, box @ transform
    else:
        coord_in, box_in = coord, box
    mask = charge_mask(model, atype.reshape(1, -1))
    total_charge = 0.0 if condition is None else condition[:, 0]
    q = project_to_total_charge(inputs["raw_charge"], total_charge, mask=mask)
    if charge_filter is not None:
        q = filter_charges(q, total_charge, charge_filter, mask=mask)
    u, quad, alpha = [inputs.get(k) for k in ("dipole", "quadrupole", "polarizability")]
    atom_energy, induced = term(
        coord_in,
        q,
        box_in,
        mask=mask,
        u=u,
        quad=quad,
        alpha=alpha if model.induction_enabled else None,
        return_response=True,
    )
    total = atom_energy.sum()
    targets = [coord, *inputs.values()] + ([] if eps is None else [eps])
    derivatives = torch.autograd.grad(
        total, targets, allow_unused=True, retain_graph=retain_response
    )
    cotangents = {
        name: torch.zeros_like(value) if g is None else g.detach()
        for (name, value), g in zip(
            inputs.items(), derivatives[1 : 1 + len(inputs)], strict=True
        )
    }
    scale = screening_factor(eps_inf)
    zeros = torch.zeros_like(coord)
    reported_u = zeros if u is None else u.detach()
    results = {
        "energy_long_range": total.detach(),
        "atom_energy_long_range": atom_energy.detach().reshape(-1),
        "force_long_range": -derivatives[0].detach().reshape(-1, 3),
        "charge": q.detach().reshape(-1) * scale,
        "permanent_dipole": reported_u.reshape(-1, 3) * scale,
        "induced_dipole": induced.detach().reshape(-1, 3) * scale,
        "dipole": (reported_u + induced.detach()).reshape(-1, 3) * scale,
        "quadrupole": (
            coord.new_zeros((1, coord.shape[1], 3, 3))
            if quad is None
            else quad.detach()
        ).reshape(-1, 3, 3)
        * scale,
        "polarizability": (
            coord.new_zeros((1, coord.shape[1], 3, 3))
            if alpha is None
            else alpha.detach()
        ).reshape(-1, 3, 3),
        "dE_dq": cotangents["raw_charge"].reshape(-1),
    }
    if compute_virial:
        results["virial_long_range"] = -derivatives[-1].detach().reshape(3, 3)
    # 只在请求电学导数时保留光学响应图；常规 MD 的内存路径保持原样。
    response_graph = None
    if retain_response:
        response_graph = (coord, inputs, q, zeros if u is None else u, induced)
    return results, cotangents, response_graph


def evaluate_multipole_partitioned(
    model,
    coord,
    atype,
    cell,
    n_partitions=1,
    devices=None,
    pbc=(True, True, True),
    dtype=torch.float64,
    partitions=None,
    replicas=None,
    compute_virial=False,
    charge_spin=None,
    compute_born=False,
    eps_inf=1.0,
    long_range_energy=None,
    charge_filter=None,
    atype_device=None,
    born_axes=(0, 1, 2),
    born_harmonic=1,
    born_components=False,
):
    """One whole-system GPU graph, one global LES sum, and local output VJPs.

    Spatial decomposition is refused until receptive-field halo validation is
    complete. DPA4 has multiple message-passing blocks, so a one-cutoff halo
    cannot be assumed sufficient merely because DPA4C uses one-hop moments.
    """
    from deepmd_dpa4_les._runtime.charge import check_charge_filter
    from deepmd_dpa4_les._runtime.lr_model import _symmetric_strain
    from deepmd_dpa4_les.nvalchemi.driver import (
        _condition_on,
        _current_device,
        check_long_range_boundary,
        device_replicas,
        partition_graph,
    )
    from deepmd_dpa4_les.nvalchemi.partition import whole_system

    if compute_born:
        validate_born_options(born_axes, born_harmonic)
    if tuple(bool(p) for p in pbc) != (True, True, True):
        raise NotImplementedError(
            "multipole nvalchemi currently requires fully periodic bulk"
        )
    if n_partitions != 1 or (devices is not None and len(devices) != 1):
        raise NotImplementedError(
            "multipole nvalchemi spatial/multi-GPU decomposition is not validated"
        )
    if partitions is not None and (
        len(partitions) != 1 or not partitions[0].is_whole_system
    ):
        raise NotImplementedError("multipole LES requires a whole-system partition")
    devices = [next(model.parameters()).device] if devices is None else devices
    home = torch.device(devices[0])
    term = model.long_range_energy if long_range_energy is None else long_range_energy
    check_long_range_boundary(model, pbc, term)
    charge_filter = check_charge_filter(charge_filter)
    if replicas is None:
        replicas = device_replicas(model, devices)
    local_model = replicas[home]
    positions = torch.as_tensor(coord, dtype=dtype, device=home).detach().reshape(-1, 3)
    cell_t = torch.as_tensor(cell, dtype=dtype, device=home).reshape(3, 3)
    types = (
        torch.as_tensor(atype, dtype=torch.int64, device=home)
        if atype_device is None
        else atype_device
    ).reshape(-1)
    if partitions is None:
        # One-time standalone convenience; the MD evaluator caches its partition.
        partitions = [whole_system(len(types), pbc, cell_t.detach().cpu().numpy())]
    part = partitions[0]
    with _current_device(home), torch.enable_grad():
        condition = _condition_on(local_model, charge_spin, home, dtype)
        eps = strain = None
        if compute_virial:
            eps, strain = _symmetric_strain(dtype, home)
        graph, node_type, node_coord = partition_graph(
            part,
            positions,
            atype,
            float(model.get_rcut()),
            home,
            dtype,
            requires_grad=True,
            strain=strain,
            with_csr=bool(getattr(model.atomic_model.descriptor, "compress", False)),
        )
        n_node, n_local = part.counts_on(home)
        with local_model.local_long_range_capture() as captured:
            sr = local_model.forward_common_lower_graph(
                node_type,
                n_node,
                n_local,
                graph.edge_index,
                graph.edge_vec,
                graph.edge_mask,
                destination_order=graph.destination_order,
                destination_row_ptr=graph.destination_row_ptr,
                source_order=graph.source_order,
                source_row_ptr=graph.source_row_ptr,
                destination_sorted=graph.destination_sorted,
                charge_spin=condition,
            )
        if not captured or not captured["edge_vec"].requires_grad:
            raise RuntimeError(
                "multipole MD requires differentiable shared backbone capture"
            )
        outputs = local_model.local_long_range_outputs(
            captured,
            node_type.reshape(1, -1),
            condition,
            n_owned=part.n_owned,
        )
        lr, cotangents, optical = _global_les(
            local_model,
            positions,
            cell_t,
            types,
            outputs,
            condition,
            term,
            charge_filter,
            compute_virial,
            eps_inf,
            retain_response=compute_born,
        )
        born = {}
        if compute_born:
            optical_coord, optical_inputs, q, permanent, induced = optical

            def coordinate_gradient(scalar):
                """依次回传全局核、局域多极头与共享邻居边，不作单跳假设。"""
                if not scalar.requires_grad:
                    return torch.zeros_like(optical_coord)
                gradients = torch.autograd.grad(
                    scalar,
                    [optical_coord, *optical_inputs.values()],
                    allow_unused=True,
                    retain_graph=True,
                )
                direct = gradients[0]
                if direct is None:
                    direct = torch.zeros_like(optical_coord)
                heads, head_grads = [], []
                for name, grad in zip(optical_inputs, gradients[1:], strict=True):
                    if grad is not None and outputs[name].requires_grad:
                        heads.append(outputs[name])
                        head_grads.append(grad.detach().to(outputs[name]))
                if not heads:
                    return direct.detach()
                edge_grad = torch.autograd.grad(
                    heads,
                    captured["edge_vec"],
                    grad_outputs=head_grads,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if edge_grad is None:
                    return direct.detach()
                response = torch.autograd.grad(
                    graph.edge_vec,
                    node_coord,
                    grad_outputs=edge_grad.detach(),
                    retain_graph=True,
                )[0]
                return direct.detach() + response.detach().reshape_as(direct)

            born = periodic_multipole_born(
                optical_coord,
                cell_t,
                q,
                permanent,
                induced,
                coordinate_gradient,
                axes=born_axes,
                harmonic=born_harmonic,
                eps_inf=eps_inf,
                components=born_components,
            )
        # Two-stage VJP: DeepMD's lower graph creates a detached edge leaf.
        # First differentiate local heads onto that leaf, then pull back through
        # the GPU neighbor graph, whose vectors retain coordinate/strain links.
        loss = sum((outputs[k] * g.to(outputs[k])).sum() for k, g in cotangents.items())
        (edge_grad,) = torch.autograd.grad(loss, captured["edge_vec"])
        targets = [node_coord] + ([] if eps is None else [eps])
        response = torch.autograd.grad(
            (graph.edge_vec * edge_grad.detach()).sum(), targets
        )
        response_force = -response[0].detach().reshape(-1, 3)
        atom_sr = sr["energy"].detach().reshape(-1)
        force_sr = sr["energy_derv_r"].detach().reshape(-1, 3)
        results = {
            **lr,
            **born,
            "energy_short_range": atom_sr.sum(),
            "energy": atom_sr.sum() + lr["energy_long_range"],
            "atom_energy_short_range": atom_sr,
            "atom_energy": atom_sr + lr["atom_energy_long_range"],
            "force_short_range": force_sr,
            "force_multipole_response": response_force,
            "force": force_sr + lr["force_long_range"] + response_force,
        }
        if compute_virial:
            sr_virial = sr["energy_derv_c_redu"].detach().reshape(3, 3)
            response_virial = -response[1].detach().reshape(3, 3)
            results.update(
                virial_short_range=sr_virial,
                virial_multipole_response=response_virial,
                virial=sr_virial + lr["virial_long_range"] + response_virial,
            )
    return results


_PATCHED = False


def install_nvalchemi_patch():
    """Opt-in registration using the project's maintained nvalchemi API."""
    global _PATCHED
    if _PATCHED:
        return
    from deepmd_dpa4_les import nvalchemi as public
    from deepmd_dpa4_les.nvalchemi import driver, evaluator, setup

    original = driver.evaluate_partitioned

    @functools.wraps(original)
    def dispatch(model, *args, **kwargs):
        if not is_multipole_les(model):
            return original(model, *args, **kwargs)
        return evaluate_multipole_partitioned(
            model, *args, **{**kwargs, **(_BORN_OPTIONS.get() or {})}
        )

    class MultipoleEvaluator(evaluator.DistributedEvaluator):
        def __init__(
            self,
            model,
            atype,
            cell,
            *,
            born_axes=(0, 1, 2),
            born_harmonic=1,
            born_components=False,
            **kwargs,
        ):
            axes, harmonic = validate_born_options(born_axes, born_harmonic)
            self._multipole_born_options = dict(
                born_axes=axes,
                born_harmonic=harmonic,
                born_components=bool(born_components),
            )
            if not is_multipole_les(model) and (
                axes != (0, 1, 2) or harmonic != 1 or born_components
            ):
                raise ValueError("自定义多极 BEC 选项仅用于 multipole LES")
            if is_multipole_les(model):
                if kwargs.get("efield") is not None:
                    raise NotImplementedError(
                        "multipole MD external-field dynamics is not implemented"
                    )
                if kwargs.get("compute_born", False):
                    box = torch.as_tensor(cell, dtype=torch.float64)
                    if not torch.allclose(box, torch.diag(box.diag())):
                        raise NotImplementedError("周期 BEC 当前要求轴对齐正交盒")
                if len(kwargs["devices"]) != 1:
                    raise NotImplementedError(
                        "multipole MD currently supports one whole-system GPU"
                    )
                if torch.device(kwargs["devices"][0]).type != "cuda":
                    raise ValueError("multipole nvalchemi requires a CUDA device")
                if tuple(kwargs.get("pbc", (True, True, True))) != (True, True, True):
                    raise NotImplementedError(
                        "multipole MD requires fully periodic bulk"
                    )
            super().__init__(model, atype, cell, **kwargs)

        def _evaluate(self, tracked):
            """保持父类 OOM 重试与邻居管理，只传递当前对象的光学选项。"""
            token = _BORN_OPTIONS.set(self._multipole_born_options)
            try:
                return super()._evaluate(tracked)
            finally:
                _BORN_OPTIONS.reset(token)

        def __call__(self, positions):
            """保存设备端光学视图，避免另一个 observer 的惰性下载改变接口。"""
            result = super().__call__(positions)
            if is_multipole_les(self.model) and self.compute_born:
                self._bec_readout = {
                    key: dict.__getitem__(self.results, key)
                    for key in (
                        "born_charge",
                        "born_axes",
                        "born_wavevectors",
                        "born_acoustic_sum",
                        "polarizability",
                    )
                }
            return result

        def polarization_current(self, velocities, weights=None):
            """使用最近一次构型的 BEC 与同步的整步速度，返回设备端电流。"""
            if not self.compute_born or "born_charge" not in self.results:
                raise RuntimeError("需先以 compute_born=True 求值当前构型")
            # 绕过惰性 numpy 读取，避免逐步下载完整 BEC。
            cached = getattr(self, "_bec_readout", self.results)
            born = dict.__getitem__(cached, "born_charge")
            if not isinstance(born, torch.Tensor):
                born = torch.as_tensor(born, dtype=torch.float64, device=self.home)
            return contract_born_current(born, velocities, weights)

    driver.evaluate_partitioned = dispatch
    evaluator.evaluate_partitioned = dispatch
    public.evaluate_partitioned = dispatch
    setup.DistributedEvaluator = MultipoleEvaluator
    public.DistributedEvaluator = MultipoleEvaluator
    _PATCHED = True


def build_evaluator(checkpoint, atoms, *, device="cuda:0", devices=None, **kwargs):
    """Load the full checkpoint through the public nvalchemi construction path."""
    install_nvalchemi_patch()
    from deepmd_dpa4_les.nvalchemi.setup import build_evaluator as reference_build

    return reference_build(
        str(checkpoint) if isinstance(checkpoint, (str, PathLike)) else checkpoint,
        atoms,
        devices=[str(device)] if devices is None else devices,
        **kwargs,
    )
