"""DPA4's native GLU energy fitting with shared latent-multipole features."""

import contextlib
import copy
import json
import math
from typing import Any

import torch
from deepmd.dpmodel.model.model_factory import get_model_components
from deepmd.dpmodel.utils.neighbor_graph.derivatives import edge_force_virial
from deepmd.pt_expt.descriptor import BaseDescriptor
from deepmd.pt_expt.fitting import BaseFitting
from deepmd.pt_expt.model.ener_model import EnergyModel
from deepmd.pt_expt.model.model import BaseModel

from deepmd_dpa4_les._runtime.born import screening_factor
from deepmd_dpa4_les._runtime.charge import (
    charge_mask,
    check_charge_filter,
    filter_charges,
    project_to_total_charge,
    projection_shift,
    resolve_charge_spin,
)
from deepmd_dpa4_les._runtime.lr_model import (
    LongRangeEnergyModel,
    _run_backbone,
    _strip_comments,
    _symmetric_strain,
)
from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast

from . import MODEL_TYPE
from .l2_fitting import DPA4L2PolarFitting
from .linear_fitting import deserialize_linear_head
from .multipole import LESMultipoleEnergy, MultipoleFitting, PolarizabilityFitting
from .native_tensor import ALPHA_VOLUME_FACTOR, build_native_heads, evaluate_native_head

_DESCRIPTORS = {"dpa4", "DPA4", "sezm", "SeZM"}
_FITTINGS = {"dpa4_ener", "sezm_ener"}


@BaseModel.register(MODEL_TYPE)
class DPA4LESModel(LongRangeEnergyModel):
    """Use the reference LR machinery with native DPA4 descriptor and fitting.

    Reuses charge projection and descriptor capture from the scalar LR parent.
    The LES path differentiates all predicted moments through the shared graph.
    DPA4 uses its native GLU fitting instead of the parent's generic ``ener``.
    """

    @classmethod
    def get_model(cls, model_params: dict) -> "DPA4LESModel":
        data = copy.deepcopy(model_params)
        data.pop("type", None)
        for key in (
            "use_srtab",
            "modifier",
            "spin",
            "compress",
            "lora",
            "same_as",
            "charge_same_as",
            "type_embedding",
        ):
            if data.get(key) is not None:
                raise NotImplementedError(f"{MODEL_TYPE} does not support {key!r}")
        if data.get("use_compile") or data.get("bridging_method", "none") != "none":
            raise NotImplementedError("Compiled/bridged DPA4-LES is not supported")

        descriptor_config = data["descriptor"]
        descriptor_type = descriptor_config.setdefault("type", "dpa4")
        fitting_type = data.setdefault("fitting_net", {}).setdefault(
            "type", "dpa4_ener"
        )
        if descriptor_type not in _DESCRIPTORS:
            raise ValueError(f"{MODEL_TYPE} requires a DPA4 descriptor")
        if fitting_type not in _FITTINGS:
            raise ValueError(f"{MODEL_TYPE} requires the native dpa4_ener fitting")

        descriptor, fitting, _ = get_model_components(
            data,
            descriptor_base=BaseDescriptor,
            fitting_base=BaseFitting,
            backend_name="pt_expt",
        )
        charge_fitting, long_range_energy = cls._build_long_range(data, descriptor)
        model = cls(
            descriptor=descriptor,
            fitting=fitting,
            type_map=data["type_map"],
            atom_exclude_types=data.get("atom_exclude_types", []),
            pair_exclude_types=data.get("pair_exclude_types", []),
            charge_fitting=charge_fitting,
            long_range_energy=long_range_energy,
        )
        model.multipole_fitting = None
        model.alpha_fitting = None
        model.native_tensor_mode = False
        model.tensor_output_scales = [1.0, 1.0]
        model.tensor_alpha_constraint = {
            "positive_definite": False,
            "eigenvalue_floor": 1e-6,
        }
        block = _strip_comments(data.get("long_range") or {})
        model.charge_scale = block.get("charge_scale", 1.0)
        if not math.isfinite(model.charge_scale) or model.charge_scale <= 0:
            raise ValueError("charge_scale must be finite and positive")
        moment_config = _strip_comments(block.get("multipole_net") or {})
        tensor_config = block.get("tensor_fitting")
        if tensor_config is not None:
            if not model.uses_multipole_les:
                raise ValueError("tensor_fitting requires reciprocal.method='les'")
            if (
                block.get("multipole_net") is not None
                or block.get("alpha_net") is not None
            ):
                raise ValueError(
                    "tensor_fitting cannot coexist with multipole_net/alpha_net"
                )
            (
                heads,
                model.tensor_output_scales,
                model.tensor_alpha_constraint,
            ) = build_native_heads(
                _strip_comments(tensor_config), descriptor, data["type_map"]
            )
            model.multipole_fitting, model.alpha_fitting = heads
            model.native_tensor_mode = True
        elif isinstance(long_range_energy, LESMultipoleEnergy):
            order = moment_config.pop("max_order", 2)
            if isinstance(order, bool) or order not in (0, 1, 2):
                raise ValueError("multipole_net max_order must be 0, 1 or 2")
            if order:
                model.multipole_fitting = MultipoleFitting(
                    descriptor.get_dim_out(),
                    descriptor.get_ntypes(),
                    descriptor.get_rcut(),
                    max_order=order,
                    **moment_config,
                )
            if block.get("alpha_net") is not None:
                model.alpha_fitting = PolarizabilityFitting(
                    descriptor.get_dim_out(),
                    descriptor.get_ntypes(),
                    descriptor.get_rcut(),
                    **_strip_comments(block["alpha_net"]),
                )
        elif block.get("multipole_net") is not None:
            raise ValueError("multipole_net requires reciprocal.method='les'")
        if block.get("alpha_net") is not None and not model.uses_multipole_les:
            raise ValueError("alpha_net requires reciprocal.method='les'")
        model.trained_charge_filter = check_charge_filter(
            (data.get("long_range") or {}).get("charge_filter")
        )
        model.model_def_script = json.dumps(model_params)
        model.set_induction_enabled(block.get("induction_enabled", True))
        return model

    @classmethod
    def _build_long_range(cls, data, descriptor):
        block = _strip_comments(data.get("long_range") or {})
        settings = _strip_comments(block.get("reciprocal", block.get("pme", {})))
        if settings.get("method") != "les":
            return super()._build_long_range(data, descriptor)
        settings.pop("method")
        charge_net = _strip_comments(copy.deepcopy(block.get("charge_net", {})))
        charge_net.pop("type", None)
        charge_net.update(
            ntypes=descriptor.get_ntypes(),
            dim_descrpt=descriptor.get_dim_out(),
            mixed_types=descriptor.mixed_types(),
            type_map=copy.deepcopy(data["type_map"]),
        )
        return (
            BaseFitting.get_class_by_type("charge")(**charge_net),
            LESMultipoleEnergy(**settings),
        )

    @property
    def uses_multipole_les(self):
        return isinstance(self.long_range_energy, LESMultipoleEnergy)

    @contextlib.contextmanager
    def _tensor_basis_context(self):
        """Request the native basis only while this model consumes it."""
        tensors = {}
        if not getattr(self, "native_tensor_mode", False) or (
            self.multipole_fitting is None and self.alpha_fitting is None
        ):
            yield tensors
            return
        descriptor = self.atomic_model.descriptor
        original = descriptor.call_graph
        had_own = "call_graph" in descriptor.__dict__

        def call_graph(*args, **kwargs):
            outputs = descriptor.call_graph_with_tensor_features(
                *args,
                include_vector=(
                    self.multipole_fitting is not None
                    or (
                        self.alpha_fitting is not None
                        and getattr(
                            self.alpha_fitting,
                            "needs_vector",
                            not isinstance(self.alpha_fitting, DPA4L2PolarFitting),
                        )
                    )
                ),
                include_tensor_l2=(
                    isinstance(self.alpha_fitting, DPA4L2PolarFitting)
                    or getattr(self.alpha_fitting, "needs_tensor_l2", False)
                ),
                **kwargs,
            )
            tensors["tensor_l2"] = outputs.tensor_l2
            tensors["vector"] = outputs.vector
            return outputs.scalar, outputs.vector

        descriptor.call_graph = call_graph
        try:
            yield tensors
        finally:
            if had_own:
                descriptor.call_graph = original
            else:
                del descriptor.call_graph

    @contextlib.contextmanager
    def _capturing_backbone(self):
        with self._tensor_basis_context() as tensors:
            with super()._capturing_backbone() as captured:
                yield captured
            if captured:
                captured.update(tensors)

    def set_induction_enabled(self, enabled: bool) -> None:
        """Switch the physical response while retaining the alpha architecture."""
        if not isinstance(enabled, bool):
            raise TypeError("induction_enabled must be boolean")
        self.induction_enabled = enabled
        if getattr(self, "model_def_script", None):
            recorded = json.loads(self.model_def_script)
            if recorded.get("long_range") is not None:
                recorded["long_range"]["induction_enabled"] = enabled
                self.model_def_script = json.dumps(recorded)

    def forward(
        self,
        coord,
        atype,
        box=None,
        fparam=None,
        aparam=None,
        do_atomic_virial=False,
        charge_spin=None,
        **kwargs,
    ):
        if self.has_long_range and self.compute_born:
            raise NotImplementedError(
                "The local Born shortcut assumes a one-hop descriptor. "
                "DPA4-LES requires a separate full-response BEC evaluation."
            )
        if not self.uses_multipole_les:
            return super().forward(
                coord,
                atype,
                box=box,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                charge_spin=charge_spin,
                **kwargs,
            )
        if do_atomic_virial:
            raise NotImplementedError("Per-atom LR virials are not defined")
        if box is None and self.long_range_energy.needs_cell:
            raise ValueError("Periodic LES requires a cell; use boundary='isolated'")
        charge_spin = resolve_charge_spin(self, charge_spin, atype.shape[0], coord)
        with self._capturing_backbone() as captured:
            sr = EnergyModel.forward(
                self,
                coord,
                atype,
                box=box,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=False,
                charge_spin=charge_spin,
                **kwargs,
            )
        lr = self._long_range(
            coord, atype, box, charge_spin, False, shared=self._usable(captured)
        )
        out = dict(sr)
        for key in ("energy", "atom_energy", "force", "virial"):
            if key in sr:
                out[key] = sr[key] + lr[key]
        for key in (
            "charge",
            "charge_projection_shift",
            "dipole",
            "quadrupole",
            "polarizability",
            "permanent_dipole",
            "induced_dipole",
            "onsite_dipole",
            "global_onsite_dipole",
            "global_polarizability",
            "polarizability_volume",
            "isotropic_polarizability_volume",
            "global_response_polarizability",
            "coordinate_branch_dipole",
        ):
            out[key] = lr[key]
        out["energy_long_range"] = lr["energy"]
        out["energy_short_range"] = sr["energy"]
        return out

    def local_long_range_capture(self):
        """Capture SR and multipole features from one descriptor execution."""
        return self._capturing_backbone()

    def local_long_range_outputs(self, captured, atype, charge_spin=None, n_owned=None):
        """Differentiable, post-scale owned outputs before global projection.

        Keep the historical two charge-scale applications of the full-forward
        model exactly; changing that convention would change trained potentials.
        """
        nf, nloc = atype.shape
        features, rot_mat = captured["features"], captured["rot_mat"]
        edge_vec, edge_index, edge_mask = (
            captured["edge_vec"],
            captured["edge_index"],
            captured["edge_mask"],
        )
        tensor_l2, vector = captured.get("tensor_l2"), captured.get("vector")
        mask = charge_mask(self, atype)
        _, raw = self._charges_from_features(
            features, rot_mat, atype, charge_spin, mask, return_raw=True
        )
        raw = raw * self.charge_scale
        u, quad = None, None
        if self.multipole_fitting is not None:
            if getattr(self, "native_tensor_mode", False):
                u = evaluate_native_head(
                    self.multipole_fitting,
                    features,
                    atype.reshape(-1),
                    rot_mat,
                    mask,
                    self.tensor_output_scales[0],
                    "dipole",
                    vector=vector,
                )
            else:
                u, quad = self.multipole_fitting(
                    features, atype.reshape(-1), edge_vec, edge_index, edge_mask, mask
                )
            u = u.reshape(nf, nloc, 3)
            if quad is not None:
                quad = quad.reshape(nf, nloc, 3, 3)
        alpha = None
        if self.alpha_fitting is not None:
            if getattr(self, "native_tensor_mode", False):
                alpha = evaluate_native_head(
                    self.alpha_fitting,
                    features,
                    atype.reshape(-1),
                    rot_mat,
                    mask,
                    self.tensor_output_scales[1],
                    "polarizability",
                    tensor_l2=tensor_l2,
                    vector=vector,
                    **getattr(self, "tensor_alpha_constraint", {}),
                ).reshape(nf, nloc, 3, 3)
            else:
                alpha = self.alpha_fitting(
                    features, atype.reshape(-1), edge_vec, edge_index, edge_mask, mask
                ).reshape(nf, nloc, 3, 3)
        count = nloc if n_owned is None else n_owned

        def owned(value):
            return None if value is None else value[:, :count]

        return {
            "raw_charge": owned(raw),
            "dipole": owned(u),
            "quadrupole": owned(quad),
            "polarizability": owned(alpha),
        }

    def _long_range(
        self, coord, atype, box, charge_spin, do_atomic_virial, shared=None
    ):
        if not self.uses_multipole_les:
            return super()._long_range(
                coord, atype, box, charge_spin, do_atomic_virial, shared=shared
            )
        if do_atomic_virial:
            raise NotImplementedError("Per-atom LR virials are not defined")
        nf, nloc = atype.shape
        base_coord = coord.detach().reshape(nf, nloc, 3)
        base_box = None if box is None else box.detach().reshape(nf, 3, 3)
        leaf = base_coord.clone().requires_grad_(True)
        eps, strain = _symmetric_strain(coord.dtype, coord.device, batch=(nf,))
        positions = leaf @ strain.transpose(-1, -2)
        cell = None if box is None else base_box @ strain.transpose(-1, -2)
        mask = charge_mask(self, atype)
        if self.training and self.charge_filter is not None:
            raise RuntimeError(
                "Clear the simulation-time charge_filter before training"
            )

        if shared is None:
            # Strain finished edges so all neighbor builders have correct virials.
            graph = build_neighbor_graph_fast(leaf, atype, base_box, self.get_rcut())
            frame_of_edge = graph.edge_index[1] // nloc
            graph.edge_vec = torch.einsum(
                "eab,eb->ea", strain[frame_of_edge], graph.edge_vec
            )
            with self._tensor_basis_context() as tensors:
                features, rot_mat = _run_backbone(
                    self, graph, atype.reshape(-1), charge_spin
                )
            tensor_l2 = tensors.get("tensor_l2")
            vector = tensors.get("vector")
            edge_vec, edge_index, edge_mask = (
                graph.edge_vec,
                graph.edge_index,
                graph.edge_mask,
            )
        else:
            features, rot_mat = shared["features"], shared["rot_mat"]
            tensor_l2 = shared.get("tensor_l2")
            vector = shared.get("vector")
            edge_vec, edge_index, edge_mask = (
                shared["edge_vec"],
                shared["edge_index"],
                shared["edge_mask"],
            )
        local = self.local_long_range_outputs(
            {
                "features": features,
                "rot_mat": rot_mat,
                "edge_vec": edge_vec,
                "edge_index": edge_index,
                "edge_mask": edge_mask,
                "tensor_l2": tensor_l2,
                "vector": vector,
            },
            atype,
            charge_spin,
        )
        u, quad, alpha = local["dipole"], local["quadrupole"], local["polarizability"]
        raw = local["raw_charge"]
        total = 0.0 if charge_spin is None else charge_spin[:, 0]
        projected = project_to_total_charge(raw, total, mask=mask)
        charge = projected
        if self.effective_charge_filter is not None:
            total = charge_spin[:, 0].to(charge.dtype)
            charge = filter_charges(
                charge, total, self.effective_charge_filter, mask=mask
            )
        atom_energy, induced = self.long_range_energy(
            positions,
            charge,
            cell,
            mask=mask,
            u=u,
            quad=quad,
            alpha=alpha if self.induction_enabled else None,
            return_response=True,
        )
        targets = [leaf, eps] + ([] if shared is None else [edge_vec])
        gradients = torch.autograd.grad(
            atom_energy.sum(),
            targets,
            create_graph=self.training,
            retain_graph=True,
        )
        force, virial = -gradients[0], -gradients[1]
        if shared is not None:
            response_force, _, response_virial = edge_force_virial(
                gradients[2], edge_vec, edge_index, edge_mask, shared["n_node"]
            )
            force = force + response_force.reshape(nf, nloc, 3)
            # Moment response alone can carry torque; match the symmetric strain.
            response_virial = response_virial.reshape(nf, 3, 3)
            virial = virial + 0.5 * (
                response_virial + response_virial.transpose(-1, -2)
            )
        scale = screening_factor(self.eps_inf)
        out = {
            "atom_energy": atom_energy,
            "energy": atom_energy.sum(dim=1),
            "force": force,
            "virial": virial.reshape(nf, 9),
            "charge": charge * scale,
            "charge_projection_shift": projection_shift(projected, raw, mask),
            "dipole": ((positions * 0 if u is None else u) + induced) * scale,
            "permanent_dipole": (positions * 0 if u is None else u) * scale,
            "induced_dipole": induced * scale,
            "polarizability": (
                positions.new_zeros((nf, nloc, 3, 3)) if alpha is None else alpha
            ),
            "quadrupole": (
                positions.new_zeros((nf, nloc, 3, 3)) if quad is None else quad
            )
            * scale,
        }
        out["onsite_dipole"] = out["dipole"]
        out["global_onsite_dipole"] = out["dipole"].sum(dim=1)
        out["coordinate_branch_dipole"] = (
            out["charge"].unsqueeze(-1) * positions + out["dipole"]
        ).sum(dim=1)
        out["global_polarizability"] = out["polarizability"].sum(dim=1)
        out["polarizability_volume"] = (
            out["global_polarizability"] * ALPHA_VOLUME_FACTOR
        )
        out["isotropic_polarizability_volume"] = (
            out["polarizability_volume"].diagonal(dim1=-2, dim2=-1).sum(-1) / 3
        )
        out["global_response_polarizability"] = (
            out["global_polarizability"] * scale
            if self.induction_enabled
            else torch.zeros_like(out["global_polarizability"])
        )
        return out

    def long_range_energy_for(self, cell, pbc, settings=None):
        if not self.uses_multipole_les:
            return super().long_range_energy_for(cell, pbc, settings)
        settings = self._checked_long_range(
            self.long_range_energy.serialize() if settings is None else settings
        )
        periodic = torch.as_tensor(pbc, dtype=torch.bool).reshape(-1)
        if periodic.numel() != 3 or (bool(periodic.any()) and not bool(periodic.all())):
            raise NotImplementedError(
                "LES supports fully periodic or isolated cells only"
            )
        settings["boundary"] = "periodic" if bool(periodic.all()) else "isolated"
        settings.pop("method")
        return LESMultipoleEnergy(**settings)

    def _checked_long_range(self, settings):
        if not self.uses_multipole_les:
            if settings.get("method") == "les":
                raise ValueError("Changing to the LES kernel requires a matching model")
            return super()._checked_long_range(settings)
        current = self.long_range_energy.serialize()
        settings = {**current, **_strip_comments(settings)}
        for key in ("method", "sigma", "norm_factor", "remove_self_interaction"):
            if settings[key] != current[key]:
                raise ValueError(f"LES {key} is fixed by training at {current[key]}")
        return settings

    def _install_long_range(self, settings):
        if not self.uses_multipole_les:
            return super()._install_long_range(settings)
        settings = self._checked_long_range(settings)
        settings.pop("method")
        self.long_range_energy = LESMultipoleEnergy(**settings)
        script = getattr(self, "model_def_script", None)
        if script:
            recorded = json.loads(script)
            recorded["long_range"].pop("pme", None)
            recorded["long_range"]["reciprocal"] = self.long_range_energy.serialize()
            self.model_def_script = json.dumps(recorded)

    def enable_hessian(self, *args: Any, **kwargs: Any) -> None:
        if self.has_long_range:
            raise NotImplementedError(
                "The inherited Hessian contains only the short-range term; "
                "DPA4-LES Hessian output is not implemented."
            )
        return super().enable_hessian(*args, **kwargs)

    def enable_compression(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("DPA4C compression does not apply to native DPA4")

    def serialize(self) -> dict[str, Any]:
        data = super().serialize()
        data["type"] = MODEL_TYPE
        if self.uses_multipole_les:
            data["long_range"]["multipole_net"] = (
                None
                if self.multipole_fitting is None
                else self.multipole_fitting.serialize()
            )
            data["long_range"]["alpha_net"] = (
                None if self.alpha_fitting is None else self.alpha_fitting.serialize()
            )
            data["long_range"]["charge_scale"] = self.charge_scale
            data["long_range"]["induction_enabled"] = self.induction_enabled
            if getattr(self, "native_tensor_mode", False):
                data["long_range"]["tensor_fitting"] = {
                    "dipole": data["long_range"].pop("multipole_net"),
                    "polarizability": data["long_range"].pop("alpha_net"),
                    "output_scales": list(self.tensor_output_scales),
                    "polarizability_constraint": dict(self.tensor_alpha_constraint),
                }
        return data

    @classmethod
    def deserialize(cls, data):
        data = copy.deepcopy(data)
        block = data.get("long_range")
        if not block or block.get("reciprocal", {}).get("method") != "les":
            model = super().deserialize(data)
            model.multipole_fitting = None
            model.alpha_fitting = None
            model.native_tensor_mode = False
            model.tensor_output_scales = [1.0, 1.0]
            return model
        data.pop("long_range")
        model = super().deserialize(data)
        model.charge_fitting = BaseFitting.deserialize(block["charge_net"])
        settings = copy.deepcopy(block["reciprocal"])
        settings.pop("method")
        model.long_range_energy = LESMultipoleEnergy(**settings)
        tensor = block.get("tensor_fitting")
        model.native_tensor_mode = tensor is not None
        model.tensor_output_scales = (
            [1.0, 1.0] if tensor is None else tensor["output_scales"]
        )
        model.tensor_alpha_constraint = (
            {} if tensor is None else tensor.get("polarizability_constraint", {})
        )
        if tensor is not None:
            model.multipole_fitting = (
                None
                if tensor.get("dipole") is None
                else (
                    deserialize_linear_head(tensor["dipole"])
                    or BaseFitting.deserialize(tensor["dipole"])
                )
            )
            model.alpha_fitting = (
                None
                if tensor.get("polarizability") is None
                else (
                    DPA4L2PolarFitting.deserialize(tensor["polarizability"])
                    if tensor["polarizability"].get("type") == "dpa4_l2_polarizability"
                    else (
                        deserialize_linear_head(tensor["polarizability"])
                        or BaseFitting.deserialize(tensor["polarizability"])
                    )
                )
            )
        else:
            model.multipole_fitting = (
                None
                if block.get("multipole_net") is None
                else MultipoleFitting.deserialize(block["multipole_net"])
            )
            model.alpha_fitting = (
                None
                if block.get("alpha_net") is None
                else PolarizabilityFitting.deserialize(block["alpha_net"])
            )
        model.charge_scale = block.get("charge_scale", 1.0)
        model.set_induction_enabled(block.get("induction_enabled", True))
        model.trained_charge_filter = check_charge_filter(block.get("charge_filter"))
        return model
