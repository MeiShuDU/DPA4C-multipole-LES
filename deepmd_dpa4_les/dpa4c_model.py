"""DeePMD model adapter for the opt-in DPA4C equivariant readout."""

import contextlib
import copy
import json
import math
from typing import Any

import torch
from deepmd.dpmodel.model.model_factory import get_model_components
from deepmd.dpmodel.utils.neighbor_graph.derivatives import edge_force_virial
from deepmd.pt_expt.descriptor import BaseDescriptor
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
from deepmd.pt_expt.fitting import BaseFitting
from deepmd.pt_expt.model.model import BaseModel

from deepmd_dpa4_les._runtime.born import screening_factor
from deepmd_dpa4_les._runtime.charge import (
    charge_mask,
    check_charge_filter,
    filter_charges,
    project_to_total_charge,
    projection_shift,
)
from deepmd_dpa4_les._runtime.lr_model import (
    LongRangeEnergyModel,
    _strip_comments,
    _symmetric_strain,
)

from . import DPA4C_MODEL_TYPE as MODEL_TYPE
from . import LEGACY_DPA4C_MODEL_TYPE
from ._runtime.dpa4c_moments import (
    DEFAULT_RADIAL_TABLE_STRIDE,
    DPA4CMomentTable,
)
from .dpa4c_readout import (
    DPA4CCGEquivariantReadout,
    DPA4CEquivariantReadout,
    active_dpa4c_capture,
    call_graph_with_moments,
    capture_dpa4c_moments,
    graph_features_from_capture,
    parse_hidden_irreps,
)
from .multipole import LESMultipoleEnergy


@BaseModel.register(MODEL_TYPE)
@BaseModel.register(LEGACY_DPA4C_MODEL_TYPE)
class DPA4CReadoutModel(LongRangeEnergyModel):
    """DPA4C energy model with separately exposed intrinsic tensor outputs."""

    @classmethod
    def get_model(cls, model_params: dict) -> "DPA4CReadoutModel":
        data = copy.deepcopy(model_params)
        data.pop("type", None)
        readout_config = data.pop("dpa4c_readout", {})
        if not isinstance(readout_config, dict):
            raise TypeError("dpa4c_readout must be an object")
        if data.get("descriptor", {}).get("type") != "dpa4c":
            raise ValueError(f"{MODEL_TYPE} requires descriptor.type='dpa4c'")
        reciprocal = (data.get("long_range") or {}).get("reciprocal", {})
        if reciprocal.get("method") != "les":
            raise ValueError(
                f"{MODEL_TYPE} requires long_range.reciprocal.method='les'"
            )
        reciprocal = {
            key: value
            for key, value in reciprocal.items()
            if key
            in {
                "boundary",
                "dl",
                "sigma",
                "remove_self_interaction",
                "norm_factor",
            }
        }
        descriptor, fitting, fitting_type = get_model_components(
            data,
            descriptor_base=BaseDescriptor,
            fitting_base=BaseFitting,
            backend_name="pt_expt",
        )
        if fitting_type != "ener":
            raise ValueError(f"{MODEL_TYPE} requires fitting_net.type='ener'")
        long_range = data.get("long_range") or {}
        charge_net = copy.deepcopy(long_range.get("charge_net") or {})
        charge_net.pop("type", None)
        charge_net.update(
            ntypes=descriptor.get_ntypes(),
            dim_descrpt=descriptor.get_dim_out(),
            mixed_types=descriptor.mixed_types(),
            type_map=copy.deepcopy(data["type_map"]),
        )
        charge_fitting = BaseFitting.get_class_by_type("charge")(**charge_net)
        model = cls(
            descriptor=descriptor,
            fitting=fitting,
            type_map=data["type_map"],
            atom_exclude_types=data.get("atom_exclude_types", []),
            pair_exclude_types=data.get("pair_exclude_types", []),
            charge_fitting=charge_fitting,
            long_range_energy=LESMultipoleEnergy(**reciprocal),
        )
        model.trained_charge_filter = check_charge_filter(
            long_range.get("charge_filter")
        )
        model.charge_scale = long_range.get("charge_scale", 1.0)
        if not math.isfinite(model.charge_scale) or model.charge_scale <= 0:
            raise ValueError("long_range.charge_scale must be finite and positive")
        model.model_def_script = json.dumps(model_params)
        descriptor = model.atomic_model.descriptor
        if not isinstance(descriptor, DescrptDPA4C):
            raise TypeError(f"{MODEL_TYPE} requires a DPA4C descriptor instance")
        # Compression is opt-in at inference; the radial moment table is
        # constructed lazily after enable_compression, not during training.
        if descriptor.lmax < 2 or len(descriptor.degree_channels) < 3:
            raise ValueError("dpa4c_readout requires descriptor lmax >= 2")
        enabled = readout_config.pop("enabled", True)
        if not isinstance(enabled, bool):
            raise TypeError("dpa4c_readout.enabled must be a boolean")
        architecture = readout_config.pop("architecture", "scalar_gated")
        if architecture not in {"scalar_gated", "cg_mlp"}:
            raise ValueError(
                "dpa4c_readout.architecture must be 'scalar_gated' or 'cg_mlp'"
            )
        hidden = tuple(readout_config.pop("neuron", [64, 64]))
        hidden_irreps_text = readout_config.pop("hidden_irreps", "8x0e + 8x1o + 8x2e")
        hidden_irreps = parse_hidden_irreps(hidden_irreps_text)
        tensor_product_layers = readout_config.pop("num_tensor_product_layers", 2)
        activation = readout_config.pop("activation", "norm_gate")
        normalization = readout_config.pop(
            "path_normalization", DPA4CCGEquivariantReadout.normalization
        )
        isotropic_bias = readout_config.pop("isotropic_bias", False)
        precision = readout_config.pop("precision", "float64")
        dipole_scale = readout_config.pop("dipole_scale", 1.0)
        alpha_scale = readout_config.pop("polarizability_scale", 1.0)
        alpha_types = readout_config.pop("polarizability_types", None)
        if readout_config:
            raise ValueError(f"Unknown dpa4c_readout keys: {sorted(readout_config)}")
        if tensor_product_layers != 2:
            raise ValueError("dpa4c_readout.num_tensor_product_layers must be 2")
        if activation != "norm_gate":
            raise ValueError("dpa4c_readout.activation must be 'norm_gate'")
        if normalization != DPA4CCGEquivariantReadout.normalization:
            raise ValueError(
                "dpa4c_readout.path_normalization must be "
                f"'{DPA4CCGEquivariantReadout.normalization}'"
            )
        if not isinstance(isotropic_bias, bool):
            raise TypeError("dpa4c_readout.isotropic_bias must be a boolean")
        if alpha_types is not None:
            if (
                not isinstance(alpha_types, list)
                or not alpha_types
                or any(not isinstance(name, str) for name in alpha_types)
                or len(set(alpha_types)) != len(alpha_types)
            ):
                raise ValueError(
                    "dpa4c_readout.polarizability_types must be a nonempty list "
                    "of unique element names"
                )
            unknown_types = set(alpha_types) - set(model.get_type_map())
            if unknown_types:
                raise ValueError(
                    f"Unknown polarizability types: {sorted(unknown_types)}"
                )
        for name, scale in (
            ("dipole_scale", dipole_scale),
            ("polarizability_scale", alpha_scale),
        ):
            if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"dpa4c_readout.{name} must be positive and finite")

        model.dpa4c_readout = None
        if enabled:
            channels = descriptor.degree_channels
            readout_type = (
                DPA4CCGEquivariantReadout
                if architecture == "cg_mlp"
                else DPA4CEquivariantReadout
            )
            readout_kwargs = {
                "scalar_dim": descriptor.get_dim_out(),
                "l1_channels": int(channels[1]),
                "l2_channels": int(channels[2]),
                "precision": precision,
            }
            if architecture == "cg_mlp":
                readout_kwargs.update(
                    hidden_irreps=hidden_irreps,
                    isotropic_bias=isotropic_bias,
                )
            else:
                readout_kwargs["hidden"] = hidden
            model.dpa4c_readout = readout_type(**readout_kwargs)
        model._compressed_moment_table = None
        model._compressed_moment_table_stride = DEFAULT_RADIAL_TABLE_STRIDE
        model.dpa4c_readout_config = {
            "enabled": enabled,
            "architecture": architecture,
            "neuron": list(hidden),
            "hidden_irreps": " + ".join(
                f"{width}x{irrep}"
                for width, irrep in zip(hidden_irreps, ("0e", "1o", "2e"), strict=True)
            ),
            "num_tensor_product_layers": tensor_product_layers,
            "activation": activation,
            "path_normalization": normalization,
            "isotropic_bias": isotropic_bias,
            "architecture_version": (
                DPA4CCGEquivariantReadout.architecture_version
                if architecture == "cg_mlp"
                else 0
            ),
            "precision": precision,
            "dipole_scale": float(dipole_scale),
            "polarizability_scale": float(alpha_scale),
            "polarizability_types": alpha_types,
        }
        model.induction_enabled = data.get("long_range", {}).get(
            "induction_enabled", True
        )
        model.trained_charge_filter = getattr(model, "trained_charge_filter", None)
        return model

    @torch.no_grad()
    def forward_polarizability(self, coord, atype, box=None, *, neighbor_method="auto"):
        """独立 alpha 推理：主干与张量读出，不调用 E/F、charge 或 LES。"""
        from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast

        if self.training:
            raise RuntimeError("forward_polarizability is an eval-only inference path")
        if self.dpa4c_readout is None:
            raise RuntimeError("no DPA4C tensor readout is configured")
        if atype.ndim != 2 or (atype < 0).any():
            raise ValueError(
                "alpha-only inference requires rectangular real-atom inputs"
            )
        if self.atomic_model.pair_exclude_types:
            raise NotImplementedError(
                "alpha-only graph does not accept pair exclusions"
            )
        nf, nloc = atype.shape
        descriptor = self.atomic_model.descriptor
        parameter = next(descriptor.parameters())
        positions = coord.reshape(nf, nloc, 3).to(dtype=parameter.dtype)
        cell = None if box is None else box.reshape(nf, 3, 3).to(dtype=parameter.dtype)
        compressed = bool(getattr(descriptor, "compress", False))
        graph = build_neighbor_graph_fast(
            positions,
            atype,
            cell,
            self.get_rcut(),
            method=neighbor_method,
            with_csr=compressed,
        )
        features = call_graph_with_moments(
            descriptor,
            graph,
            atype.reshape(-1),
            moment_table=(self._get_compressed_moment_table() if compressed else None),
            condition=(self._compressed_charge_spin if compressed else None),
        )
        alpha = self.dpa4c_readout(features, polarizability_only=True)["polarizability"]
        alpha = (
            alpha.reshape(nf, nloc, 3, 3)
            * self.dpa4c_readout_config["polarizability_scale"]
        )
        alpha = self._mask_polarizability(alpha, atype)
        return {"polar": alpha, "global_polar": alpha.sum(dim=1)}

    def _mask_polarizability(self, alpha, atype):
        """在 LES 诱导计算和性质输出前将指定物种之外的极化率置零。"""
        selected = self.dpa4c_readout_config.get("polarizability_types")
        if selected is None:
            return alpha
        type_map = self.get_type_map()
        allowed = torch.zeros_like(atype, dtype=torch.bool)
        for element in selected:
            allowed |= atype == type_map.index(element)
        return alpha * allowed[..., None, None]

    def _get_compressed_moment_table(self):
        """Return the ephemeral radial feature table for this frozen descriptor."""
        descriptor = self.atomic_model.descriptor
        if not getattr(descriptor, "compress", False):
            raise RuntimeError("DPA4C moment tables are only used after compression")
        table = getattr(self, "_compressed_moment_table", None)
        if table is None or table.descriptor is not descriptor:
            table = DPA4CMomentTable(
                descriptor,
                lmax=2,
                radial_stride=self._compressed_moment_table_stride,
            )
            self._compressed_moment_table = table
        table.ensure(self._compressed_charge_spin)
        return table

    def enable_compression(
        self,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
        *,
        charge_spin=None,
    ) -> None:
        """Compress the DPA4C backbone and pair it with the LES moment table."""
        previous_table = getattr(self, "_compressed_moment_table", None)
        previous_stride = getattr(
            self, "_compressed_moment_table_stride", DEFAULT_RADIAL_TABLE_STRIDE
        )
        self._compressed_moment_table = None
        self._compressed_moment_table_stride = float(table_stride_1)
        try:
            super().enable_compression(
                table_extrapolate=table_extrapolate,
                table_stride_1=table_stride_1,
                table_stride_2=table_stride_2,
                check_frequency=check_frequency,
                charge_spin=charge_spin,
            )
        except BaseException:
            self._compressed_moment_table = previous_table
            self._compressed_moment_table_stride = previous_stride
            raise

    @contextlib.contextmanager
    def local_long_range_capture(self):
        """Capture angular moments and SR features in the same graph pass."""
        descriptor = self.atomic_model.descriptor
        compressed = bool(getattr(descriptor, "compress", False))
        condition = self._compressed_charge_spin if compressed else None
        table = self._get_compressed_moment_table() if compressed else None
        with capture_dpa4c_moments(
            descriptor, moment_table=table, condition=condition
        ) as moments:
            with self._capturing_backbone() as captured:
                yield captured
            captured["moments_capture"] = moments

    def local_long_range_outputs(self, captured, atype, charge_spin=None, n_owned=None):
        nf, nloc = atype.shape
        descriptor = self.atomic_model.descriptor
        mask = charge_mask(self, atype)
        _, raw = self._charges_from_features(
            captured["features"],
            captured["rot_mat"],
            atype,
            charge_spin,
            mask,
            return_raw=True,
        )
        raw = raw * self.charge_scale
        tensor_features = graph_features_from_capture(
            descriptor,
            captured["moments_capture"]["scalar"],
            captured["moments_capture"]["rot_mat"],
            captured["moments_capture"]["atype"],
            captured["moments_capture"],
        )
        tensor_output = self.dpa4c_readout(tensor_features)
        u = tensor_output["dipole"].reshape(nf, nloc, 3)
        u = u * self.dpa4c_readout_config["dipole_scale"]
        alpha = tensor_output["polarizability"].reshape(nf, nloc, 3, 3)
        alpha = alpha * self.dpa4c_readout_config["polarizability_scale"]
        alpha = self._mask_polarizability(alpha, atype)
        count = nloc if n_owned is None else n_owned
        return {
            "raw_charge": raw[:, :count],
            "dipole": u[:, :count],
            "quadrupole": None,
            "polarizability": alpha[:, :count],
        }

    def _long_range(
        self, coord, atype, box, charge_spin, do_atomic_virial, shared=None
    ) -> dict[str, torch.Tensor]:
        """Evaluate charge and DPA4C multipoles in the same LES energy graph."""
        if do_atomic_virial:
            raise NotImplementedError("Per-atom LR virials are not defined")
        if shared is None:
            raise RuntimeError(
                "DPA4C multipole LES requires the shared descriptor path"
            )
        descriptor = self.atomic_model.descriptor
        capture = active_dpa4c_capture(descriptor)
        if capture is None or "scalar" not in capture or "moments" not in capture:
            raise RuntimeError("DPA4C moments were not captured for the LES pass")

        nf, nloc = atype.shape
        base_coord = coord.detach().reshape(nf, nloc, 3)
        base_box = None if box is None else box.detach().reshape(nf, 3, 3)
        leaf = base_coord.clone().requires_grad_(True)
        eps, strain = _symmetric_strain(coord.dtype, coord.device, batch=(nf,))
        positions = leaf @ strain.transpose(-1, -2)
        cell = None if box is None else base_box @ strain.transpose(-1, -2)
        mask = charge_mask(self, atype)
        local = self.local_long_range_outputs(
            {**shared, "moments_capture": capture}, atype, charge_spin
        )
        u, alpha = local["dipole"], local["polarizability"]
        raw = local["raw_charge"]
        total = 0.0 if charge_spin is None else charge_spin[:, 0]
        projected = project_to_total_charge(raw, total, mask=mask)
        charge = projected
        charge_filter = getattr(self, "effective_charge_filter", None)
        if charge_filter is not None:
            total = charge_spin[:, 0].to(charge.dtype)
            charge = filter_charges(charge, total, charge_filter, mask=mask)

        atom_energy, induced = self.long_range_energy(
            positions,
            charge,
            cell,
            mask=mask,
            u=u,
            alpha=alpha if self.induction_enabled else None,
            return_response=True,
        )
        edge_vec = shared["edge_vec"]
        gradients = torch.autograd.grad(
            atom_energy.sum(),
            [leaf, eps, edge_vec],
            create_graph=self.training,
            retain_graph=True,
        )
        force = -gradients[0]
        virial = -gradients[1]
        response_force, _, response_virial = edge_force_virial(
            gradients[2],
            edge_vec,
            shared["edge_index"],
            shared["edge_mask"],
            shared["n_node"],
        )
        force = force + response_force.reshape(nf, nloc, 3)
        response_virial = response_virial.reshape(nf, 3, 3)
        virial = virial + 0.5 * (response_virial + response_virial.transpose(-1, -2))

        scale = screening_factor(self.eps_inf)
        dipole = (u + induced) * scale
        reported_alpha = alpha
        global_alpha = reported_alpha.sum(dim=1)
        volume_alpha = global_alpha * 14.39964
        out = {
            "atom_energy": atom_energy,
            "energy": atom_energy.sum(dim=1),
            "force": force,
            "virial": virial.reshape(nf, 9),
            "charge": charge * scale,
            "charge_projection_shift": projection_shift(projected, raw, mask),
            "dipole": dipole,
            "permanent_dipole": u * scale,
            "induced_dipole": induced * scale,
            "polarizability": reported_alpha,
            "quadrupole": positions.new_zeros((nf, nloc, 3, 3)),
            "onsite_dipole": dipole,
            "global_onsite_dipole": dipole.sum(dim=1),
            "coordinate_branch_dipole": (
                (charge * scale).unsqueeze(-1) * positions + dipole
            ).sum(dim=1),
            "global_polarizability": global_alpha,
            "polarizability_volume": volume_alpha,
            "isotropic_polarizability_volume": (
                volume_alpha.diagonal(dim1=-2, dim2=-1).sum(-1) / 3
            ),
            "global_response_polarizability": (
                global_alpha * scale
                if self.induction_enabled
                else torch.zeros_like(global_alpha)
            ),
        }
        return out

    def forward(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        if self.dpa4c_readout is None:
            return super().forward(*args, **kwargs)

        descriptor = self.atomic_model.descriptor
        compressed = bool(getattr(descriptor, "compress", False))
        table = self._get_compressed_moment_table() if compressed else None
        condition = self._compressed_charge_spin if compressed else None
        with capture_dpa4c_moments(
            descriptor, moment_table=table, condition=condition
        ) as moment_capture:
            output = super().forward(*args, **kwargs)

        if "scalar" not in moment_capture or "moments" not in moment_capture:
            raise RuntimeError("DPA4C tensor readout failed to obtain its features")
        features = graph_features_from_capture(
            descriptor,
            moment_capture["scalar"],
            moment_capture["rot_mat"],
            moment_capture["atype"],
            moment_capture,
        )
        tensor_output = self.dpa4c_readout(features)
        atype = kwargs.get("atype", args[1] if len(args) > 1 else None)
        if atype is None:
            raise ValueError("atype is required for DPA4C tensor output reshaping")
        nf, nloc = atype.shape[:2]
        dipole = tensor_output["dipole"].reshape(nf, nloc, 3)
        polarizability = tensor_output["polarizability"].reshape(nf, nloc, 3, 3)
        output["atomic_intrinsic_dipole"] = (
            dipole * self.dpa4c_readout_config["dipole_scale"]
        )
        output["intrinsic_dipole"] = output["atomic_intrinsic_dipole"].sum(dim=1)
        output["atomic_polarizability"] = (
            polarizability * self.dpa4c_readout_config["polarizability_scale"]
        )
        output["atomic_polarizability"] = self._mask_polarizability(
            output["atomic_polarizability"], atype
        )
        output["polarizability"] = output["atomic_polarizability"].sum(dim=1)
        return output

    @property
    def uses_multipole_les(self):
        return isinstance(self.long_range_energy, LESMultipoleEnergy)

    def long_range_energy_for(self, cell, pbc, settings=None):
        """Select LES boundaries without routing through the scalar LR factory."""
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
        current = self.long_range_energy.serialize()
        settings = {**current, **_strip_comments(settings)}
        for key in ("method", "sigma", "norm_factor", "remove_self_interaction"):
            if settings[key] != current[key]:
                raise ValueError(f"LES {key} is fixed by training at {current[key]}")
        return settings

    def _install_long_range(self, settings):
        settings = self._checked_long_range(settings)
        settings.pop("method")
        self.long_range_energy = LESMultipoleEnergy(**settings)
        script = getattr(self, "model_def_script", None)
        if script:
            recorded = json.loads(script)
            recorded["long_range"].pop("pme", None)
            recorded["long_range"]["reciprocal"] = self.long_range_energy.serialize()
            self.model_def_script = json.dumps(recorded)

    def serialize(self) -> dict[str, Any]:
        data = super().serialize()
        data["type"] = MODEL_TYPE
        data["dpa4c_readout"] = copy.deepcopy(self.dpa4c_readout_config)
        data["long_range"]["reciprocal"] = self.long_range_energy.serialize()
        data["long_range"]["induction_enabled"] = self.induction_enabled
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "DPA4CReadoutModel":
        model_data = copy.deepcopy(data)
        readout_config = model_data.pop("dpa4c_readout", {})
        long_range_config = model_data.pop("long_range")
        model_data["type"] = "dp_lr"
        model = LongRangeEnergyModel.deserialize(model_data)
        model.__class__ = cls
        reciprocal = long_range_config["reciprocal"]
        if reciprocal.get("method") != "les":
            raise ValueError("Serialized DPA4C readout model is missing multipole LES")
        model.long_range_energy = LESMultipoleEnergy(
            **{key: value for key, value in reciprocal.items() if key != "method"}
        )
        model.charge_fitting = BaseFitting.deserialize(long_range_config["charge_net"])
        model.charge_scale = long_range_config.get("charge_scale", 1.0)
        model.trained_charge_filter = check_charge_filter(
            long_range_config.get("charge_filter")
        )
        descriptor = model.atomic_model.descriptor
        alpha_types = readout_config.get("polarizability_types")
        if alpha_types is not None:
            type_map = model.get_type_map()
            if (
                not isinstance(alpha_types, list)
                or not alpha_types
                or any(not isinstance(name, str) for name in alpha_types)
                or len(set(alpha_types)) != len(alpha_types)
                or set(alpha_types) - set(type_map)
            ):
                raise ValueError("Serialized polarizability_types are invalid")
        if readout_config.get("enabled", True):
            architecture = readout_config.get("architecture", "scalar_gated")
            common = {
                "scalar_dim": descriptor.get_dim_out(),
                "l1_channels": int(descriptor.degree_channels[1]),
                "l2_channels": int(descriptor.degree_channels[2]),
                "precision": readout_config.get("precision", "float64"),
            }
            if architecture == "cg_mlp":
                if readout_config.get("architecture_version") != (
                    DPA4CCGEquivariantReadout.architecture_version
                ):
                    raise ValueError("Unsupported serialized DPA4C CG readout version")
                if readout_config.get("path_normalization") != (
                    DPA4CCGEquivariantReadout.normalization
                ):
                    raise ValueError("Serialized DPA4C CG path normalization mismatch")
                model.dpa4c_readout = DPA4CCGEquivariantReadout(
                    **common,
                    hidden_irreps=parse_hidden_irreps(readout_config["hidden_irreps"]),
                    isotropic_bias=readout_config.get("isotropic_bias", False),
                )
            elif architecture == "scalar_gated":
                model.dpa4c_readout = DPA4CEquivariantReadout(
                    **common,
                    hidden=tuple(readout_config.get("neuron", [64, 64])),
                )
            else:
                raise ValueError(
                    f"Unsupported serialized DPA4C readout architecture: {architecture}"
                )
        else:
            model.dpa4c_readout = None
        model.dpa4c_readout_config = readout_config
        model._compressed_moment_table = None
        model._compressed_moment_table_stride = DEFAULT_RADIAL_TABLE_STRIDE
        model.induction_enabled = long_range_config.get("induction_enabled", True)
        model.model_def_script = data.get("model_def_script")
        return model
