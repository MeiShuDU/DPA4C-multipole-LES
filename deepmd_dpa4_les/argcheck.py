"""Register the input schema without modifying DeePMD-kit's sources."""

import copy

from dargs import Argument, Variant
from deepmd.utils.argcheck import (
    descrpt_args_plugin,
    fitting_args_plugin,
    model_args_plugin,
)

from deepmd_dpa4_les._runtime.charge import CHARGE_VAR_NAME
from deepmd_dpa4_les._runtime.schema import (
    _long_range_args,
    charge_fitting_args,
    dp_lr_model_args,
)

from . import DPA4C_MODEL_TYPE, LEGACY_DPA4C_MODEL_TYPE, MODEL_TYPE

try:
    fitting_args_plugin.get_argument(CHARGE_VAR_NAME)
except KeyError:
    fitting_args_plugin.register(CHARGE_VAR_NAME)(charge_fitting_args)


def _dpa4_long_range_args():
    block = _long_range_args()
    reference = block.sub_fields["reciprocal"]
    reference_fields = [
        copy.deepcopy(arg)
        for key, arg in reference.sub_fields.items()
        if key != "method"
    ]
    les_fields = [
        Argument("boundary", str, optional=True, default="periodic"),
        Argument(
            "dl",
            float,
            optional=True,
            default=2.0,
            doc="LES reciprocal cutoff resolution in angstrom: kmax=2*pi/dl.",
        ),
        Argument(
            "sigma",
            float,
            optional=True,
            default=1.0,
            doc="LES Gaussian width in angstrom, fixed between training and MD.",
        ),
        Argument("remove_self_interaction", bool, optional=True, default=True),
        Argument(
            "norm_factor",
            float,
            optional=True,
            default=90.4756,
            doc="LES prefactor, 1/(2*epsilon_0) for e, angstrom and eV units.",
        ),
    ]
    block.sub_fields["reciprocal"] = Argument(
        "reciprocal",
        dict,
        [],
        [
            Variant(
                "method",
                [
                    Argument(name, dict, copy.deepcopy(reference_fields))
                    for name in ("pme", "ewald", "isolated")
                ]
                + [Argument("les", dict, les_fields)],
                optional=True,
                default_tag="pme",
            )
        ],
        alias=["pme"],
        optional=True,
        default={},
    )
    block.sub_fields["multipole_net"] = Argument(
        "multipole_net",
        dict,
        [
            Argument(
                "max_order",
                int,
                optional=True,
                default=2,
                doc="LES moments: 0=charges, 1=charges+dipoles, 2=add quadrupoles.",
            ),
            Argument("neuron", list[int], optional=True, default=[32, 16]),
            Argument("precision", str, optional=True, default="float64"),
            Argument("seed", int, optional=True, default=17),
        ],
        optional=True,
        default=None,
        doc="Invariant edge MLP for covariant u and traceless Q; method='les' only.",
    )
    block.sub_fields["alpha_net"] = Argument(
        "alpha_net",
        dict,
        [
            Argument("neuron", list[int], optional=True, default=[32, 16]),
            Argument("precision", str, optional=True, default="float64"),
            Argument("seed", int, optional=True, default=19),
            Argument(
                "output_scale",
                float,
                optional=True,
                default=1.0,
                doc="Positive alpha output multiplier before the LES response.",
            ),
        ],
        optional=True,
        default=None,
        doc="Symmetric alpha for LES induced dipoles; no positivity transform.",
    )
    block.sub_fields["charge_scale"] = Argument(
        "charge_scale",
        float,
        optional=True,
        default=1.0,
        doc="Charge head output scale before total-charge projection.",
    )
    tensor_fields = []
    for name in ("dipole", "polarizability"):
        fields = [
            Argument("enabled", bool, optional=True, default=True),
            Argument("neuron", list[int], optional=True, default=[120, 120, 120]),
            Argument("resnet_dt", bool, optional=True, default=True),
            Argument("activation_function", str, optional=True, default="tanh"),
            Argument("precision", str, optional=True, default="float64"),
            Argument(
                "seed", int, optional=True, default=17 if name == "dipole" else 19
            ),
            Argument("sel_type", [list[int], int, None], optional=True, default=None),
            Argument("exclude_types", list[int], optional=True, default=[]),
            Argument("output_scale", float, optional=True, default=1.0),
        ]
        fields.append(
            Argument(
                "representation",
                str,
                optional=True,
                default="native",
                doc="Native scalar gates or direct equivariant channel projections.",
            )
        )
        if name == "polarizability":
            fields += [
                Argument(
                    "alpha_irreps",
                    str,
                    optional=True,
                    doc="mace_linear branches: 0e+1o+2e.",
                ),
                Argument("alpha_1o_linear_w_pos", bool, optional=True),
                Argument("scalar_bias", bool, optional=True),
                Argument("fit_diag", bool, optional=True, default=True),
                Argument("shift_diag", bool, optional=True, default=True),
                Argument("scale", [list[float], float], optional=True, default=1.0),
                Argument(
                    "positive_definite",
                    bool,
                    optional=True,
                    default=False,
                    doc=(
                        "Use output_scale * A A^T + eigenvalue_floor * I, "
                        "with A the native polar output."
                    ),
                ),
                Argument(
                    "eigenvalue_floor",
                    float,
                    optional=True,
                    default=1e-6,
                    doc=(
                        "Positive floor in native LES alpha units, "
                        "applied before masks and after output scaling."
                    ),
                ),
            ]
        tensor_fields.append(Argument(name, dict, fields, optional=True, default=None))
    block.sub_fields["tensor_fitting"] = Argument(
        "tensor_fitting",
        dict,
        tensor_fields,
        optional=True,
        default=None,
        doc="Native, explicit l=2 or MACE-style linear tensor heads.",
    )
    block.sub_fields["induction_enabled"] = Argument(
        "induction_enabled",
        bool,
        optional=True,
        default=True,
        doc="Include alpha response and induction energy in the LES kernel.",
    )
    return block


@model_args_plugin.register(DPA4C_MODEL_TYPE)
def dpa4c_readout_model_args() -> Argument:
    """注册从能量和力训练的 DPA4C 多极 LES 模型。"""
    model = copy.deepcopy(dp_lr_model_args())
    model.name = DPA4C_MODEL_TYPE
    model.alias = (LEGACY_DPA4C_MODEL_TYPE,)
    model.doc = (
        "DPA4C multipole LES potential trained on energy and force labels, "
        "with equivariant intrinsic dipole and polarizability readouts."
    )
    reciprocal = model.sub_fields["long_range"].sub_fields["reciprocal"]
    reciprocal.sub_fields.update(
        {
            "boundary": Argument("boundary", str, optional=True, default="periodic"),
            "dl": Argument("dl", float, optional=True, default=2.0),
            "sigma": Argument("sigma", float, optional=True, default=1.0),
            "remove_self_interaction": Argument(
                "remove_self_interaction", bool, optional=True, default=True
            ),
            "norm_factor": Argument(
                "norm_factor", float, optional=True, default=90.4756
            ),
        }
    )
    model.sub_fields["long_range"].sub_fields["induction_enabled"] = Argument(
        "induction_enabled",
        bool,
        optional=True,
        default=True,
        doc="Include polarizability response and induction energy in LES.",
    )
    model.sub_fields["dpa4c_readout"] = Argument(
        "dpa4c_readout",
        dict,
        [
            Argument("enabled", bool, optional=True, default=True),
            Argument(
                "architecture",
                str,
                optional=True,
                default="scalar_gated",
                doc="scalar_gated compatibility head or two-layer cg_mlp.",
            ),
            Argument("neuron", list[int], optional=True, default=[64, 64]),
            Argument(
                "hidden_irreps",
                str,
                optional=True,
                default="8x0e + 8x1o + 8x2e",
                doc="cg_mlp multiplicities, in the fixed 0e + 1o + 2e order.",
            ),
            Argument("num_tensor_product_layers", int, optional=True, default=2),
            Argument("activation", str, optional=True, default="norm_gate"),
            Argument(
                "path_normalization",
                str,
                optional=True,
                default="orthonormal_cg_path_rms",
            ),
            Argument("isotropic_bias", bool, optional=True, default=False),
            Argument("precision", str, optional=True, default="float64"),
            Argument("dipole_scale", float, optional=True, default=1.0),
            Argument("polarizability_scale", float, optional=True, default=1.0),
            Argument(
                "polarizability_types",
                list[str],
                optional=True,
                default=None,
                doc="只允许指定元素拥有原子极化率，其余元素张量置零。",
            ),
        ],
        optional=True,
        default={},
        doc=(
            "DPA4C equivariant property readout. The cg_mlp architecture uses "
            "two real-CG tensor-product blocks. Requires an uncompressed "
            "descriptor with lmax >= 2."
        ),
    )
    return model


@model_args_plugin.register(MODEL_TYPE)
def dpa4_les_model_args() -> Argument:
    return Argument(
        MODEL_TYPE,
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [descrpt_args_plugin.get_argument("dpa4")],
                        optional=True,
                        default_tag="dpa4",
                    )
                ],
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [fitting_args_plugin.get_argument("dpa4_ener")],
                        optional=True,
                        default_tag="dpa4_ener",
                    )
                ],
            ),
            Argument("model_branch_alias", list[str], optional=True, default=[]),
            Argument("info", dict, optional=True, default={}),
            Argument("use_compile", bool, optional=True, default=False),
            Argument("enable_tf32", bool, optional=True, default=False),
            _dpa4_long_range_args(),
        ],
        doc="Native DPA4/GLU energy and shared latent-charge electrostatics (pt_expt).",
    )


@fitting_args_plugin.register("dpa4_polar")
def dpa4_polar_fitting_args():
    """独立直接张量读出不提供能量、MLP 或介电参数。"""
    return [
        Argument("precision", str, optional=True, default="float64"),
        Argument("seed", int, optional=True, default=19),
        Argument("shift_diag", bool, optional=True, default=True),
    ]


@model_args_plugin.register("dpa4_polar")
def dpa4_polar_model_args():
    """复用 DPA4 描述符与原生 tensor loss 的最小独立模型。"""
    return Argument(
        "dpa4_polar",
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [descrpt_args_plugin.get_argument("dpa4")],
                        optional=True,
                        default_tag="dpa4",
                    )
                ],
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [fitting_args_plugin.get_argument("dpa4_polar")],
                        optional=True,
                        default_tag="dpa4_polar",
                    )
                ],
            ),
            Argument("model_branch_alias", list[str], optional=True, default=[]),
            Argument("info", dict, optional=True, default={}),
        ],
        doc="DPA4 l=0+l=2 supervised polarizability without energy or LES.",
    )
