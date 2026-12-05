"""Recorded, selectable model rungs.

The five stages are beam theory, section source, shell kinematics, loss model
and rotation terms. Today's production choices are the defaults, so an existing
solve that does not set them is unchanged. A higher rung is a labelled
variant until it is promoted. Selecting a variant records it; the production
path refuses it until a later step implements that rung.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .core.errors import ParameterError

STAGES = (
    "beam_theory",
    "section_source",
    "shell_kinematics",
    "loss_model",
    "rotation_terms",
)

RUNGS: dict[str, tuple[str, ...]] = {
    "beam_theory": ("euler_bernoulli", "timoshenko", "warping", "reddy", "gbt"),
    "section_source": ("elastodyn_scalars", "thin_wall", "coupled_6x6", "solid_2d"),
    "shell_kinematics": ("fsdt", "clpt", "condensed_refined_zigzag", "layerwise"),
    "loss_model": ("none", "prandtl", "prandtl_buhl"),
    "rotation_terms": ("none", "centrifugal", "centrifugal_coriolis", "added_mass"),
}

DEFAULT_RUNGS: dict[str, str] = {
    "beam_theory": "euler_bernoulli",
    "section_source": "elastodyn_scalars",
    "shell_kinematics": "fsdt",
    "loss_model": "none",
    "rotation_terms": "none",
}

LABELS: dict[tuple[str, str], str] = {
    ("beam_theory", "euler_bernoulli"): "Linear Euler-Bernoulli, 6 DOF",
    ("beam_theory", "timoshenko"): "Timoshenko with selective shear",
    ("beam_theory", "warping"): "Benscoter restrained warping, 7 DOF",
    ("beam_theory", "reddy"): "Third-order shear (Reddy / Levinson)",
    ("beam_theory", "gbt"): "Generalised beam theory",
    ("section_source", "elastodyn_scalars"): (
        "ElastoDyn flap and edge EI over E = 70e9; J_t stand-in"),
    ("section_source", "thin_wall"): "tidalshell thin-wall membrane (EA, EI, GJ, centres)",
    ("section_source", "coupled_6x6"): "anisotropic-section-model coupled thin-walled 6x6",
    ("section_source", "solid_2d"): "anisotropic-section-model solid 2D section",
    ("shell_kinematics", "fsdt"): "FSDT, shear factor 5/6",
    ("shell_kinematics", "clpt"): "Classical laminated plate",
    ("shell_kinematics", "condensed_refined_zigzag"): "Condensed refined zigzag, 6 DOF",
    ("shell_kinematics", "layerwise"): "Layerwise kinematics",
    ("loss_model", "none"): (
        "Annular momentum; no tip or hub loss; no high-induction correction"),
    ("loss_model", "prandtl"): "Prandtl tip and hub loss",
    ("loss_model", "prandtl_buhl"): (
        "Prandtl tip and hub loss and Buhl high-induction correction"),
    ("rotation_terms", "none"): "No rotating-frame terms",
    ("rotation_terms", "centrifugal"): "Centrifugal stiffening and spin softening",
    ("rotation_terms", "centrifugal_coriolis"): (
        "Centrifugal stiffening, spin softening, and Coriolis"),
    ("rotation_terms", "added_mass"): "Added mass in water (labelled model)",
}

#: 1d-fem element used on the default beam-theory rung.
BEAM_ELEMENT = "LinearEulerBernoulliBeamElement3D"
#: 1d-fem element used on the labelled Timoshenko rung.
TIMOSHENKO_ELEMENT = "LinearTimoshenkoBeamElement3D"

ROLE_DEFAULT = "default"
ROLE_VARIANT = "variant"

#: Rungs this checkout can run. Others stay labelled variants until implemented.
IMPLEMENTED_RUNGS: dict[str, frozenset[str]] = {
    "beam_theory": frozenset({"euler_bernoulli", "timoshenko"}),
    "section_source": frozenset({"elastodyn_scalars", "coupled_6x6"}),
    "shell_kinematics": frozenset({"fsdt", "condensed_refined_zigzag"}),
    "loss_model": frozenset({"none", "prandtl", "prandtl_buhl"}),
    "rotation_terms": frozenset({
        "none", "centrifugal", "centrifugal_coriolis", "added_mass"}),
}


@dataclass(frozen=True)
class ModelOptions:
    """The five selected rungs. Defaults are today's production choices."""

    beam_theory: str = "euler_bernoulli"
    section_source: str = "elastodyn_scalars"
    shell_kinematics: str = "fsdt"
    loss_model: str = "none"
    rotation_terms: str = "none"

    def __post_init__(self) -> None:
        for stage in STAGES:
            value = getattr(self, stage)
            allowed = RUNGS[stage]
            if value not in allowed:
                raise ParameterError(
                    f"options.{stage}: unknown rung {value!r}; held: {list(allowed)}")

    def role(self, stage: str) -> str:
        """``default`` if the selected rung is today's production choice."""
        if stage not in RUNGS:
            raise ParameterError(f"unknown model stage {stage!r}")
        if getattr(self, stage) == DEFAULT_RUNGS[stage]:
            return ROLE_DEFAULT
        return ROLE_VARIANT

    def variant_stages(self) -> tuple[str, ...]:
        """Stages whose selected rung is not the default."""
        return tuple(stage for stage in STAGES if self.role(stage) == ROLE_VARIANT)

    def record(self) -> dict[str, Any]:
        """The model block stored on the run header.

        Each stage names the selected rung, its role (default or labelled
        variant), the label, and the rungs the suite holds.
        """
        block: dict[str, Any] = {}
        for stage in STAGES:
            selected = getattr(self, stage)
            block[stage] = {
                "selected": selected,
                "label": LABELS[(stage, selected)],
                "role": self.role(stage),
                "held": list(RUNGS[stage]),
            }
        return block

    def require_production(self) -> None:
        """Refuse a labelled variant until that rung is promoted to the default."""
        for stage in self.variant_stages():
            raise ValueError(
                f"options.{stage}={getattr(self, stage)!r} is a labelled variant "
                "until it is promoted")

    def require_implemented(self) -> None:
        """Refuse a rung this checkout cannot run yet."""
        for stage in STAGES:
            self.require_stage(stage)

    def require_stage(self, stage: str) -> str:
        """Return the selected rung, or refuse one this checkout cannot run."""
        if stage not in RUNGS:
            raise ParameterError(f"unknown model stage {stage!r}")
        selected = str(getattr(self, stage))
        if selected not in IMPLEMENTED_RUNGS[stage]:
            raise ValueError(
                f"options.{stage}={selected!r} is a labelled variant "
                "until it is implemented")
        return selected


def options_of(params: object) -> ModelOptions:
    """``params.options`` when it is a :class:`ModelOptions`, else the defaults."""
    raw = getattr(params, "options", None)
    if isinstance(raw, ModelOptions):
        return raw
    return ModelOptions()


def production_options() -> ModelOptions:
    """Today's production rungs."""
    return ModelOptions()
