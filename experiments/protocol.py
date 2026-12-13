"""Single source of truth for the paper comparison protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class PaperExperimentProtocol:
    name: str = "generalized_ecotone_paper"
    train_years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023)
    validation_years: tuple[int, ...] = (2024,)
    final_test_years: tuple[int, ...] = (2025,)
    epochs: int = 16
    steps_per_epoch: int = 500
    seeds: tuple[int, ...] = (17, 29, 43)
    weak_label_variant: str = "L4"
    deep_baseline_loss: str = "reliability_weighted"
    ecotone_belt_weight: float = 1.0
    vegetation_gradient_weight: float = 0.1
    embedding_gradient_weight: float = 0.0
    physics_gradient_weight: float = 0.1
    smoothness_weight: float = 0.03
    sparsity_weight: float = 0.0
    probability_mass_weight: float = 0.05
    multiscale_consistency_weight: float = 0.05
    weak_consistency_weight: float = 0.1
    weak_consistency_month_dropout: float = 0.15
    optimizer: str = "adamw"
    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-4
    grad_max_norm: float = 1.0
    batch_size: int = 1
    patch_size: int = 64
    climate_patch_size: int = 32
    full_map_patch_size: int = 64
    full_map_stride: int = 32
    full_map_merge_mode: str = "gaussian"
    full_map_merge_sigma_scale: float = 0.25
    boundary_threshold: float = 0.3
    classical_train_patches: int = 4000
    classical_pixels_per_patch: int = 75
    classical_max_train_samples: int = 300000

    @property
    def optimizer_steps(self) -> int:
        return int(self.epochs * self.steps_per_epoch)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["optimizer_steps"] = self.optimizer_steps
        return payload


PAPER_PROTOCOL = PaperExperimentProtocol()


def validate_deep_training_budget(
    *,
    epochs: int,
    steps_per_epoch: int | None,
    protocol_name: str,
    context: str,
) -> None:
    """Reject formal paper runs that do not use the shared update budget."""
    if str(protocol_name).strip().lower() != "paper":
        return
    actual_steps = 0 if steps_per_epoch is None else int(steps_per_epoch)
    if int(epochs) != PAPER_PROTOCOL.epochs or actual_steps != PAPER_PROTOCOL.steps_per_epoch:
        raise ValueError(
            f"{context} paper protocol requires epochs={PAPER_PROTOCOL.epochs} and "
            f"steps_per_epoch={PAPER_PROTOCOL.steps_per_epoch}; got epochs={int(epochs)}, "
            f"steps_per_epoch={actual_steps}. Use experiment_protocol=custom for a non-paper run."
        )


def validate_shared_deep_comparison_contract(
    args: Any,
    *,
    protocol_name: str,
    context: str,
) -> None:
    """Enforce non-architectural paper settings shared by all deep methods."""
    if str(protocol_name).strip().lower() != "paper":
        return
    errors: list[str] = []
    exact = {
        "batch_size": PAPER_PROTOCOL.batch_size,
        "train_patch_size": PAPER_PROTOCOL.patch_size,
        "climate_patch_size": PAPER_PROTOCOL.climate_patch_size,
        "full_map_eval_patch_size": PAPER_PROTOCOL.full_map_patch_size,
        "full_map_eval_stride": PAPER_PROTOCOL.full_map_stride,
        "full_map_eval_merge_mode": PAPER_PROTOCOL.full_map_merge_mode,
        "ecotone_loss_type": PAPER_PROTOCOL.deep_baseline_loss,
    }
    for key, expected in exact.items():
        actual = getattr(args, key, None)
        if actual != expected:
            errors.append(f"{key} must be {expected!r}, got {actual!r}")
    floating = {
        "lr": PAPER_PROTOCOL.learning_rate,
        "weight_decay": PAPER_PROTOCOL.weight_decay,
        "grad_max_norm": PAPER_PROTOCOL.grad_max_norm,
        "merge_sigma_scale": PAPER_PROTOCOL.full_map_merge_sigma_scale,
        "boundary_threshold": PAPER_PROTOCOL.boundary_threshold,
        "ecotone_belt_weight": PAPER_PROTOCOL.ecotone_belt_weight,
        "vegetation_gradient_weight": PAPER_PROTOCOL.vegetation_gradient_weight,
        "embedding_gradient_weight": PAPER_PROTOCOL.embedding_gradient_weight,
        "physics_gradient_weight": PAPER_PROTOCOL.physics_gradient_weight,
        "smoothness_weight": PAPER_PROTOCOL.smoothness_weight,
        "sparsity_weight": PAPER_PROTOCOL.sparsity_weight,
        "probability_mass_weight": PAPER_PROTOCOL.probability_mass_weight,
        "multiscale_consistency_weight": PAPER_PROTOCOL.multiscale_consistency_weight,
        "weak_consistency_weight": PAPER_PROTOCOL.weak_consistency_weight,
        "weak_consistency_month_dropout": PAPER_PROTOCOL.weak_consistency_month_dropout,
    }
    for key, expected in floating.items():
        actual = float(getattr(args, key, float("nan")))
        if not math.isclose(actual, float(expected), rel_tol=0.0, abs_tol=1.0e-12):
            errors.append(f"{key} must be {expected!r}, got {actual!r}")
    temporal_size = getattr(args, "temporal_model_input_size", PAPER_PROTOCOL.patch_size)
    if int(temporal_size) != PAPER_PROTOCOL.patch_size:
        errors.append(
            "temporal_model_input_size must equal the common training patch size for the paper table; "
            f"got {temporal_size!r}"
        )
    if int(getattr(args, "seed", -1)) not in PAPER_PROTOCOL.seeds:
        errors.append(f"seed must be one of {list(PAPER_PROTOCOL.seeds)}")
    if tuple(int(value) for value in getattr(args, "multiscale_consistency_scales", ())) != (1, 2, 4):
        errors.append("multiscale_consistency_scales must be [1, 2, 4]")
    for key in ("aux_landcover_weight", "weak_landcover_weight"):
        actual = float(getattr(args, key, float("nan")))
        if not math.isclose(actual, 0.0, rel_tol=0.0, abs_tol=1.0e-12):
            errors.append(f"{key} must be 0.0")
    if errors:
        raise ValueError(f"{context} shared paper-contract violation: " + "; ".join(errors))


def validate_shared_evaluation_contract(
    args: Any,
    *,
    protocol_name: str,
    context: str,
) -> None:
    """Enforce the model-independent full-map paper evaluation geometry."""
    if str(protocol_name).strip().lower() != "paper":
        return
    errors: list[str] = []
    exact = {
        "patch_size": PAPER_PROTOCOL.full_map_patch_size,
        "stride": PAPER_PROTOCOL.full_map_stride,
        "merge_mode": PAPER_PROTOCOL.full_map_merge_mode,
        "climate_patch_size": PAPER_PROTOCOL.climate_patch_size,
    }
    for key, expected in exact.items():
        actual = getattr(args, key, None)
        if actual != expected:
            errors.append(f"{key} must be {expected!r}, got {actual!r}")
    for key, expected in {
        "merge_sigma_scale": PAPER_PROTOCOL.full_map_merge_sigma_scale,
        "boundary_threshold": PAPER_PROTOCOL.boundary_threshold,
    }.items():
        actual = float(getattr(args, key, float("nan")))
        if not math.isclose(actual, float(expected), rel_tol=0.0, abs_tol=1.0e-12):
            errors.append(f"{key} must be {expected!r}, got {actual!r}")
    if errors:
        raise ValueError(f"{context} shared evaluation-contract violation: " + "; ".join(errors))


def training_budget_record(
    args: Any,
    *,
    family: str,
    actual_optimizer_steps: int | None = None,
) -> dict[str, Any]:
    """Return a schema-stable budget record for plotting and audit tables."""
    family_key = str(family)
    if family_key in {"proposed", "deep_baseline"}:
        epochs = int(getattr(args, "epochs", 0) or 0)
        steps = int(getattr(args, "steps_per_epoch", 0) or 0)
        record = {
            "budget_type": "optimizer_updates",
            "epochs": epochs,
            "steps_per_epoch": steps,
            "planned_optimizer_steps": epochs * steps,
            "budget_claim": "same_epochs_x_steps_approximate_compute_not_equal_theoretical_flops",
        }
        if actual_optimizer_steps is not None:
            record["actual_optimizer_steps"] = int(actual_optimizer_steps)
            record["completed_as_planned"] = int(actual_optimizer_steps) == epochs * steps
        return record
    if family_key == "classical_ml":
        return {
            "budget_type": "training_samples",
            "train_patches": int(getattr(args, "train_patches", 0) or 0),
            "pixels_per_patch": int(getattr(args, "pixels_per_patch", 0) or 0),
            "max_train_samples": int(getattr(args, "max_train_samples", 0) or 0),
            "budget_claim": "shared_training_sample_cap_not_optimizer_updates",
        }
    return {
        "budget_type": "deterministic_no_training",
        "planned_optimizer_steps": 0,
        "budget_claim": "not_applicable",
    }


__all__ = [
    "PAPER_PROTOCOL",
    "PaperExperimentProtocol",
    "training_budget_record",
    "validate_deep_training_budget",
    "validate_shared_deep_comparison_contract",
    "validate_shared_evaluation_contract",
]
