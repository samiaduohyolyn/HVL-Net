"""Real-data one-batch ecological boundary pipeline check."""

from __future__ import annotations

import os
import argparse
from collections.abc import Sequence


def _device(device: str):
    """Resolve an available torch device for integration checks."""
    import torch

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; running full pipeline check on CPU.")
        return torch.device("cpu")
    return target_device


def _first_window(patch_size: int) -> list[dict[str, int]]:
    """Return one deterministic top-left square patch window."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    return [
        {
            "row_off": 0,
            "col_off": 0,
            "height": int(patch_size),
            "width": int(patch_size),
        }
    ]


def _assert_finite(name: str, tensor) -> None:
    """Raise when a pipeline tensor contains NaN or inf."""
    import torch

    if not torch.isfinite(tensor).all():
        raise AssertionError(f"{name} contains NaN or inf.")


def _assert_model_gradients(name: str, module) -> None:
    """Check at least one finite trainable parameter gradient."""
    import torch

    if not any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in module.parameters()
        if parameter.requires_grad
    ):
        raise AssertionError(f"{name} did not receive finite trainable gradients.")


def run_full_pipeline_batch_check(
    city: str = "IM",
    years: Sequence[int] | None = None,
    batch_size: int = 1,
    patch_size: int = 16,
    num_workers: int = 0,
    device: str = "cpu",
) -> None:
    """Pass one real loader batch through the current ecological pipeline."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch

    from datasets.climate import build_climate_dataloader
    from datasets.landcover import build_landcover_dataloader
    from datasets.ndvi_evi import build_vegetation_dataloader
    from losses.boundary_losses import EcologicalBoundaryLoss
    from models.decoder.boundary_head import GradientAwareBoundaryHead
    from models.encoders.climate.encoder import ClimateEncoder
    from models.encoders.landcover.encoder import LandcoverEncoder
    from models.encoders.vegetation.encoder import VegetationEncoder
    from models.fusion.landcover_prior_fusion import LandcoverPriorFusion
    from models.fusion.physics_guided_alignment import PhysicsGuidedAlignmentUnit
    from train_boundary import (
        _climate_batch_for_vegetation_windows,
        _co_registered_climate_inputs,
    )

    target_device = _device(device)
    selected_years = list(years) if years is not None else [2018, 2019, 2020, 2021, 2022, 2023]
    window = _first_window(patch_size)
    veg_loader = build_vegetation_dataloader(
        city=city,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="test",
        years=selected_years,
        windows=window,
    )
    land_loader = build_landcover_dataloader(
        city=city,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="test",
        windows=window,
    )
    # Load native climate once, then sample it onto the vegetation window. The
    # process branch must never pair a broad native context with vegetation by
    # array index.
    climate_loader = build_climate_dataloader(
        city=city,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="train",
        years=selected_years,
    )

    veg_batch = next(iter(veg_loader))
    climate_batch = _climate_batch_for_vegetation_windows(
        args=argparse.Namespace(
            city=city,
            root_dir="data",
            climate_patch_size=patch_size,
            num_workers=num_workers,
        ),
        windows=window,
        years=selected_years,
        climate_stats=climate_loader.dataset.normalization_stats,
        vegetation_grid=veg_loader.dataset.grid,
        dataset=climate_loader.dataset,
    )
    land_batch = next(iter(land_loader))
    if veg_batch["periods"] != climate_batch["periods"]:
        raise AssertionError("Vegetation and climate loader periods are not aligned.")

    vegetation = veg_batch["veg"].to(target_device)
    aligned_climate = climate_batch["aligned_climate"].to(target_device)
    aligned_validity = climate_batch["aligned_valid_mask"].to(target_device)
    climate, climate_validity, process_climate, process_validity = (
        _co_registered_climate_inputs(
            aligned_climate,
            aligned_validity,
            encoder_size=(patch_size, patch_size),
        )
    )
    landcover = land_batch["landcover"].to(target_device)
    climate_stats = climate_batch["metadata"]["normalization"]
    embed_dim = 48
    vegetation_encoder = VegetationEncoder(
        d_model=32,
        embed_dim=embed_dim,
        depth=1,
        num_heads=4,
        max_pixels_per_chunk=256,
        dropout=0.0,
    ).to(target_device)
    climate_encoder = ClimateEncoder(
        d_model=32,
        embed_dim=embed_dim,
        depth=1,
        num_heads=4,
        max_pixels_per_chunk=256,
        dropout=0.0,
    ).to(target_device)
    landcover_encoder = LandcoverEncoder(
        embed_dim=embed_dim,
        hidden_dim=32,
        depth=1,
        dropout=0.0,
    ).to(target_device)
    physics_alignment = PhysicsGuidedAlignmentUnit(
        embed_dim=embed_dim,
        num_heads=4,
        max_query_tokens_per_chunk=256,
        dropout=0.0,
    ).to(target_device)
    landcover_fusion = LandcoverPriorFusion(
        embed_dim=embed_dim,
        num_heads=4,
        max_query_tokens_per_chunk=256,
        dropout=0.0,
    ).to(target_device)
    boundary_head = GradientAwareBoundaryHead(
        embed_dim=embed_dim,
        hidden_dim=32,
        dropout=0.0,
    ).to(target_device)
    loss_fn = EcologicalBoundaryLoss()

    z_veg = vegetation_encoder(vegetation)
    z_climate = climate_encoder(climate, valid_mask=climate_validity)
    z_land = landcover_encoder(landcover)
    z_vc = physics_alignment(
        z_veg=z_veg,
        z_climate=z_climate,
        x_climate=process_climate,
        x_vegetation=vegetation,
        climate_valid_mask=process_validity,
        climate_stats=climate_stats,
    )
    z_all = landcover_fusion(z_vc=z_vc, z_land=z_land)
    boundary_logits = boundary_head(z_all)
    total_loss, _diagnostics = loss_fn(
        boundary_logits=boundary_logits,
        landcover=landcover,
        z_all=z_all,
        veg_features=vegetation,
        x_climate=process_climate,
        climate_stats=climate_stats,
    )

    tensors = {
        "vegetation": vegetation,
        "climate": climate,
        "landcover": landcover.float(),
        "z_veg": z_veg,
        "z_climate": z_climate,
        "z_land": z_land,
        "z_vc": z_vc,
        "z_all": z_all,
        "boundary_logits": boundary_logits,
        "total_loss": total_loss,
    }
    for name, tensor in tensors.items():
        _assert_finite(name, tensor)
    expected_boundary_shape = (
        vegetation.shape[0],
        1,
        vegetation.shape[-2],
        vegetation.shape[-1],
    )
    if tuple(boundary_logits.shape) != expected_boundary_shape:
        raise AssertionError(
            f"boundary_logits shape {tuple(boundary_logits.shape)} != {expected_boundary_shape}."
        )

    total_loss.backward()
    for name, module in (
        ("VegetationEncoder", vegetation_encoder),
        ("ClimateEncoder", climate_encoder),
        ("LandcoverEncoder", landcover_encoder),
        ("PhysicsGuidedAlignmentUnit", physics_alignment),
        ("LandcoverPriorFusion", landcover_fusion),
        ("GradientAwareBoundaryHead", boundary_head),
    ):
        _assert_model_gradients(name, module)

    print("Full pipeline batch check passed:")
    print(f"  vegetation: {tuple(vegetation.shape)}")
    print(f"  climate: {tuple(climate.shape)}")
    print(f"  landcover: {tuple(landcover.shape)}")
    print(f"  Z_veg: {tuple(z_veg.shape)}")
    print(f"  Z_climate: {tuple(z_climate.shape)}")
    print(f"  Z_land: {tuple(z_land.shape)}")
    print(f"  Z_vc: {tuple(z_vc.shape)}")
    print(f"  Z_all: {tuple(z_all.shape)}")
    print(f"  boundary_logits: {tuple(boundary_logits.shape)}")
    print(f"  total_loss: {float(total_loss.detach().cpu()):.6f}")
