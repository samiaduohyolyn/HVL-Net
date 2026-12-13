"""Smoke tests for modality-specific ecological encoders.

This module is intentionally lightweight. It verifies tensor contracts and
basic numerical stability without introducing a training loop or downstream
fusion/decoder.
"""

from __future__ import annotations

import os


def _count_trainable_parameters(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def run_encoder_smoke_tests(device: str = "cpu") -> None:
    """Run dummy forward checks for vegetation, climate, and landcover encoders.

    Args:
        device: PyTorch device string. Use ``cpu`` by default; ``cuda`` is valid
            if the active environment has CUDA-enabled PyTorch.
    """
    # Some Windows geospatial/PyTorch environments load duplicate Intel OpenMP
    # runtimes. This stage is a smoke test, not training, so the workaround is
    # scoped here before importing torch.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    import torch

    from .climate.encoder import ClimateEncoder
    from .landcover.encoder import LandcoverEncoder
    from .vegetation.encoder import VegetationEncoder

    torch.manual_seed(42)
    target_device = torch.device(device)

    batch_size = 2
    time_steps = 12
    height = 8
    width = 7
    embed_dim = 48

    vegetation = VegetationEncoder(
        d_model=32,
        embed_dim=embed_dim,
        depth=2,
        num_heads=4,
        max_pixels_per_chunk=256,
    ).to(target_device)
    climate = ClimateEncoder(
        d_model=32,
        embed_dim=embed_dim,
        depth=1,
        num_heads=4,
        max_pixels_per_chunk=256,
    ).to(target_device)
    landcover = LandcoverEncoder(
        embed_dim=embed_dim,
        hidden_dim=32,
        depth=1,
    ).to(target_device)

    x_veg = torch.randn(batch_size, time_steps, 12, height, width, device=target_device)
    x_veg[:, :, 8] = 4.0   # VALID_OBS_COUNT
    x_veg[:, :, 9] = 0.0   # FILL_METHOD original
    x_veg[:, :, 10] = 0.0  # TEMPORAL_GAP_LENGTH
    x_veg[:, :, 11] = 0.0  # MASK_REASON valid
    x_veg[:, 4, 9] = 1.0
    x_veg[:, 4, 10] = 1.0
    x_veg[:, 4, 11] = 1.0

    x_climate = torch.randn(batch_size, time_steps, 6, height, width, device=target_device)
    x_land = torch.randint(0, 100, (batch_size, height, width), device=target_device)
    x_land[:, 0, 0] = 255

    vegetation.eval()
    climate.eval()
    landcover.eval()
    with torch.no_grad():
        vegetation_diagnostics = vegetation.input_diagnostics(x_veg)
        z_veg = vegetation(x_veg)
        z_climate = climate(x_climate)
        z_land = landcover(x_land)

    expected_shape = (batch_size, height, width, embed_dim)
    if vegetation_diagnostics["confidence"]["max"] <= 0.0:
        raise AssertionError("Vegetation diagnostics reported no confident tokens")
    checks = {
        "VegetationEncoder": (vegetation, z_veg),
        "ClimateEncoder": (climate, z_climate),
        "LandcoverEncoder": (landcover, z_land),
    }

    for name, (module, output) in checks.items():
        if tuple(output.shape) != expected_shape:
            raise AssertionError(f"{name} output shape {tuple(output.shape)} != {expected_shape}")
        if not torch.isfinite(output).all():
            raise AssertionError(f"{name} produced non-finite values")
        print(
            f"{name}: output={tuple(output.shape)}, "
            f"trainable_params={_count_trainable_parameters(module):,}"
        )

    print("Encoder smoke tests passed.")


if __name__ == "__main__":
    run_encoder_smoke_tests()
