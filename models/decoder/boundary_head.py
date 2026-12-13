"""Gradient-aware ecological boundary detection head.

The decoder predicts boundary intensity from a final multimodal ecological
representation. It is intentionally not a landcover classifier: explicit
embedding gradients expose ecological state discontinuities while a compact
CNN context branch stabilizes local boundary responses.
"""

from __future__ import annotations

import os

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.encoders.common import ConvNormAct2d, ResidualConvBlock2d


class GradientAwareBoundaryHead(nn.Module):
    """Decode ecological boundary logits from channel-last embeddings.

    Input:
        z_all: Final multimodal ecological embeddings [B, H, W, D].

    Output:
        boundary_logits: Boundary intensity logits [B, 1, H, W].
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if eps <= 0.0:
            raise ValueError("eps must be positive.")

        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.eps = float(eps)

        # Sobel kernels are fixed first-order spatial derivative operators.
        sobel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
            dtype=torch.float32,
        ).unsqueeze(0) / 8.0
        sobel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            dtype=torch.float32,
        ).unsqueeze(0) / 8.0
        self.register_buffer("sobel_x", sobel_x, persistent=True)
        self.register_buffer("sobel_y", sobel_y, persistent=True)

        self.gradient_projection = nn.Sequential(
            ConvNormAct2d(embed_dim, hidden_dim, kernel_size=1, dropout=dropout),
            ConvNormAct2d(hidden_dim, hidden_dim, kernel_size=3, dropout=dropout),
        )
        self.context_branch = nn.Sequential(
            ConvNormAct2d(embed_dim, hidden_dim, kernel_size=3, dropout=dropout),
            ResidualConvBlock2d(hidden_dim, dropout=dropout),
            ResidualConvBlock2d(hidden_dim, dropout=dropout),
        )
        self.fusion = nn.Sequential(
            ConvNormAct2d(2 * hidden_dim, hidden_dim, kernel_size=3, dropout=dropout),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

    def _validate_input(self, z_all: Tensor) -> None:
        """Validate channel-last ecological embedding input."""
        if z_all.dim() != 4:
            raise ValueError(f"Expected z_all [B, H, W, D], got {tuple(z_all.shape)}.")
        if z_all.shape[-1] != self.embed_dim:
            raise ValueError(
                f"Expected channel-last embedding dimension D={self.embed_dim}, "
                f"got last dimension {z_all.shape[-1]}."
            )

    def _depthwise_sobel(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute per-embedding-channel Sobel gradients for [B, D, H, W]."""
        channels = x.shape[1]
        sobel_x = self.sobel_x.to(dtype=x.dtype).expand(channels, -1, -1, -1)
        sobel_y = self.sobel_y.to(dtype=x.dtype).expand(channels, -1, -1, -1)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
        grad_x = F.conv2d(x_pad, sobel_x, padding=0, groups=channels)
        grad_y = F.conv2d(x_pad, sobel_y, padding=0, groups=channels)
        return grad_x, grad_y

    def forward(
        self,
        z_all: Tensor,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Predict boundary logits from ecological embeddings.

        Args:
            z_all: Final multimodal ecological embedding [B, H, W, D].
            return_aux: Include sigmoid probabilities and branch features when
                True.

        Returns:
            Boundary logits [B, 1, H, W], or an auxiliary dictionary with
            logits, probability, embedding gradient magnitude, and branch
            feature tensors.
        """
        self._validate_input(z_all)
        x = z_all.permute(0, 3, 1, 2).contiguous()  # [B, D, H, W]
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0e4, neginf=-1.0e4)

        grad_x, grad_y = self._depthwise_sobel(x)
        grad_magnitude = torch.sqrt(grad_x.square() + grad_y.square() + self.eps)
        grad_magnitude = torch.nan_to_num(
            grad_magnitude,
            nan=0.0,
            posinf=1.0e4,
            neginf=0.0,
        )

        grad_features = self.gradient_projection(grad_magnitude)
        context_features = self.context_branch(x)
        boundary_logits = self.fusion(torch.cat((grad_features, context_features), dim=1))
        boundary_logits = torch.nan_to_num(
            boundary_logits,
            nan=0.0,
            posinf=1.0e4,
            neginf=-1.0e4,
        )
        if not return_aux:
            return boundary_logits

        return {
            "boundary_logits": boundary_logits,
            "boundary_prob": torch.sigmoid(boundary_logits),
            "grad_magnitude": grad_magnitude,
            "grad_features": grad_features,
            "context_features": context_features,
        }


def _count_trainable_parameters(module: nn.Module) -> int:
    """Return trainable parameter count for smoke-test reporting."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def run_boundary_head_smoke_test(device: str = "cpu") -> None:
    """Verify boundary head tensor contracts, numerics, and gradients."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    torch.manual_seed(37)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; running boundary head smoke test on CPU.")
        target_device = torch.device("cpu")

    batch_size, height, width, embed_dim = 2, 16, 16, 48
    head = GradientAwareBoundaryHead(
        embed_dim=embed_dim,
        hidden_dim=32,
        dropout=0.0,
    ).to(target_device)
    constant_map = torch.ones(
        batch_size,
        embed_dim,
        height,
        width,
        device=target_device,
    )
    grad_x, grad_y = head._depthwise_sobel(constant_map)
    if not torch.allclose(grad_x, torch.zeros_like(grad_x), atol=1e-6):
        raise AssertionError("Reflect-padded Sobel x created constant-map edge gradients.")
    if not torch.allclose(grad_y, torch.zeros_like(grad_y), atol=1e-6):
        raise AssertionError("Reflect-padded Sobel y created constant-map edge gradients.")
    z_all = torch.randn(
        batch_size,
        height,
        width,
        embed_dim,
        device=target_device,
        requires_grad=True,
    )

    result = head(z_all, return_aux=True)
    boundary_logits = result["boundary_logits"]
    boundary_prob = result["boundary_prob"]
    grad_magnitude = result["grad_magnitude"]
    expected_logits_shape = (batch_size, 1, height, width)
    if tuple(boundary_logits.shape) != expected_logits_shape:
        raise AssertionError(f"Unexpected boundary logits shape {tuple(boundary_logits.shape)}.")
    if tuple(boundary_prob.shape) != expected_logits_shape:
        raise AssertionError(f"Unexpected boundary probability shape {tuple(boundary_prob.shape)}.")
    if tuple(grad_magnitude.shape) != (batch_size, embed_dim, height, width):
        raise AssertionError(f"Unexpected gradient magnitude shape {tuple(grad_magnitude.shape)}.")
    if boundary_prob.min().item() < 0.0 or boundary_prob.max().item() > 1.0:
        raise AssertionError("Boundary probabilities must stay within [0, 1].")
    for name, tensor in result.items():
        if not torch.isfinite(tensor).all():
            raise AssertionError(f"{name} contains NaN or inf.")

    loss = (
        boundary_logits.square().mean()
        + boundary_prob.mean()
        + grad_magnitude.mean()
        + result["grad_features"].square().mean()
        + result["context_features"].square().mean()
    )
    loss.backward()
    if z_all.grad is None or not torch.isfinite(z_all.grad).all():
        raise AssertionError("Boundary head did not return finite gradients to z_all.")
    if not any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in head.parameters()
        if parameter.requires_grad
    ):
        raise AssertionError("Boundary head parameters did not receive finite gradients.")

    print(
        "GradientAwareBoundaryHead smoke test passed:",
        f"boundary_logits={tuple(boundary_logits.shape)}",
        f"boundary_prob={tuple(boundary_prob.shape)}",
        f"grad_magnitude={tuple(grad_magnitude.shape)}",
        f"trainable_params={_count_trainable_parameters(head):,}",
    )


if __name__ == "__main__":
    run_boundary_head_smoke_test()
