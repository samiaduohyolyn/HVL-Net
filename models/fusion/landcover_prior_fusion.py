"""Static landcover prior fusion for ecological boundary representations.

Landcover is treated as a soft surface prior. The climate-aware vegetation
state remains the residual trunk so static surface categories cannot replace
dynamic vegetation-climate evidence.
"""

from __future__ import annotations

import os

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _LandcoverCrossAttention(nn.Module):
    """Cross-attend vegetation-climate state tokens to landcover prior tokens."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        local_window_size: int | None = None,
        max_query_tokens_per_chunk: int | None = 1024,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        if local_window_size is not None and local_window_size <= 0:
            raise ValueError("local_window_size must be positive or None.")

        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.local_window_size = local_window_size
        self.max_query_tokens_per_chunk = max_query_tokens_per_chunk

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.output = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def _split_heads(self, tokens: Tensor) -> Tensor:
        """Convert [B, N, D] tokens to [B, heads, N, d_head]."""
        batch_size, token_count, _ = tokens.shape
        return tokens.view(batch_size, token_count, self.num_heads, self.head_dim).transpose(1, 2)

    def _attention_tokens(
        self,
        query_tokens: Tensor,
        prior_tokens: Tensor,
        key_valid: Tensor | None = None,
    ) -> Tensor:
        """Attend token tensors and return landcover deltas [B, Nq, D]."""
        if query_tokens.dim() != 3 or prior_tokens.dim() != 3:
            raise ValueError("Cross-attention expects [B, N, D] token tensors.")
        if query_tokens.shape[0] != prior_tokens.shape[0]:
            raise ValueError("Query and landcover token batch sizes must match.")
        if query_tokens.shape[-1] != self.embed_dim or prior_tokens.shape[-1] != self.embed_dim:
            raise ValueError(f"Cross-attention token embeddings must have D={self.embed_dim}.")

        query = self._split_heads(self.query(query_tokens))
        key = self._split_heads(self.key(prior_tokens))
        value = self._split_heads(self.value(prior_tokens))
        if key_valid is not None:
            if key_valid.shape != prior_tokens.shape[:2]:
                raise ValueError("key_valid must have shape [B, Nk].")
            key_valid = key_valid.bool()

        query_count = query.shape[2]
        chunk_size = self.max_query_tokens_per_chunk or query_count
        chunk_size = max(int(chunk_size), 1)
        key_t = key.transpose(-2, -1)
        outputs: list[Tensor] = []
        for start in range(0, query_count, chunk_size):
            stop = min(start + chunk_size, query_count)
            logits = torch.matmul(query[:, :, start:stop], key_t) * self.scale
            if key_valid is not None:
                logits = logits.masked_fill(~key_valid[:, None, None, :], -1.0e4)
            attention = torch.softmax(logits.float(), dim=-1).to(dtype=value.dtype)
            attention = self.attention_dropout(attention)
            outputs.append(torch.matmul(attention, value))

        attended = torch.cat(outputs, dim=2)
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(query_tokens.shape[0], query_tokens.shape[1], self.embed_dim)
        return self.output(attended)

    @staticmethod
    def _partition_windows(x: Tensor, window_size: int) -> tuple[Tensor, Tensor, tuple[int, int]]:
        """Partition [B, H, W, D] tensors into padded non-overlapping windows."""
        batch_size, height, width, channels = x.shape
        pad_height = (window_size - height % window_size) % window_size
        pad_width = (window_size - width % window_size) % window_size
        channel_first = F.pad(
            x.permute(0, 3, 1, 2),
            (0, pad_width, 0, pad_height),
            mode="constant",
            value=0.0,
        )
        padded = channel_first.permute(0, 2, 3, 1).contiguous()
        padded_height, padded_width = padded.shape[1:3]

        valid = torch.ones((batch_size, 1, height, width), dtype=torch.bool, device=x.device)
        valid = F.pad(valid, (0, pad_width, 0, pad_height), value=False)[:, 0]

        windows = padded.view(
            batch_size,
            padded_height // window_size,
            window_size,
            padded_width // window_size,
            window_size,
            channels,
        )
        windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, window_size * window_size, channels)

        valid_windows = valid.view(
            batch_size,
            padded_height // window_size,
            window_size,
            padded_width // window_size,
            window_size,
        )
        valid_windows = valid_windows.permute(0, 1, 3, 2, 4).contiguous()
        valid_windows = valid_windows.view(-1, window_size * window_size)
        return windows, valid_windows, (padded_height, padded_width)

    @staticmethod
    def _merge_windows(
        windows: Tensor,
        batch_size: int,
        height: int,
        width: int,
        window_size: int,
        padded_size: tuple[int, int],
    ) -> Tensor:
        """Restore [B, H, W, D] tensors from non-overlapping windows."""
        padded_height, padded_width = padded_size
        channels = windows.shape[-1]
        merged = windows.view(
            batch_size,
            padded_height // window_size,
            padded_width // window_size,
            window_size,
            window_size,
            channels,
        )
        merged = merged.permute(0, 1, 3, 2, 4, 5).contiguous()
        merged = merged.view(batch_size, padded_height, padded_width, channels)
        return merged[:, :height, :width].contiguous()

    def forward(self, z_vc: Tensor, z_land: Tensor) -> Tensor:
        """Return static-prior deltas with shape [B, H, W, D]."""
        if z_vc.shape != z_land.shape:
            raise ValueError("z_vc and z_land must share [B, H, W, D] before fusion.")
        if z_vc.dim() != 4:
            raise ValueError(f"Expected channel-last spatial embeddings, got {tuple(z_vc.shape)}.")
        batch_size, height, width, channels = z_vc.shape
        if channels != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {channels}.")

        if self.local_window_size is None:
            query_tokens = z_vc.reshape(batch_size, height * width, channels)
            prior_tokens = z_land.reshape(batch_size, height * width, channels)
            delta = self._attention_tokens(query_tokens, prior_tokens)
            return delta.reshape(batch_size, height, width, channels)

        query_windows, query_valid, padded_size = self._partition_windows(
            z_vc, self.local_window_size
        )
        prior_windows, prior_valid, prior_padded_size = self._partition_windows(
            z_land, self.local_window_size
        )
        if padded_size != prior_padded_size:
            raise RuntimeError("Local landcover attention window padding is inconsistent.")
        delta_windows = self._attention_tokens(
            query_windows,
            prior_windows,
            key_valid=prior_valid,
        )
        delta_windows = delta_windows * query_valid.unsqueeze(-1).to(delta_windows.dtype)
        return self._merge_windows(
            delta_windows,
            batch_size=batch_size,
            height=height,
            width=width,
            window_size=self.local_window_size,
            padded_size=padded_size,
        )


class LandcoverPriorFusion(nn.Module):
    """Fuse static landcover priors into dynamic vegetation-climate embeddings.

    Input tensors must already be spatially aligned:
        z_vc: climate-aware vegetation state [B, H, W, D].
        z_land: static landcover prior [B, H, W, D].

    Landcover influences the output through a cross-attention delta and a
    learned residual gate, so the dynamic state remains the fusion anchor.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        local_window_size: int | None = None,
        max_query_tokens_per_chunk: int | None = 1024,
        context_kernel_size: int = 5,
        max_gate: float = 0.20,
        max_residual_ratio: float = 0.10,
        uncertainty_floor: float = 0.0,
        uncertainty_power: float = 2.0,
        detach_dynamic_context: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive.")
        if int(context_kernel_size) <= 0 or int(context_kernel_size) % 2 == 0:
            raise ValueError("context_kernel_size must be a positive odd integer.")
        if not 0.0 < float(max_gate) <= 1.0:
            raise ValueError("max_gate must lie in (0, 1].")
        if float(max_residual_ratio) <= 0.0:
            raise ValueError("max_residual_ratio must be positive.")
        if not 0.0 <= float(uncertainty_floor) <= 1.0:
            raise ValueError("uncertainty_floor must lie in [0, 1].")
        if float(uncertainty_power) <= 0.0:
            raise ValueError("uncertainty_power must be positive.")

        self.embed_dim = int(embed_dim)
        self.context_kernel_size = int(context_kernel_size)
        self.max_gate = float(max_gate)
        self.max_residual_ratio = float(max_residual_ratio)
        self.uncertainty_floor = float(uncertainty_floor)
        self.uncertainty_power = float(uncertainty_power)
        self.detach_dynamic_context = bool(detach_dynamic_context)
        self.cross_attention = _LandcoverCrossAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            local_window_size=local_window_size,
            max_query_tokens_per_chunk=max_query_tokens_per_chunk,
        )
        nn.init.zeros_(self.cross_attention.output[0].weight)
        nn.init.zeros_(self.cross_attention.output[0].bias)
        gate_hidden = max(embed_dim, 32)
        self.prior_gate = nn.Sequential(
            nn.LayerNorm(3 * embed_dim),
            nn.Linear(3 * embed_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        # Start as an identity refinement of the vegetation-climate trunk.
        # This prevents an untrained LC branch from degrading the dynamic state
        # and lets optimization opt into the static context only when useful.
        nn.init.zeros_(self.prior_gate[-1].weight)
        nn.init.constant_(self.prior_gate[-1].bias, -4.0)

    def _validate_inputs(self, z_vc: Tensor, z_land: Tensor) -> None:
        """Validate spatially aligned landcover fusion inputs."""
        if z_vc.dim() != 4 or z_land.dim() != 4:
            raise ValueError(
                "Expected z_vc and z_land [B, H, W, D], "
                f"got {tuple(z_vc.shape)} and {tuple(z_land.shape)}."
            )
        if z_vc.shape != z_land.shape:
            raise ValueError(
                "LandcoverPriorFusion requires equal batch, spatial, and embedding shapes; "
                f"got {tuple(z_vc.shape)} and {tuple(z_land.shape)}."
            )
        if z_vc.shape[-1] != self.embed_dim:
            raise ValueError(f"Expected embedding dim {self.embed_dim}, got {z_vc.shape[-1]}.")

    def forward(
        self,
        z_vc: Tensor,
        z_land: Tensor,
        dynamic_reliability: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        """Apply gated landcover prior refinement.

        Args:
            z_vc: Climate-aware vegetation embedding [B, H, W, D].
            z_land: Landcover prior embedding [B, H, W, D].
            dynamic_reliability: Process-evidence reliability in [0, 1]. LC
                is suppressed where the dynamic evidence is reliable.
            return_aux: Return residual diagnostics when True.

        Returns:
            Fused embeddings [B, H, W, D], or a dictionary containing
            ``z_all``, raw/normalized LC deltas, and the effective gate.
        """
        self._validate_inputs(z_vc, z_land)
        land_nchw = z_land.permute(0, 3, 1, 2).contiguous()
        padding = self.context_kernel_size // 2
        pad_mode = (
            "reflect"
            if land_nchw.shape[-2] > padding and land_nchw.shape[-1] > padding
            else "replicate"
        )
        padded_land = F.pad(
            land_nchw,
            (padding, padding, padding, padding),
            mode=pad_mode,
        )
        land_context = F.avg_pool2d(
            padded_land,
            kernel_size=self.context_kernel_size,
            stride=1,
        ).permute(0, 2, 3, 1).contiguous()
        # LC is a subordinate context branch. Detaching its query prevents the
        # static branch from reshaping the dynamic process trunk through an
        # indirect attention/gate gradient path; z_all still retains the exact
        # identity gradient from z_vc.
        dynamic_context = z_vc.detach() if self.detach_dynamic_context else z_vc
        delta_land = self.cross_attention(dynamic_context, land_context)

        # A small gate is not a real influence bound when the raw attention
        # residual can grow without limit. Normalize its per-pixel RMS to the
        # dynamic-state scale before applying the gate. The relative floor
        # keeps the exact-zero initialization well conditioned while ensuring
        # normalized_delta_rms never exceeds state_rms.
        state_rms = dynamic_context.square().mean(dim=-1, keepdim=True).add(1.0e-12).sqrt()
        raw_delta_rms = delta_land.square().mean(dim=-1, keepdim=True).add(1.0e-12).sqrt()
        normalization_floor = 0.10 * state_rms + 1.0e-6
        normalized_delta_land = delta_land * (
            state_rms / torch.maximum(raw_delta_rms, normalization_floor)
        )
        gate_features = torch.cat(
            (dynamic_context, land_context, normalized_delta_land),
            dim=-1,
        )
        gate_land = torch.sigmoid(self.prior_gate(gate_features)) * self.max_gate
        if dynamic_reliability is not None:
            if dynamic_reliability.dim() == 3:
                dynamic_reliability = dynamic_reliability.unsqueeze(-1)
            if dynamic_reliability.dim() != 4 or dynamic_reliability.shape[-1] != 1:
                raise ValueError("dynamic_reliability must have shape [B,H,W] or [B,H,W,1].")
            if dynamic_reliability.shape[:3] != z_vc.shape[:3]:
                reliability_nchw = dynamic_reliability.permute(0, 3, 1, 2).float()
                dynamic_reliability = F.interpolate(
                    reliability_nchw,
                    size=tuple(z_vc.shape[1:3]),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1).contiguous()
            dynamic_reliability = torch.nan_to_num(
                dynamic_reliability.to(device=z_vc.device, dtype=z_vc.dtype),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            uncertainty = self.uncertainty_floor + (1.0 - self.uncertainty_floor) * (
                1.0 - dynamic_reliability
            ).pow(self.uncertainty_power)
            gate_land = gate_land * uncertainty
        candidate_delta = gate_land * normalized_delta_land
        candidate_rms = candidate_delta.square().mean(dim=-1, keepdim=True).add(1.0e-12).sqrt()
        allowed = self.max_residual_ratio * state_rms
        residual_scale = torch.clamp(
            allowed / candidate_rms.clamp_min(1.0e-6),
            max=1.0,
        )
        effective_delta_land = candidate_delta * residual_scale
        z_all = z_vc + effective_delta_land
        if return_aux:
            return {
                "z_all": z_all,
                "gate_land": gate_land,
                "delta_land": delta_land,
                "normalized_delta_land": normalized_delta_land,
                "effective_delta_land": effective_delta_land,
            }
        return z_all


def _count_trainable_parameters(module: nn.Module) -> int:
    """Return trainable parameter count for a smoke-test report."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def run_landcover_prior_fusion_smoke_test(device: str = "cpu") -> None:
    """Verify landcover prior fusion shape, numerics, gates, and gradients."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    torch.manual_seed(29)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable; running landcover fusion smoke test on CPU.")
        target_device = torch.device("cpu")

    batch_size, height, width, embed_dim = 2, 16, 16, 48
    module = LandcoverPriorFusion(
        embed_dim=embed_dim,
        num_heads=4,
        dropout=0.0,
        max_query_tokens_per_chunk=64,
    ).to(target_device)
    z_vc = torch.randn(
        batch_size,
        height,
        width,
        embed_dim,
        device=target_device,
        requires_grad=True,
    )
    z_land = torch.randn(
        batch_size,
        height,
        width,
        embed_dim,
        device=target_device,
        requires_grad=True,
    )

    result = module(z_vc=z_vc, z_land=z_land, return_aux=True)
    z_all = result["z_all"]
    gate_land = result["gate_land"]
    delta_land = result["delta_land"]
    expected_embedding_shape = (batch_size, height, width, embed_dim)
    if tuple(z_all.shape) != expected_embedding_shape:
        raise AssertionError(f"Unexpected z_all shape {tuple(z_all.shape)}.")
    if tuple(delta_land.shape) != expected_embedding_shape:
        raise AssertionError(f"Unexpected delta_land shape {tuple(delta_land.shape)}.")
    if tuple(gate_land.shape) != (batch_size, height, width, 1):
        raise AssertionError(f"Unexpected gate_land shape {tuple(gate_land.shape)}.")
    for name, tensor in result.items():
        if not torch.isfinite(tensor).all():
            raise AssertionError(f"{name} contains NaN or inf.")
    if gate_land.min().item() < 0.0 or gate_land.max().item() > 1.0:
        raise AssertionError("Landcover residual gates must stay within [0, 1].")

    loss = z_all.square().mean() + gate_land.mean() + delta_land.square().mean()
    loss.backward()
    input_grads = {"z_vc": z_vc.grad, "z_land": z_land.grad}
    if any(gradient is None or not torch.isfinite(gradient).all() for gradient in input_grads.values()):
        raise AssertionError("Input gradient flow failed for landcover prior fusion.")
    if not any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in module.parameters()
        if parameter.requires_grad
    ):
        raise AssertionError("Landcover prior fusion parameters did not receive finite gradients.")

    print(
        "LandcoverPriorFusion smoke test passed:",
        f"z_all={tuple(z_all.shape)}",
        f"gate_land={tuple(gate_land.shape)}",
        f"delta_land={tuple(delta_land.shape)}",
        f"trainable_params={_count_trainable_parameters(module):,}",
    )


if __name__ == "__main__":
    run_landcover_prior_fusion_smoke_test()
