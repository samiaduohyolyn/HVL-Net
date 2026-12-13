"""Comparable, profiler-scoped efficiency measurements and artifacts."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from experiments.artifacts import created_at, run_id, write_artifact_manifest, write_table_bundle


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def runtime_metadata(device: torch.device) -> dict[str, Any]:
    """Return the hardware/software context required to interpret timings."""
    cuda_name: str | None = None
    cuda_capability: list[int] | None = None
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        cuda_name = torch.cuda.get_device_name(index)
        cuda_capability = list(torch.cuda.get_device_capability(index))
    return {
        "device": str(device),
        "hardware": cuda_name or "CPU",
        "cuda_capability": cuda_capability,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def profile_torch_model(
    *,
    model: nn.Module,
    forward_once: Callable[[], Any],
    device: torch.device,
    warmup: int,
    iterations: int,
    input_metadata: dict[str, Any],
    training_loss: Callable[[Any], Tensor] | None = None,
) -> dict[str, Any]:
    """Profile one representative patch without claiming exact theoretical FLOPs.

    ``supported_operator_flops_per_forward`` is the sum reported by
    ``torch.profiler``. Unsupported/custom operators are deliberately not
    imputed, so the value remains comparable only under the recorded runtime.
    """
    warmup = max(int(warmup), 0)
    iterations = int(iterations)
    if iterations <= 0:
        raise ValueError("iterations must be positive")

    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            forward_once()
        _synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        latencies_ms: list[float] = []
        for _ in range(iterations):
            _synchronize(device)
            started = time.perf_counter()
            forward_once()
            _synchronize(device)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        inference_peak_allocated = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )
        inference_peak_reserved = (
            int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
        )

        supported_flops: int | None = None
        profiler_error: str | None = None
        try:
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(ProfilerActivity.CUDA)
            with profile(activities=activities, with_flops=True) as profiler:
                forward_once()
                _synchronize(device)
            recognized = int(sum(int(event.flops or 0) for event in profiler.key_averages()))
            if recognized > 0:
                supported_flops = recognized
            else:
                profiler_error = "torch.profiler did not report FLOPs for any recognized operator"
        except Exception as exc:  # pragma: no cover - backend/build specific.
            profiler_error = f"{type(exc).__name__}: {exc}"

    training_peak_allocated: int | None = None
    training_peak_reserved: int | None = None
    training_memory_error: str | None = None
    if training_loss is not None:
        try:
            model.train()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            training_outputs = forward_once()
            loss = training_loss(training_outputs)
            if not isinstance(loss, Tensor) or loss.numel() != 1:
                raise TypeError("training_loss must return one scalar tensor")
            loss.backward()
            _synchronize(device)
            if device.type == "cuda":
                training_peak_allocated = int(torch.cuda.max_memory_allocated(device))
                training_peak_reserved = int(torch.cuda.max_memory_reserved(device))
            model.zero_grad(set_to_none=True)
        except Exception as exc:  # pragma: no cover - model-specific backward support.
            training_memory_error = f"{type(exc).__name__}: {exc}"
        finally:
            model.eval()

    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    trainable_parameter_count = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    state_bytes = int(
        sum(
            tensor.numel() * tensor.element_size()
            for tensor in list(model.parameters()) + list(model.buffers())
        )
    )
    return {
        "created_at": created_at(),
        **runtime_metadata(device),
        "input": dict(input_metadata),
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "model_state_bytes": state_bytes,
        "model_state_megabytes": float(state_bytes / (1024.0**2)),
        "supported_operator_flops_per_forward": supported_flops,
        "flops_scope": (
            "torch_profiler_recognized_operators_for_one_representative_forward; "
            "not_exact_theoretical_flops"
        ),
        "latency_ms_mean": float(np.mean(latencies_ms)),
        "latency_ms_std": float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0,
        "latency_ms_median": float(np.median(latencies_ms)),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "warmup_iterations": warmup,
        "timed_iterations": iterations,
        "inference_peak_cuda_allocated_bytes": inference_peak_allocated,
        "inference_peak_cuda_reserved_bytes": inference_peak_reserved,
        "training_step_peak_cuda_allocated_bytes": training_peak_allocated,
        "training_step_peak_cuda_reserved_bytes": training_peak_reserved,
        "profiler_error": profiler_error,
        "training_memory_error": training_memory_error,
    }


def write_efficiency_artifact(
    *,
    output_paths: dict[str, Path],
    run: dict[str, Any],
    protocol: dict[str, Any],
    profile: dict[str, Any],
) -> Path:
    """Write canonical JSON plus wide/long CSV+JSON files for paper plotting."""
    efficiency_dir = output_paths["efficiency"]
    efficiency_dir.mkdir(parents=True, exist_ok=True)
    generated = created_at()
    run_metadata = dict(run)
    run_metadata.setdefault("run_id", run_id())
    payload = {
        "schema_version": "ecoregion.efficiency/v1",
        "artifact_type": "efficiency_profile",
        "created_at": generated,
        "run": run_metadata,
        "protocol": dict(protocol),
        "profile": dict(profile),
    }
    result_path = efficiency_dir / "efficiency_profile.json"
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    identity = {
        "run_id": run_metadata.get("run_id", ""),
        "family": run_metadata.get("family", ""),
        "method": run_metadata.get("method", ""),
        "variant": run_metadata.get("variant", run_metadata.get("ablation_group", "")),
        "seed": run_metadata.get("seed", ""),
        "city": run_metadata.get("city", ""),
    }
    flat_profile = flatten_profile_fields(profile)
    wide_json, wide_csv = write_table_bundle(
        output_dir=efficiency_dir,
        stem="efficiency_wide",
        rows=[{**identity, **flat_profile}],
        artifact_type="efficiency_wide",
        metadata={"source": str(result_path.resolve())},
    )
    long_rows = [
        {**identity, "metric_name": key, "metric_value": float(value)}
        for key, value in flat_profile.items()
        if _finite_number(value)
    ]
    long_json, long_csv = write_table_bundle(
        output_dir=efficiency_dir,
        stem="efficiency_long",
        rows=long_rows,
        artifact_type="efficiency_long",
        metadata={"source": str(result_path.resolve())},
    )
    write_artifact_manifest(
        output_paths["metadata"] / "efficiency_artifacts.json",
        artifact_type="efficiency_artifact_manifest",
        files={
            "canonical": result_path,
            "wide_json": wide_json,
            "wide_csv": wide_csv,
            "long_json": long_json,
            "long_csv": long_csv,
        },
        metadata={"run": identity},
    )
    return result_path


def flatten_profile_fields(
    mapping: dict[str, Any],
    *,
    prefix: str = "",
) -> dict[str, Any]:
    """Flatten nested profile metadata while preserving shapes as JSON strings."""
    flattened: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(flatten_profile_fields(value, prefix=name))
        elif value is None or isinstance(value, (str, int, float, bool)):
            flattened[name] = value
        elif isinstance(value, (list, tuple)):
            flattened[name] = json.dumps(list(value), separators=(",", ":"))
    return flattened


__all__ = [
    "flatten_profile_fields",
    "profile_torch_model",
    "runtime_metadata",
    "write_efficiency_artifact",
]
