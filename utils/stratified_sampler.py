"""Reliability-aware, spatially balanced sampling from a continuous ecotone prior."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch import Tensor


WindowDict = Dict[str, int]


@dataclass(frozen=True)
class PatchCandidate:
    """One valid vegetation-grid patch candidate and its prior statistics."""

    row_off: int
    col_off: int
    height: int
    width: int
    valid_ratio: float
    label_mean: float
    high_ratio: float
    reliability_mean: float
    lc_transition_ratio: float
    tile_id: tuple[int, int]


def _axis_offsets(size: int, patch_size: int, stride: int) -> list[int]:
    if size <= 0:
        raise ValueError("Grid size must be positive.")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    if patch_size > size:
        raise ValueError(f"patch_size={patch_size} exceeds grid size={size}.")
    offsets = list(range(0, size - patch_size + 1, stride))
    border = size - patch_size
    if offsets[-1] != border:
        offsets.append(border)
    return offsets


def _sanitize(array: np.ndarray, nodata: float | int | None = None) -> np.ndarray:
    data = np.asarray(array, dtype="float32")
    if nodata is not None:
        data = np.where(data == nodata, 0.0, data)
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype("float32", copy=False)


def _read_raster(path: Path, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as dataset:
        data = _sanitize(dataset.read(1), dataset.nodata)
    if expected_shape is not None and tuple(data.shape) != tuple(expected_shape):
        raise ValueError(f"Prior raster {path} has shape {data.shape}, expected {expected_shape}.")
    return data


def _integral(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype="float64")
    summed = data.cumsum(axis=0).cumsum(axis=1)
    return np.pad(summed, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)


def _window_sums(integral: np.ndarray, rows: np.ndarray, cols: np.ndarray, patch_size: int) -> np.ndarray:
    rows2 = rows + int(patch_size)
    cols2 = cols + int(patch_size)
    return (
        integral[rows2, cols2]
        - integral[rows, cols2]
        - integral[rows2, cols]
        + integral[rows, cols]
    )


def _percentile(values: np.ndarray, q: float) -> float:
    finite = np.asarray(values, dtype="float32")
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0
    return float(np.percentile(finite, float(q)))


def _tile_ids(
    rows: np.ndarray,
    cols: np.ndarray,
    height: int,
    width: int,
    tile_rows: int,
    tile_cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    tile_r = np.floor(rows.astype("float64") * int(tile_rows) / max(int(height), 1)).astype("int16")
    tile_c = np.floor(cols.astype("float64") * int(tile_cols) / max(int(width), 1)).astype("int16")
    tile_r = np.clip(tile_r, 0, int(tile_rows) - 1).astype("int16", copy=False)
    tile_c = np.clip(tile_c, 0, int(tile_cols) - 1).astype("int16", copy=False)
    return tile_r, tile_c


def _candidate_quantiles(
    label_mean: np.ndarray,
    evidence_score: np.ndarray,
    lc_ratio: np.ndarray,
    reliability_mean: np.ndarray,
) -> dict[str, float]:
    positive_lc = lc_ratio[lc_ratio > 0.0]
    lc_p75 = _percentile(lc_ratio, 75.0)
    if lc_p75 <= 0.0 and positive_lc.size:
        lc_p75_effective = _percentile(positive_lc, 75.0)
    elif positive_lc.size:
        lc_p75_effective = lc_p75
    else:
        lc_p75_effective = float("inf")
    return {
        "label_p20": _percentile(label_mean, 20.0),
        "label_p35": _percentile(label_mean, 35.0),
        "label_p50": _percentile(label_mean, 50.0),
        "label_p65": _percentile(label_mean, 65.0),
        "label_p75": _percentile(label_mean, 75.0),
        "label_p85": _percentile(label_mean, 85.0),
        "evidence_p20": _percentile(evidence_score, 20.0),
        "evidence_p35": _percentile(evidence_score, 35.0),
        "evidence_p50": _percentile(evidence_score, 50.0),
        "evidence_p75": _percentile(evidence_score, 75.0),
        "evidence_p85": _percentile(evidence_score, 85.0),
        "reliability_p50": _percentile(reliability_mean, 50.0),
        "reliability_p70": _percentile(reliability_mean, 70.0),
        "lc_p30": _percentile(lc_ratio, 30.0),
        "lc_p75": lc_p75,
        "lc_p75_effective": float(lc_p75_effective),
    }


def _build_candidate_arrays(
    label: np.ndarray,
    mask: np.ndarray,
    lc_transition: np.ndarray | None,
    reliability: np.ndarray | None,
    *,
    patch_size: int,
    index_stride: int,
    min_valid_ratio: float,
    high_threshold: float,
    tile_rows: int,
    tile_cols: int,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    height, width = label.shape
    row_offsets = np.asarray(_axis_offsets(height, patch_size, index_stride), dtype="int32")
    col_offsets = np.asarray(_axis_offsets(width, patch_size, index_stride), dtype="int32")
    rows, cols = np.meshgrid(row_offsets, col_offsets, indexing="ij")
    rows = rows.ravel().astype("int32", copy=False)
    cols = cols.ravel().astype("int32", copy=False)

    valid = np.asarray(mask > 0.5, dtype="float32")
    valid_sum = _window_sums(_integral(valid), rows, cols, patch_size)
    valid_ratio = (valid_sum / float(patch_size * patch_size)).astype("float32")
    keep = valid_ratio >= float(min_valid_ratio)
    if not np.any(keep):
        raise ValueError(
            "Stratified sampler found no valid candidate windows. "
            f"min_valid_ratio={min_valid_ratio} may be too strict."
        )

    rows = rows[keep]
    cols = cols[keep]
    valid_sum = valid_sum[keep]
    valid_ratio = valid_ratio[keep]
    valid_pixels = np.maximum(valid_sum, 1.0)

    label_valid = np.asarray(label, dtype="float32") * valid
    label_sum = _window_sums(_integral(label_valid), rows, cols, patch_size)
    label_mean = (label_sum / valid_pixels).astype("float32")

    high = ((label > float(high_threshold)) & (mask > 0.5)).astype("float32")
    high_sum = _window_sums(_integral(high), rows, cols, patch_size)
    high_ratio = (high_sum / valid_pixels).astype("float32")
    # Patch means dilute narrow belts. The high-evidence pixel fraction
    # complements the mean while preserving a continuous ordering.
    evidence_score = np.clip(
        0.70 * label_mean + 0.30 * high_ratio,
        0.0,
        1.0,
    ).astype("float32")

    reliability_valid = (
        valid
        if reliability is None
        else np.clip(np.asarray(reliability, dtype="float32"), 0.0, 1.0) * valid
    )
    reliability_sum = _window_sums(_integral(reliability_valid), rows, cols, patch_size)
    reliability_mean = (reliability_sum / valid_pixels).astype("float32")

    if lc_transition is None:
        lc_valid = np.zeros_like(valid, dtype="float32")
    else:
        lc_valid = (np.asarray(lc_transition, dtype="float32") > 0.5).astype("float32") * valid
    lc_sum = _window_sums(_integral(lc_valid), rows, cols, patch_size)
    lc_ratio = (lc_sum / valid_pixels).astype("float32")

    tile_r, tile_c = _tile_ids(rows, cols, height, width, tile_rows, tile_cols)
    arrays = {
        "row_off": rows.astype("int32", copy=False),
        "col_off": cols.astype("int32", copy=False),
        "valid_ratio": valid_ratio.astype("float32", copy=False),
        "label_mean": label_mean.astype("float32", copy=False),
        "high_ratio": high_ratio.astype("float32", copy=False),
        "evidence_score": evidence_score,
        "reliability_mean": reliability_mean.astype("float32", copy=False),
        "lc_transition_ratio": lc_ratio.astype("float32", copy=False),
        "tile_r": tile_r,
        "tile_c": tile_c,
    }
    return arrays, _candidate_quantiles(
        arrays["label_mean"],
        arrays["evidence_score"],
        arrays["lc_transition_ratio"],
        arrays["reliability_mean"],
    )


class StratifiedEcotoneSampler:
    """Reliability-aware, spatially balanced continuous-prior sampler.

    The 20-request cycle implements a 30/30/25/15 allocation: reliable core,
    reliable soft transition, reliable background, and all-domain spatial
    exploration. Land-cover transitions never define a positive stratum.
    """

    REQUEST_CYCLE = (
        "ecotone_core",
        "ecotone_soft",
        "low_prior_background",
        "ecotone_core",
        "ecotone_soft",
        "uniform_valid",
        "ecotone_core",
        "low_prior_background",
        "ecotone_soft",
        "ecotone_core",
        "ecotone_soft",
        "low_prior_background",
        "uniform_valid",
        "ecotone_core",
        "ecotone_soft",
        "low_prior_background",
        "ecotone_core",
        "ecotone_soft",
        "low_prior_background",
        "uniform_valid",
    )

    def __init__(
        self,
        *,
        label: np.ndarray,
        mask: np.ndarray,
        lc_transition: np.ndarray | None,
        reliability: np.ndarray | None,
        candidate_arrays: dict[str, np.ndarray],
        quantiles: dict[str, float],
        patch_size: int,
        high_threshold: float,
        rng_seed: int = 17,
        curriculum_mode: str = "p85_to_p75",
        reliability_aware: bool = False,
        spatially_balanced: bool = True,
        meta: dict[str, Any] | None = None,
        index_build_time_sec: float = 0.0,
    ) -> None:
        self.label = np.asarray(label, dtype="float32")
        self.mask = np.asarray(mask, dtype="float32")
        self.has_reliability = reliability is not None
        self.reliability = (
            np.ones_like(self.label, dtype="float32")
            if reliability is None
            else np.clip(np.asarray(reliability, dtype="float32"), 0.0, 1.0)
        )
        self.reliability_aware = bool(reliability_aware)
        self.spatially_balanced = bool(spatially_balanced)
        if self.reliability_aware and not self.has_reliability:
            raise ValueError("reliability_aware sampling requires an ecotone reliability map.")
        self.use_lc_bucket = lc_transition is not None
        self.lc_transition = (
            np.zeros_like(self.label, dtype="float32")
            if lc_transition is None
            else np.asarray(lc_transition, dtype="float32")
        )
        self.candidates = candidate_arrays
        self.quantiles = dict(quantiles)
        self.patch_size = int(patch_size)
        self.high_threshold = float(high_threshold)
        self.curriculum_mode = str(curriculum_mode)
        if self.curriculum_mode not in {"p85_to_p75", "fixed_p85"}:
            raise ValueError(
                "Unsupported stratified sampler curriculum mode "
                f"{self.curriculum_mode!r}; expected 'p85_to_p75' or 'fixed_p85'."
            )
        self.rng = np.random.default_rng(int(rng_seed))
        self.meta = dict(meta or {})
        self.index_build_time_sec = float(index_build_time_sec)
        self.candidate_count = int(len(self.candidates["row_off"]))
        self.ecotone_filter_bounds: tuple[float, float, float, float] | None = None
        self._sampling_epoch: int | None = None
        self._epoch_tile_counts: dict[tuple[int, int], int] = {}
        if self.candidate_count <= 0:
            raise ValueError("Stratified sampler requires at least one candidate.")
        self._refresh_sampling_quantiles()

    def _reliability_mask(self) -> np.ndarray:
        if not self.reliability_aware:
            return np.ones(self.candidate_count, dtype=bool)
        return self.candidates["reliability_mean"] >= float(self.quantiles["reliability_p50"])

    def _foreground_filter_mask(self) -> np.ndarray:
        if self.ecotone_filter_bounds is None:
            return np.ones(self.candidate_count, dtype=bool)
        min_mean, max_mean, min_high, max_high = self.ecotone_filter_bounds
        label_mean = self.candidates["label_mean"]
        high_ratio = self.candidates["high_ratio"]
        return (
            (label_mean >= min_mean)
            & (label_mean <= max_mean)
            & (high_ratio >= min_high)
            & (high_ratio <= max_high)
        )

    def _refresh_sampling_quantiles(self) -> None:
        """Calibrate thresholds inside the actually eligible foreground pool."""
        eligible = self._foreground_filter_mask() & self._reliability_mask()
        count = int(eligible.sum())
        if count < 2:
            raise ValueError(
                "Reliability-aware continuous-prior sampling needs at least two "
                f"eligible foreground patches, found {count}. Relax only the "
                "documented candidate bounds or reliability rule; sampling will "
                "not silently fall back to another stratum."
            )
        evidence = self.candidates["evidence_score"][eligible]
        self.quantiles.update(
            {
                "eligible_evidence_p35": _percentile(evidence, 35.0),
                "eligible_evidence_p50": _percentile(evidence, 50.0),
                "eligible_evidence_p75": _percentile(evidence, 75.0),
                "eligible_evidence_p85": _percentile(evidence, 85.0),
                "eligible_foreground_count": float(count),
            }
        )

    def configure_ecotone_candidate_filter(
        self,
        *,
        min_label_mean: float,
        max_label_mean: float,
        min_high_ratio: float,
        max_high_ratio: float,
    ) -> None:
        """Restrict only the reliable core/soft foreground candidate pool.

        Reliable background and all-domain exploration remain outside this
        positive-patch filter. Thresholds are recalibrated after filtering, so
        an upper label-mean bound cannot make the core stratum impossible.
        """
        bounds = (
            float(min_label_mean),
            float(max_label_mean),
            float(min_high_ratio),
            float(max_high_ratio),
        )
        if not 0.0 <= bounds[0] <= bounds[1] <= 1.0:
            raise ValueError(f"Invalid ecotone label-mean filter bounds {bounds[:2]}.")
        if not 0.0 <= bounds[2] <= bounds[3] <= 1.0:
            raise ValueError(f"Invalid ecotone high-ratio filter bounds {bounds[2:]}.")
        label_mean = self.candidates["label_mean"]
        high_ratio = self.candidates["high_ratio"]
        label_in_bounds = (label_mean >= bounds[0]) & (label_mean <= bounds[1])
        high_in_bounds = (high_ratio >= bounds[2]) & (high_ratio <= bounds[3])
        accepted = label_in_bounds & high_in_bounds
        if not np.any(accepted):
            raise ValueError(
                "Ecotone candidate filter removed every foreground candidate; "
                f"label_mean={bounds[:2]}, high_ratio={bounds[2:]}; "
                f"observed_label_mean_range=({float(label_mean.min()):.6g}, "
                f"{float(label_mean.max()):.6g}), "
                f"observed_high_ratio_range=({float(high_ratio.min()):.6g}, "
                f"{float(high_ratio.max()):.6g}), "
                f"label_bounds_count={int(label_in_bounds.sum())}/{self.candidate_count}, "
                f"high_bounds_count={int(high_in_bounds.sum())}/{self.candidate_count}. "
                "Calibrate sampler.ecotone_high_threshold or the candidate-filter "
                "bounds against the supervised prior."
            )
        self.ecotone_filter_bounds = bounds
        self._refresh_sampling_quantiles()
        self.meta["ecotone_candidate_filter"] = {
            "min_label_mean": bounds[0],
            "max_label_mean": bounds[1],
            "min_high_ratio": bounds[2],
            "max_high_ratio": bounds[3],
            "accepted_count": int(accepted.sum()),
        }

    @classmethod
    def from_arrays(
        cls,
        *,
        label: np.ndarray,
        mask: np.ndarray,
        lc_transition: np.ndarray | None = None,
        reliability: np.ndarray | None = None,
        patch_size: int,
        index_stride: int,
        min_valid_ratio: float,
        high_threshold: float = 0.5,
        tile_rows: int = 4,
        tile_cols: int = 4,
        rng_seed: int = 17,
        curriculum_mode: str = "p85_to_p75",
        reliability_aware: bool = False,
        spatially_balanced: bool = True,
    ) -> "StratifiedEcotoneSampler":
        start = time.perf_counter()
        label = _sanitize(label)
        mask = _sanitize(mask)
        lc_transition = None if lc_transition is None else _sanitize(lc_transition)
        reliability = None if reliability is None else np.clip(_sanitize(reliability), 0.0, 1.0)
        if (
            label.shape != mask.shape
            or (lc_transition is not None and label.shape != lc_transition.shape)
            or (reliability is not None and label.shape != reliability.shape)
        ):
            raise ValueError(
                "label, mask, optional lc_transition, and optional reliability arrays must share one grid, got "
                f"{label.shape}, {mask.shape}, "
                f"{None if lc_transition is None else lc_transition.shape}, "
                f"{None if reliability is None else reliability.shape}."
            )
        arrays, quantiles = _build_candidate_arrays(
            label,
            mask,
            lc_transition,
            reliability,
            patch_size=int(patch_size),
            index_stride=int(index_stride),
            min_valid_ratio=float(min_valid_ratio),
            high_threshold=float(high_threshold),
            tile_rows=int(tile_rows),
            tile_cols=int(tile_cols),
        )
        meta = {
            "height": int(label.shape[0]),
            "width": int(label.shape[1]),
            "patch_size": int(patch_size),
            "index_stride": int(index_stride),
            "min_valid_ratio": float(min_valid_ratio),
            "high_threshold": float(high_threshold),
            "tile_rows": int(tile_rows),
            "tile_cols": int(tile_cols),
            "use_lc_bucket": bool(lc_transition is not None),
            "has_reliability": bool(reliability is not None),
            "reliability_aware": bool(reliability_aware),
            "spatially_balanced": bool(spatially_balanced),
        }
        return cls(
            label=label,
            mask=mask,
            lc_transition=lc_transition,
            reliability=reliability,
            candidate_arrays=arrays,
            quantiles=quantiles,
            patch_size=int(patch_size),
            high_threshold=float(high_threshold),
            rng_seed=int(rng_seed),
            curriculum_mode=str(curriculum_mode),
            reliability_aware=bool(reliability_aware),
            spatially_balanced=bool(spatially_balanced),
            meta=meta,
            index_build_time_sec=time.perf_counter() - start,
        )

    @classmethod
    def build_or_load(
        cls,
        *,
        prior_paths: dict[str, Path],
        grid: Any,
        patch_size: int,
        index_stride: int,
        min_valid_ratio: float,
        high_threshold: float = 0.5,
        tile_rows: int = 4,
        tile_cols: int = 4,
        cache_dir: Path | None = None,
        rebuild: bool = False,
        rng_seed: int = 17,
        curriculum_mode: str = "p85_to_p75",
        reliability_aware: bool = False,
        spatially_balanced: bool = True,
    ) -> "StratifiedEcotoneSampler":
        expected_shape = (int(grid.height), int(grid.width))
        label = _read_raster(Path(prior_paths["ecotone_label"]), expected_shape)
        mask = _read_raster(Path(prior_paths["ecotone_mask"]), expected_shape)
        lc_path = prior_paths.get("landcover_transition_diagnostic")
        lc_transition = None if lc_path is None else _read_raster(Path(lc_path), expected_shape)
        reliability_path = prior_paths.get("ecotone_reliability")
        reliability = None if reliability_path is None else np.clip(
            _read_raster(Path(reliability_path), expected_shape),
            0.0,
            1.0,
        )
        if reliability is not None:
            # Recover observation-valid supervision for legacy priors whose
            # hard mask removed low-reliability conflict pixels. Reliability
            # remains the continuous sampling/training confidence signal.
            mask = (reliability > 0.0).astype("float32")
        signature = cls._signature(
            prior_paths=prior_paths,
            expected_shape=expected_shape,
            patch_size=int(patch_size),
            index_stride=int(index_stride),
            min_valid_ratio=float(min_valid_ratio),
            high_threshold=float(high_threshold),
            tile_rows=int(tile_rows),
            tile_cols=int(tile_cols),
            reliability_aware=bool(reliability_aware),
            spatially_balanced=bool(spatially_balanced),
        )
        cache_path = cls._cache_path(
            prior_paths=prior_paths,
            cache_dir=cache_dir,
            patch_size=int(patch_size),
            index_stride=int(index_stride),
            min_valid_ratio=float(min_valid_ratio),
            high_threshold=float(high_threshold),
            tile_rows=int(tile_rows),
            tile_cols=int(tile_cols),
        )
        if not rebuild and cache_path.exists():
            loaded = cls._try_load_cache(
                path=cache_path,
                signature=signature,
                label=label,
                mask=mask,
                lc_transition=lc_transition,
                reliability=reliability,
                patch_size=int(patch_size),
                high_threshold=float(high_threshold),
                rng_seed=int(rng_seed),
                curriculum_mode=str(curriculum_mode),
                reliability_aware=bool(reliability_aware),
                spatially_balanced=bool(spatially_balanced),
            )
            if loaded is not None:
                return loaded

        start = time.perf_counter()
        arrays, quantiles = _build_candidate_arrays(
            label,
            mask,
            lc_transition,
            reliability,
            patch_size=int(patch_size),
            index_stride=int(index_stride),
            min_valid_ratio=float(min_valid_ratio),
            high_threshold=float(high_threshold),
            tile_rows=int(tile_rows),
            tile_cols=int(tile_cols),
        )
        build_time = time.perf_counter() - start
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            meta=np.asarray(json.dumps(signature, sort_keys=True)),
            quantiles=np.asarray(json.dumps(quantiles, sort_keys=True)),
            **arrays,
        )
        return cls(
            label=label,
            mask=mask,
            lc_transition=lc_transition,
            reliability=reliability,
            candidate_arrays=arrays,
            quantiles=quantiles,
            patch_size=int(patch_size),
            high_threshold=float(high_threshold),
            rng_seed=int(rng_seed),
            curriculum_mode=str(curriculum_mode),
            reliability_aware=bool(reliability_aware),
            spatially_balanced=bool(spatially_balanced),
            meta={**signature, "cache_path": str(cache_path), "cache_loaded": False},
            index_build_time_sec=build_time,
        )

    @staticmethod
    def _cache_path(
        *,
        prior_paths: dict[str, Path],
        cache_dir: Path | None,
        patch_size: int,
        index_stride: int,
        min_valid_ratio: float,
        high_threshold: float,
        tile_rows: int,
        tile_cols: int,
    ) -> Path:
        root = Path(cache_dir) if cache_dir is not None else Path(prior_paths["ecotone_label"]).parent / "sampler_index"
        valid_token = f"{float(min_valid_ratio):.3f}".replace(".", "p")
        high_token = f"{float(high_threshold):.3f}".replace(".", "p")
        label_token = Path(prior_paths["ecotone_label"]).stem
        filename = (
            f"{label_token}_stratified_patch{int(patch_size)}_stride{int(index_stride)}_"
            f"valid{valid_token}_high{high_token}_tiles{int(tile_rows)}x{int(tile_cols)}.npz"
        )
        return root / filename

    @staticmethod
    def _signature(
        *,
        prior_paths: dict[str, Path],
        expected_shape: tuple[int, int],
        patch_size: int,
        index_stride: int,
        min_valid_ratio: float,
        high_threshold: float,
        tile_rows: int,
        tile_cols: int,
        reliability_aware: bool,
        spatially_balanced: bool,
    ) -> dict[str, Any]:
        path_meta = {}
        for key, value in sorted(prior_paths.items()):
            path = Path(value)
            stat = path.stat()
            path_meta[key] = {
                "path": str(path.resolve()),
                "mtime_ns": int(stat.st_mtime_ns),
                "size": int(stat.st_size),
            }
        return {
            "index_schema_version": 5,
            "sampling_policy": "reliability_spatial_continuous_30_30_25_15",
            "shape": [int(expected_shape[0]), int(expected_shape[1])],
            "patch_size": int(patch_size),
            "index_stride": int(index_stride),
            "min_valid_ratio": float(min_valid_ratio),
            "high_threshold": float(high_threshold),
            "tile_rows": int(tile_rows),
            "tile_cols": int(tile_cols),
            "reliability_aware": bool(reliability_aware),
            "spatially_balanced": bool(spatially_balanced),
            "paths": path_meta,
        }

    @classmethod
    def _try_load_cache(
        cls,
        *,
        path: Path,
        signature: dict[str, Any],
        label: np.ndarray,
        mask: np.ndarray,
        lc_transition: np.ndarray | None,
        reliability: np.ndarray | None,
        patch_size: int,
        high_threshold: float,
        rng_seed: int,
        curriculum_mode: str,
        reliability_aware: bool,
        spatially_balanced: bool,
    ) -> "StratifiedEcotoneSampler | None":
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"].item()))
                if meta != signature:
                    return None
                quantiles = json.loads(str(data["quantiles"].item()))
                arrays = {
                    "row_off": data["row_off"].astype("int32"),
                    "col_off": data["col_off"].astype("int32"),
                    "valid_ratio": data["valid_ratio"].astype("float32"),
                    "label_mean": data["label_mean"].astype("float32"),
                    "high_ratio": data["high_ratio"].astype("float32"),
                    "evidence_score": data["evidence_score"].astype("float32"),
                    "reliability_mean": data["reliability_mean"].astype("float32"),
                    "lc_transition_ratio": data["lc_transition_ratio"].astype("float32"),
                    "tile_r": data["tile_r"].astype("int16"),
                    "tile_c": data["tile_c"].astype("int16"),
                }
        except Exception:
            return None
        return cls(
            label=label,
            mask=mask,
            lc_transition=lc_transition,
            reliability=reliability,
            candidate_arrays=arrays,
            quantiles={key: float(value) for key, value in quantiles.items()},
            patch_size=int(patch_size),
            high_threshold=float(high_threshold),
            rng_seed=int(rng_seed),
            curriculum_mode=str(curriculum_mode),
            reliability_aware=bool(reliability_aware),
            spatially_balanced=bool(spatially_balanced),
            meta={**signature, "cache_path": str(path), "cache_loaded": True},
            index_build_time_sec=0.0,
        )

    def curriculum_thresholds(self, *, epoch: int, total_epochs: int) -> dict[str, float]:
        progress = 0.0
        if int(total_epochs) > 1:
            progress = max(0.0, min(1.0, (int(epoch) - 1) / float(int(total_epochs) - 1)))
        if self.curriculum_mode == "fixed_p85" or progress < 0.30:
            return {
                "progress": progress,
                "core_low": self.quantiles["eligible_evidence_p85"],
                "soft_low": self.quantiles["eligible_evidence_p50"],
                "soft_high": self.quantiles["eligible_evidence_p85"],
                "core_low_clipped": False,
                "curriculum_mode": self.curriculum_mode,
            }
        core_low = float(self.quantiles["eligible_evidence_p75"])
        return {
            "progress": progress,
            "core_low": core_low,
            "soft_low": self.quantiles["eligible_evidence_p35"],
            "soft_high": self.quantiles["eligible_evidence_p75"],
            "core_low_clipped": False,
            "curriculum_mode": self.curriculum_mode,
        }

    def _bucket_indices(self, thresholds: dict[str, float]) -> dict[str, np.ndarray]:
        evidence = self.candidates["evidence_score"]
        reliability_ok = self._reliability_mask()
        foreground_ok = self._foreground_filter_mask() & reliability_ok
        foreground_pool = np.flatnonzero(foreground_ok)
        if foreground_pool.size < 2:
            raise RuntimeError(
                "Continuous-prior stratification needs at least two eligible "
                f"foreground patches, found {foreground_pool.size}."
            )

        # Split by stable rank instead of threshold comparison. Quantile values
        # can coincide when the prior is quantized or many candidate patches
        # have identical evidence; direct comparisons would then empty the soft
        # stratum. A deterministic spatial hash disperses tied scores so that
        # rank slicing does not turn raster scan order into a spatial bias.
        row_off = self.candidates["row_off"][foreground_pool].astype("int64")
        col_off = self.candidates["col_off"][foreground_pool].astype("int64")
        tie_break = (
            (row_off * np.int64(73856093))
            ^ (col_off * np.int64(19349663))
        ) & np.int64(0x7FFFFFFF)
        foreground_order = foreground_pool[
            np.lexsort((tie_break, evidence[foreground_pool]))
        ]
        early_stage = (
            str(thresholds.get("curriculum_mode", "")) == "fixed_p85"
            or float(thresholds.get("progress", 0.0)) < 0.30
        )
        soft_fraction, core_fraction = (
            (0.50, 0.85) if early_stage else (0.35, 0.75)
        )
        core_start = min(
            foreground_order.size - 1,
            max(1, int(math.floor(core_fraction * foreground_order.size))),
        )
        soft_start = min(
            core_start - 1,
            max(0, int(math.floor(soft_fraction * foreground_order.size))),
        )

        background_pool = np.flatnonzero(reliability_ok)
        background_order = background_pool[np.argsort(evidence[background_pool], kind="stable")]
        background_count = max(1, int(math.ceil(0.20 * len(background_order))))
        low_prior_background = background_order[:background_count]
        buckets = {
            "ecotone_core": foreground_order[core_start:],
            "ecotone_soft": foreground_order[soft_start:core_start],
            "low_prior_background": low_prior_background,
            # Exploration spans all observation-valid candidates, including
            # lower-reliability areas, to reduce weak-prior confirmation bias.
            "uniform_valid": np.arange(self.candidate_count, dtype="int64"),
        }
        empty = [name for name, indices in buckets.items() if indices.size == 0]
        if empty:
            raise RuntimeError(
                "Continuous-prior stratification produced empty required strata "
                f"{empty}; thresholds={thresholds}. No silent fallback is allowed."
            )
        return buckets

    def _tile_tuple(self, candidate_index: int) -> tuple[int, int]:
        return (
            int(self.candidates["tile_r"][candidate_index]),
            int(self.candidates["tile_c"][candidate_index]),
        )

    def _choose_candidate(
        self,
        *,
        requested_bucket: str,
        buckets: dict[str, np.ndarray],
    ) -> int:
        """Choose from the least-used spatial tile in the requested stratum."""
        pool = buckets[requested_bucket]
        if not self.spatially_balanced:
            chosen = int(pool[int(self.rng.integers(0, len(pool)))])
            tile = self._tile_tuple(chosen)
            self._epoch_tile_counts[tile] = self._epoch_tile_counts.get(tile, 0) + 1
            return chosen
        tile_keys = np.stack(
            (self.candidates["tile_r"][pool], self.candidates["tile_c"][pool]),
            axis=1,
        )
        unique_tiles = np.unique(tile_keys, axis=0)
        counts = np.asarray(
            [
                self._epoch_tile_counts.get((int(tile[0]), int(tile[1])), 0)
                for tile in unique_tiles
            ],
            dtype="int64",
        )
        least_used_tiles = unique_tiles[counts == counts.min()]
        selected_tile = least_used_tiles[int(self.rng.integers(0, len(least_used_tiles)))]
        in_tile = (
            (tile_keys[:, 0] == selected_tile[0])
            & (tile_keys[:, 1] == selected_tile[1])
        )
        available = pool[in_tile]
        chosen = int(available[int(self.rng.integers(0, len(available)))])
        tile = self._tile_tuple(chosen)
        self._epoch_tile_counts[tile] = self._epoch_tile_counts.get(tile, 0) + 1
        return chosen

    def sample_batch(
        self,
        *,
        batch_id: int,
        epoch: int,
        total_epochs: int,
        batch_size: int,
    ) -> tuple[list[WindowDict], dict[str, Tensor], dict[str, Any]]:
        start = time.perf_counter()
        if self._sampling_epoch != int(epoch):
            self._sampling_epoch = int(epoch)
            self._epoch_tile_counts = {}
        thresholds = self.curriculum_thresholds(epoch=int(epoch), total_epochs=int(total_epochs))
        buckets = self._bucket_indices(thresholds)
        cycle = list(self.REQUEST_CYCLE)
        offset = ((int(batch_id) - 1) * int(batch_size)) % max(len(cycle), 1)
        template = [cycle[(offset + index) % len(cycle)] for index in range(int(batch_size))]

        selected: list[int] = []
        requested_counts: dict[str, int] = {}
        hit_counts: dict[str, int] = {}
        for requested in template:
            requested_counts[requested] = requested_counts.get(requested, 0) + 1
            candidate_index = self._choose_candidate(
                requested_bucket=requested,
                buckets=buckets,
            )
            selected.append(candidate_index)
            hit_counts[requested] = hit_counts.get(requested, 0) + 1

        windows = [self._window_for_index(index) for index in selected]
        prior_batch = self._prior_batch_for_indices(selected)
        diagnostics = self._diagnostics(
            selected=selected,
            requested_counts=requested_counts,
            hit_counts=hit_counts,
            bucket_sizes={name: int(len(indices)) for name, indices in buckets.items()},
            fallback_count=0,
            tile_relax_count=0,
            thresholds=thresholds,
            sample_time_ms=(time.perf_counter() - start) * 1000.0,
        )
        return windows, prior_batch, diagnostics

    def _window_for_index(self, index: int) -> WindowDict:
        return {
            "row_off": int(self.candidates["row_off"][index]),
            "col_off": int(self.candidates["col_off"][index]),
            "height": int(self.patch_size),
            "width": int(self.patch_size),
        }

    def _prior_batch_for_indices(self, indices: list[int]) -> dict[str, Tensor]:
        samples: dict[str, list[Tensor]] = {
            "ecotone_label": [],
            "ecotone_mask": [],
        }
        if self.has_reliability:
            samples["ecotone_reliability"] = []
        if self.use_lc_bucket:
            samples["landcover_transition_diagnostic"] = []
        for index in indices:
            row = int(self.candidates["row_off"][index])
            col = int(self.candidates["col_off"][index])
            patch = int(self.patch_size)
            samples["ecotone_label"].append(
                torch.from_numpy(np.ascontiguousarray(self.label[row : row + patch, col : col + patch])).unsqueeze(0)
            )
            samples["ecotone_mask"].append(
                torch.from_numpy(np.ascontiguousarray(self.mask[row : row + patch, col : col + patch])).unsqueeze(0)
            )
            if self.has_reliability:
                samples["ecotone_reliability"].append(
                    torch.from_numpy(
                        np.ascontiguousarray(self.reliability[row : row + patch, col : col + patch])
                    ).unsqueeze(0)
                )
            if self.use_lc_bucket:
                samples["landcover_transition_diagnostic"].append(
                    torch.from_numpy(
                        np.ascontiguousarray(self.lc_transition[row : row + patch, col : col + patch])
                    ).unsqueeze(0)
                )
        return {key: torch.stack(values, dim=0).float() for key, values in samples.items()}

    def _diagnostics(
        self,
        *,
        selected: list[int],
        requested_counts: dict[str, int],
        hit_counts: dict[str, int],
        bucket_sizes: dict[str, int],
        fallback_count: int,
        tile_relax_count: int,
        thresholds: dict[str, float],
        sample_time_ms: float,
    ) -> dict[str, Any]:
        selected_array = np.asarray(selected, dtype="int64")
        # Report epoch-level spatial coverage. Batch-level entropy is always
        # zero for the paper protocol's batch_size=1 and is not informative.
        tile_counts = dict(self._epoch_tile_counts)
        probabilities = np.asarray(list(tile_counts.values()), dtype="float64")
        probabilities = probabilities / max(float(probabilities.sum()), 1.0)
        entropy = float(-(probabilities * np.log(probabilities + 1.0e-12)).sum())
        max_entropy = math.log(max(len(tile_counts), 1))
        normalized_entropy = float(entropy / max(max_entropy, 1.0e-12)) if len(tile_counts) > 1 else 0.0

        diagnostics: dict[str, Any] = {
            "sampler_accept_reason": "reliability_spatial_continuous",
            "sampler_curriculum_mode": str(thresholds.get("curriculum_mode", self.curriculum_mode)),
            "sampler_ecotone_accept_count": float(
                hit_counts.get("ecotone_core", 0) + hit_counts.get("ecotone_soft", 0)
            ),
            "sampler_fallback_count": float(fallback_count),
            "sampler_tile_relax_count": float(tile_relax_count),
            "sampler_tile_unique_count": float(len(tile_counts)),
            "sampler_tile_entropy": normalized_entropy,
            "sampler_label_mean": float(self.candidates["label_mean"][selected_array].mean()),
            "sampler_high_ratio": float(self.candidates["high_ratio"][selected_array].mean()),
            "sampler_evidence_score": float(
                self.candidates["evidence_score"][selected_array].mean()
            ),
            "sampler_reliability_mean": float(
                self.candidates["reliability_mean"][selected_array].mean()
            ),
            "sampler_valid_ratio": float(self.candidates["valid_ratio"][selected_array].mean()),
            "sampler_lc_transition_ratio": float(self.candidates["lc_transition_ratio"][selected_array].mean()),
            "sampler_progress": float(thresholds["progress"]),
            "sampler_core_threshold": float(thresholds["core_low"]),
            "sampler_core_low_clipped": float(bool(thresholds.get("core_low_clipped", False))),
            "sampler_soft_low_threshold": float(thresholds["soft_low"]),
            "sampler_soft_high_threshold": float(thresholds["soft_high"]),
            "sampler_index_candidate_count": float(self.candidate_count),
            "sampler_index_build_time_sec": float(self.index_build_time_sec),
            "sampler_sample_time_ms": float(sample_time_ms),
        }
        for name in ("ecotone_core", "ecotone_soft", "lc_transition", "low_prior_background", "uniform_valid"):
            short = {
                "ecotone_core": "core",
                "ecotone_soft": "soft",
                "lc_transition": "lc",
                "low_prior_background": "bg",
                "uniform_valid": "uniform",
            }[name]
            diagnostics[f"sampler_requested_{short}_count"] = float(requested_counts.get(name, 0))
            diagnostics[f"sampler_bucket_{short}_count"] = float(hit_counts.get(name, 0))
            diagnostics[f"sampler_pool_{short}_size"] = float(bucket_sizes.get(name, 0))
        return diagnostics

    def summary(self) -> dict[str, Any]:
        return {
            "candidate_count": int(self.candidate_count),
            "patch_size": int(self.patch_size),
            "index_build_time_sec": float(self.index_build_time_sec),
            "quantiles": dict(self.quantiles),
            "cache_path": self.meta.get("cache_path"),
            "cache_loaded": bool(self.meta.get("cache_loaded", False)),
            "curriculum_mode": self.curriculum_mode,
            "use_lc_bucket": bool(self.use_lc_bucket),
            "has_reliability": bool(self.has_reliability),
            "reliability_aware": bool(self.reliability_aware),
            "spatially_balanced": bool(self.spatially_balanced),
            "sampling_policy": "reliability_spatial_continuous_30_30_25_15",
            "request_cycle": list(self.REQUEST_CYCLE),
        }
