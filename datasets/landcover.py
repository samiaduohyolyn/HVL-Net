"""ESA WorldCover v200 Dataset/DataLoader with compact class semantics."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from utils.patch_sampling import accept_patch_by_heterogeneity, landcover_patch_stats

try:
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window
except ModuleNotFoundError:
    rasterio = None
    RasterioIOError = RuntimeError
    Window = object


DEFAULT_DATA_ROOT = Path("data")
NUM_LANDCOVER_CLASSES = 13
UNKNOWN_INDEX = 0
IGNORE_INDEX = 12
WORLD_COVER_PATTERN = re.compile(r"^worldcover_2021_.*\.tif$", re.IGNORECASE)

WORLD_COVER_CLASS_MAPPING = {
    10: {"id": 1, "name": "tree_cover"},
    20: {"id": 2, "name": "shrubland"},
    30: {"id": 3, "name": "grassland"},
    40: {"id": 4, "name": "cropland"},
    50: {"id": 5, "name": "built_up"},
    60: {"id": 6, "name": "bare_sparse_vegetation"},
    70: {"id": 7, "name": "snow_ice"},
    80: {"id": 8, "name": "permanent_water"},
    90: {"id": 9, "name": "herbaceous_wetland"},
    95: {"id": 10, "name": "mangroves"},
    100: {"id": 11, "name": "moss_lichen"},
}
COMPACT_LANDCOVER_CLASSES = {
    0: "unknown",
    1: "tree_cover",
    2: "shrubland",
    3: "grassland",
    4: "cropland",
    5: "built_up",
    6: "bare_sparse_vegetation",
    7: "snow_ice",
    8: "permanent_water",
    9: "herbaceous_wetland",
    10: "mangroves",
    11: "moss_lichen",
    12: "ignore_outside_aoi_nodata",
}


def _require_rasterio() -> None:
    """Raise a clear error if geospatial raster IO is unavailable."""
    if rasterio is None:
        raise ModuleNotFoundError(
            "LandcoverPatchDataset requires rasterio in the active geospatial environment."
        )


def _worldcover_dir(root_dir: str | Path, city: str) -> Path:
    """Return one city's local WorldCover directory."""
    directory = Path(root_dir) / "worldcover" / city
    if not directory.exists():
        raise FileNotFoundError(f"WorldCover directory not found: {directory}")
    return directory


def discover_worldcover_file(city: str, root_dir: str | Path = DEFAULT_DATA_ROOT) -> Path:
    """Find one ESA WorldCover 2021 GeoTIFF for a city."""
    directory = _worldcover_dir(root_dir, city)
    candidates = [path for path in sorted(directory.glob("*.tif")) if WORLD_COVER_PATTERN.match(path.name)]
    if not candidates:
        raise FileNotFoundError(f"No worldcover_2021_*.tif file found in {directory}")
    if len(candidates) > 1:
        raise RuntimeError(f"Multiple WorldCover files found in {directory}: {candidates}")
    return candidates[0]


def remap_worldcover_values(
    raw_values: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Map ESA WorldCover raw Map values to compact ids 0..12.

    Legal WorldCover classes map to 1..11. Unknown raw values map to 0.
    Raster mask invalid pixels, raw 255, and nodata pixels map to 12.
    """
    raw = np.asarray(raw_values)
    compact = np.full(raw.shape, UNKNOWN_INDEX, dtype="int64")
    for raw_value, mapped in WORLD_COVER_CLASS_MAPPING.items():
        compact[raw == raw_value] = int(mapped["id"])

    ignore = raw == 255
    if valid_mask is not None:
        ignore |= ~valid_mask.astype(bool)
    compact[ignore] = IGNORE_INDEX
    return compact


def _axis_offsets(size: int, patch_size: int) -> list[int]:
    """Return deterministic fixed-size offsets for one grid axis."""
    if patch_size > size:
        raise ValueError(f"patch_size={patch_size} exceeds WorldCover axis size={size}")
    offsets = list(range(0, size - patch_size + 1, patch_size))
    last = size - patch_size
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def _deterministic_windows(width: int, height: int, patch_size: int) -> list[tuple[int, int, int, int]]:
    """Tile one WorldCover grid with deterministic fixed-size windows."""
    return [
        (col_off, row_off, patch_size, patch_size)
        for row_off in _axis_offsets(height, patch_size)
        for col_off in _axis_offsets(width, patch_size)
    ]


def _external_windows(
    width: int,
    height: int,
    windows: Sequence[dict[str, int]],
) -> list[tuple[int, int, int, int]]:
    """Validate row/column sliding windows against the WorldCover grid."""
    normalized: list[tuple[int, int, int, int]] = []
    required = {"row_off", "col_off", "height", "width"}
    for window in windows:
        if not required.issubset(window):
            raise ValueError(f"Landcover window is missing keys {sorted(required - set(window))}.")
        row_off = int(window["row_off"])
        col_off = int(window["col_off"])
        window_height = int(window["height"])
        window_width = int(window["width"])
        if row_off < 0 or col_off < 0 or window_height <= 0 or window_width <= 0:
            raise ValueError(f"Invalid landcover window: {window}")
        if row_off + window_height > height or col_off + window_width > width:
            raise ValueError(f"Landcover window exceeds grid {height}x{width}: {window}")
        normalized.append((col_off, row_off, window_width, window_height))
    if not normalized:
        raise ValueError("At least one landcover window is required.")
    return normalized


def _class_mapping_metadata() -> dict[str, object]:
    """Return stable source and compact WorldCover mapping metadata."""
    return {
        "raw_to_compact": {
            int(raw_value): {"id": int(meta["id"]), "name": str(meta["name"])}
            for raw_value, meta in WORLD_COVER_CLASS_MAPPING.items()
        },
        "compact_classes": dict(COMPACT_LANDCOVER_CLASSES),
        "unknown_index": UNKNOWN_INDEX,
        "ignore_index": IGNORE_INDEX,
    }


class LandcoverPatchDataset(Dataset):
    """ESA WorldCover patch Dataset returning compact class ids."""

    def __init__(
        self,
        city: str,
        root_dir: str | Path = DEFAULT_DATA_ROOT,
        patch_size: int = 128,
        split: str = "train",
        samples_per_epoch: int | None = None,
        min_known_ratio: float = 0.20,
        max_resample_attempts: int = 20,
        filter_train_patches: bool = True,
        min_valid_ratio: float = 0.5,
        min_unique_landcover_classes: int = 2,
        min_weak_boundary_ratio: float = 0.01,
        patch_filter_max_tries: int = 50,
        use_heterogeneous_patch_filter: bool = False,
        windows: Sequence[dict[str, int]] | None = None,
    ) -> None:
        super().__init__()
        _require_rasterio()
        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")
        if not 0.0 <= min_known_ratio <= 1.0:
            raise ValueError("min_known_ratio must be in [0, 1].")
        if max_resample_attempts <= 0:
            raise ValueError("max_resample_attempts must be positive.")
        if not 0.0 <= min_valid_ratio <= 1.0:
            raise ValueError("min_valid_ratio must be in [0, 1].")
        if min_unique_landcover_classes < 1:
            raise ValueError("min_unique_landcover_classes must be positive.")
        if not 0.0 <= min_weak_boundary_ratio <= 1.0:
            raise ValueError("min_weak_boundary_ratio must be in [0, 1].")
        if patch_filter_max_tries <= 0:
            raise ValueError("patch_filter_max_tries must be positive.")

        self.city = city
        self.root_dir = Path(root_dir)
        self.patch_size = int(patch_size)
        self.split = split.lower()
        self.random_crop = self.split in {"train", "training"} and windows is None
        self.min_known_ratio = float(min_known_ratio)
        self.max_resample_attempts = int(max_resample_attempts)
        self.filter_train_patches = bool(filter_train_patches)
        self.min_valid_ratio = float(min_valid_ratio)
        self.min_unique_landcover_classes = int(min_unique_landcover_classes)
        self.min_weak_boundary_ratio = float(min_weak_boundary_ratio)
        self.patch_filter_max_tries = int(patch_filter_max_tries)
        self.use_heterogeneous_patch_filter = bool(use_heterogeneous_patch_filter)
        self.path = discover_worldcover_file(city=city, root_dir=self.root_dir)
        with rasterio.open(self.path) as source:
            if source.count < 1:
                raise ValueError(f"WorldCover raster has no Map band: {self.path}")
            self.width = int(source.width)
            self.height = int(source.height)
            self.crs = source.crs
            self.transform = source.transform
            self.band_description = source.descriptions[0] if source.descriptions else None
        self._source: rasterio.io.DatasetReader | None = None

        self.windows = (
            _external_windows(self.width, self.height, windows)
            if windows is not None
            else _deterministic_windows(self.width, self.height, self.patch_size)
        )
        self.samples_per_epoch = samples_per_epoch or len(self.windows)
        if self.samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be positive.")

    def __len__(self) -> int:
        return self.samples_per_epoch if self.random_crop else len(self.windows)

    def __getstate__(self) -> dict[str, object]:
        """Open the WorldCover reader lazily in each DataLoader process."""
        state = self.__dict__.copy()
        state["_source"] = None
        return state

    def close(self) -> None:
        source = self._source
        self._source = None
        if source is not None:
            try:
                source.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _source_reader(self) -> rasterio.io.DatasetReader:
        if self._source is None or self._source.closed:
            self._source = rasterio.open(self.path, sharing=False)
        return self._source

    def _window_tuple(self, index: int) -> tuple[int, int, int, int]:
        """Choose one random or deterministic crop window."""
        if not self.random_crop:
            return self.windows[index]
        col_off = random.randint(0, self.width - self.patch_size)
        row_off = random.randint(0, self.height - self.patch_size)
        return (col_off, row_off, self.patch_size, self.patch_size)

    def _read_window(self, window_tuple: tuple[int, int, int, int]) -> Tensor:
        """Read Map band and remap raw classes for one patch."""
        col_off, row_off, width, height = window_tuple
        window = Window(col_off, row_off, width, height)
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                source = self._source_reader()
                raw = source.read(1, window=window)
                valid_mask = source.read_masks(1, window=window) > 0
                if source.nodata is not None:
                    valid_mask &= raw != source.nodata
                break
            except RasterioIOError as exc:
                last_error = exc
                self.close()
                if attempt == 1:
                    raise
        else:
            raise RasterioIOError(f"Failed to read WorldCover window {window}") from last_error
        compact = remap_worldcover_values(raw, valid_mask=valid_mask)
        return torch.from_numpy(compact).long()

    @staticmethod
    def _patch_quality(patch: Tensor) -> dict[str, float]:
        """Measure compact-id quality ratios for one WorldCover patch."""
        total_pixels = int(patch.numel())
        if total_pixels <= 0:
            raise ValueError("Landcover patch must contain pixels.")
        known = torch.count_nonzero((patch >= 1) & (patch <= 11)).item()
        unknown = torch.count_nonzero(patch == UNKNOWN_INDEX).item()
        ignored = torch.count_nonzero(patch == IGNORE_INDEX).item()
        heterogeneity = landcover_patch_stats(patch)
        return {
            "known_ratio": float(known / total_pixels),
            "unknown_ratio": float(unknown / total_pixels),
            "ignore_ratio": float(ignored / total_pixels),
            "valid_ratio": float(heterogeneity["valid_ratio"]),
            "unique_known_classes": float(heterogeneity["unique_known_classes"]),
            "weak_boundary_ratio": float(heterogeneity["weak_boundary_ratio"]),
        }

    def _sample_window_with_quality(
        self,
        index: int,
    ) -> tuple[tuple[int, int, int, int], Tensor, dict[str, object]]:
        """Read one patch and filter low-information random training windows."""
        should_filter = self.random_crop and (
            self.filter_train_patches or self.use_heterogeneous_patch_filter
        )
        if not should_filter:
            window_tuple = self._window_tuple(index)
            patch = self._read_window(window_tuple)
            quality = self._patch_quality(patch)
            return (
                window_tuple,
                patch,
                {
                    **quality,
                    "resample_attempts": 1,
                    "accepted_by_filter": False,
                },
            )

        best_window: tuple[int, int, int, int] | None = None
        best_patch: Tensor | None = None
        best_quality: dict[str, float] | None = None
        max_attempts = (
            self.patch_filter_max_tries
            if self.use_heterogeneous_patch_filter
            else self.max_resample_attempts
        )
        for attempt in range(1, max_attempts + 1):
            window_tuple = self._window_tuple(index)
            patch = self._read_window(window_tuple)
            quality = self._patch_quality(patch)
            score = quality["weak_boundary_ratio"] if self.use_heterogeneous_patch_filter else quality["known_ratio"]
            best_score = (
                -1.0
                if best_quality is None
                else (
                    best_quality["weak_boundary_ratio"]
                    if self.use_heterogeneous_patch_filter
                    else best_quality["known_ratio"]
                )
            )
            if best_quality is None or score > best_score:
                best_window = window_tuple
                best_patch = patch
                best_quality = quality
            if self.use_heterogeneous_patch_filter:
                accepted, heterogeneity_stats = accept_patch_by_heterogeneity(
                    patch,
                    min_valid_ratio=self.min_valid_ratio,
                    min_unique_classes=self.min_unique_landcover_classes,
                    min_weak_boundary_ratio=self.min_weak_boundary_ratio,
                    max_tries=self.patch_filter_max_tries,
                )
                quality.update(
                    {
                        "valid_ratio": float(heterogeneity_stats["valid_ratio"]),
                        "unique_known_classes": float(heterogeneity_stats["unique_known_classes"]),
                        "weak_boundary_ratio": float(heterogeneity_stats["weak_boundary_ratio"]),
                    }
                )
            else:
                accepted = quality["known_ratio"] >= self.min_known_ratio
            if accepted:
                return (
                    window_tuple,
                    patch,
                    {
                        **quality,
                        "resample_attempts": attempt,
                        "accepted_by_filter": True,
                    },
                )

        if best_window is None or best_patch is None or best_quality is None:
            raise RuntimeError("Landcover patch filtering did not sample any candidate patch.")
        return (
            best_window,
            best_patch,
            {
                **best_quality,
                "resample_attempts": max_attempts,
                "accepted_by_filter": False,
            },
        )

    def __getitem__(self, index: int) -> dict[str, object]:
        window_tuple, patch, quality = self._sample_window_with_quality(index)
        col_off, row_off, width, height = window_tuple
        return {
            "landcover": patch,
            "metadata": {
                "city": self.city,
                "split": self.split,
                "window": {
                    "col_off": col_off,
                    "row_off": row_off,
                    "width": width,
                    "height": height,
                },
                "class_mapping": _class_mapping_metadata(),
                "landcover_quality": quality,
            },
        }


def landcover_collate_fn(samples: list[dict[str, object]]) -> dict[str, object]:
    """Collate compact WorldCover patches."""
    if not samples:
        raise ValueError("Cannot collate an empty landcover batch.")
    return {
        "landcover": torch.stack([sample["landcover"] for sample in samples], dim=0),
        "metadata": {
            "city": samples[0]["metadata"]["city"],
            "split": samples[0]["metadata"]["split"],
            "class_mapping": samples[0]["metadata"]["class_mapping"],
            "patches": [sample["metadata"] for sample in samples],
        },
    }


def build_landcover_dataloader(
    city: str,
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 1,
    patch_size: int = 128,
    num_workers: int = 0,
    shuffle: bool = True,
    split: str = "train",
    samples_per_epoch: int | None = None,
    min_known_ratio: float = 0.20,
    max_resample_attempts: int = 20,
    filter_train_patches: bool = True,
    min_valid_ratio: float = 0.5,
    min_unique_landcover_classes: int = 2,
    min_weak_boundary_ratio: float = 0.01,
    patch_filter_max_tries: int = 50,
    use_heterogeneous_patch_filter: bool = False,
    windows: Sequence[dict[str, int]] | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    """Build an ESA WorldCover compact-id patch DataLoader."""
    dataset = LandcoverPatchDataset(
        city=city,
        root_dir=root_dir,
        patch_size=patch_size,
        split=split,
        samples_per_epoch=samples_per_epoch,
        min_known_ratio=min_known_ratio,
        max_resample_attempts=max_resample_attempts,
        filter_train_patches=filter_train_patches,
        min_valid_ratio=min_valid_ratio,
        min_unique_landcover_classes=min_unique_landcover_classes,
        min_weak_boundary_ratio=min_weak_boundary_ratio,
        patch_filter_max_tries=patch_filter_max_tries,
        use_heterogeneous_patch_filter=use_heterogeneous_patch_filter,
        windows=windows,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=landcover_collate_fn,
        persistent_workers=bool(num_workers > 0),
    )


def run_landcover_dataloader_sanity_test(
    city: str = "IM",
    root_dir: str | Path = DEFAULT_DATA_ROOT,
    batch_size: int = 1,
    patch_size: int = 16,
    num_workers: int = 0,
    check_train_loader: bool = True,
) -> None:
    """Load one WorldCover batch and verify LandcoverEncoder compatibility."""
    loader = build_landcover_dataloader(
        city=city,
        root_dir=root_dir,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="test",
    )
    batch = next(iter(loader))
    landcover = batch["landcover"]
    if landcover.dtype != torch.long:
        raise AssertionError(f"Expected torch.long landcover ids, got {landcover.dtype}")
    if int(landcover.min().item()) < 0:
        raise AssertionError("Landcover compact ids contain negative values.")
    if int(landcover.max().item()) >= NUM_LANDCOVER_CLASSES:
        raise AssertionError("Landcover compact ids exceed encoder vocabulary.")

    from models.encoders.landcover.encoder import LandcoverEncoder

    embed_dim = 48
    encoder = LandcoverEncoder(embed_dim=embed_dim, hidden_dim=32, depth=1).eval()
    with torch.no_grad():
        embedding = encoder(landcover)
    expected_shape = (landcover.shape[0], landcover.shape[1], landcover.shape[2], embed_dim)
    if tuple(embedding.shape) != expected_shape:
        raise AssertionError(f"LandcoverEncoder output {tuple(embedding.shape)} != {expected_shape}")
    quality = batch["metadata"]["patches"][0]["landcover_quality"]
    print(
        "Landcover DataLoader sanity test passed:",
        f"landcover={tuple(landcover.shape)}",
        f"embedding={tuple(embedding.shape)}",
        f"min={int(landcover.min().item())}",
        f"max={int(landcover.max().item())}",
        f"known_ratio={quality['known_ratio']:.4f}",
        f"unknown_ratio={quality['unknown_ratio']:.4f}",
        f"ignore_ratio={quality['ignore_ratio']:.4f}",
        f"resample_attempts={quality['resample_attempts']}",
    )

    if not check_train_loader:
        return

    train_loader = build_landcover_dataloader(
        city=city,
        root_dir=root_dir,
        batch_size=batch_size,
        patch_size=patch_size,
        num_workers=num_workers,
        shuffle=False,
        split="train",
        min_known_ratio=0.20,
        filter_train_patches=True,
    )
    train_batch = next(iter(train_loader))
    train_landcover = train_batch["landcover"]
    if train_landcover.dtype != torch.long:
        raise AssertionError(f"Expected train torch.long landcover ids, got {train_landcover.dtype}")
    if int(train_landcover.min().item()) < 0:
        raise AssertionError("Train landcover compact ids contain negative values.")
    if int(train_landcover.max().item()) >= NUM_LANDCOVER_CLASSES:
        raise AssertionError("Train landcover compact ids exceed encoder vocabulary.")
    with torch.no_grad():
        train_embedding = encoder(train_landcover)
    train_expected_shape = (
        train_landcover.shape[0],
        train_landcover.shape[1],
        train_landcover.shape[2],
        embed_dim,
    )
    if tuple(train_embedding.shape) != train_expected_shape:
        raise AssertionError(
            f"Train LandcoverEncoder output {tuple(train_embedding.shape)} != {train_expected_shape}"
        )
    train_quality = train_batch["metadata"]["patches"][0]["landcover_quality"]
    print(
        "Landcover filtered train patch check passed:",
        f"landcover={tuple(train_landcover.shape)}",
        f"embedding={tuple(train_embedding.shape)}",
        f"known_ratio={train_quality['known_ratio']:.4f}",
        f"unknown_ratio={train_quality['unknown_ratio']:.4f}",
        f"ignore_ratio={train_quality['ignore_ratio']:.4f}",
        f"resample_attempts={train_quality['resample_attempts']}",
    )


if __name__ == "__main__":
    run_landcover_dataloader_sanity_test()
