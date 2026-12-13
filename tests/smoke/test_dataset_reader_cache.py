from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.transform import from_origin
from rasterio.windows import Window

from datasets.landcover import LandcoverPatchDataset
from datasets.ndvi_evi import VegetationPatchDataset


def _write_test_raster(
    path: Path,
    values: np.ndarray,
    *,
    nodata: float,
    transform: Affine | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=int(values.shape[-2]),
        width=int(values.shape[-1]),
        count=int(values.shape[0]),
        dtype=str(values.dtype),
        crs="EPSG:4326",
        transform=transform or from_origin(100.0, 40.0, 0.01, 0.01),
        nodata=nodata,
    ) as dataset:
        dataset.write(values)


def test_vegetation_cached_reader_reuses_handle_and_preserves_values(tmp_path: Path) -> None:
    path = tmp_path / "vegetation.tif"
    values = np.stack(
        (
            np.arange(36, dtype="float32").reshape(6, 6),
            np.arange(36, dtype="float32").reshape(6, 6) + 100.0,
        )
    )
    _write_test_raster(path, values, nodata=-9999.0)
    dataset = VegetationPatchDataset.__new__(VegetationPatchDataset)
    dataset._readers = {}
    window = Window(1, 1, 3, 3)

    first = dataset._read_cached_bands(path, (1, 2), window, -9999.0)
    reader = dataset._readers[path]
    environment = dataset._io_env
    second = dataset._read_cached_bands(path, (1, 2), window, -9999.0)

    assert dataset._readers[path] is reader
    assert environment is not None
    assert dataset._io_env is environment
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, values[:, 1:4, 1:4])
    dataset.close()
    assert reader.closed
    assert dataset._io_env is None


def test_vegetation_dataset_offsets_stats_reads_after_aoi_crop(tmp_path: Path) -> None:
    raw_transform = from_origin(100.0, 40.0, 0.01, 0.01)
    processed_transform = from_origin(100.0, 39.99, 0.01, 0.01)
    stats = np.zeros((8, 6, 4), dtype="float32")
    stats[1] = np.arange(6, dtype="float32")[:, None] + 10.0
    filled = np.zeros((4, 4, 4), dtype="float32")
    filled[2] = 0.4
    filled[3] = 0.5
    qa = np.zeros((4, 4, 4), dtype="uint8")
    qa[1] = 1

    _write_test_raster(
        tmp_path / "ndvi_evi/QH/S2_NDVI_EVI_V2_2024_01_QH_500M.tif",
        stats,
        nodata=-9999.0,
        transform=raw_transform,
    )
    _write_test_raster(
        tmp_path
        / "ndvi_evi_filled/QH/S2_NDVI_EVI_V2_2024_01_QH_500M_filled.tif",
        filled,
        nodata=-9999.0,
        transform=processed_transform,
    )
    _write_test_raster(
        tmp_path
        / "ndvi_evi_gapmask/QH/S2_NDVI_EVI_V2_2024_01_QH_500M_gapmask.tif",
        qa,
        nodata=255,
        transform=processed_transform,
    )

    dataset = VegetationPatchDataset(
        city="QH",
        root_dir=tmp_path,
        patch_size=4,
        split="val",
        periods=["2024_01"],
        clamp_index_values=False,
    )
    month = dataset[0]["veg"].numpy()[0]

    assert dataset._stats_window_offsets == {"2024_01": (0, 1)}
    np.testing.assert_array_equal(month[2], stats[1, 1:5, :])
    dataset.close()


def test_landcover_dataset_reuses_one_reader(tmp_path: Path) -> None:
    path = tmp_path / "worldcover" / "IM" / "worldcover_2021_test.tif"
    values = np.full((1, 6, 6), 30, dtype="uint8")
    _write_test_raster(path, values, nodata=255)
    window = {"row_off": 0, "col_off": 0, "height": 4, "width": 4}
    dataset = LandcoverPatchDataset(
        city="IM",
        root_dir=tmp_path,
        patch_size=4,
        split="val",
        windows=[window],
    )

    first = dataset[0]["landcover"]
    reader = dataset._source
    second = dataset[0]["landcover"]

    assert reader is not None
    assert dataset._source is reader
    np.testing.assert_array_equal(first.numpy(), second.numpy())
    dataset.close()
    assert reader.closed
