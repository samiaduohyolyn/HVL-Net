from __future__ import annotations

from datetime import date

import numpy as np
import rasterio
from rasterio.transform import from_origin

from scripts.validate_external_process_structure_controls import (
    CLCD_BUILT,
    CLCD_VEGETATION,
    _built_control_masks,
    _catcd_structure_score,
    _continuous_rows,
    _finite_difference_gradient,
    _mcd12q2_transition_score,
)


def _write_raster(path, arrays, descriptions, transform) -> None:
    stack = np.stack(arrays).astype("float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=stack.shape[1],
        width=stack.shape[2],
        count=stack.shape[0],
        dtype="float32",
        crs="EPSG:6933",
        transform=transform,
        nodata=-9999.0,
    ) as destination:
        destination.write(stack)
        for index, description in enumerate(descriptions, start=1):
            destination.set_band_description(index, description)


def test_finite_difference_gradient_does_not_bridge_invalid_gap() -> None:
    values = np.tile(np.arange(7, dtype="float32"), (5, 1))
    valid = np.ones_like(values, dtype=bool)
    valid[:, 3] = False
    gradient = _finite_difference_gradient(values, valid)
    assert np.isnan(gradient[:, 3]).all()
    assert np.allclose(gradient[1:-1, 1], 1.0)
    assert np.allclose(gradient[1:-1, 5], 1.0)


def test_mcd_and_catcd_build_independent_continuous_scores(tmp_path) -> None:
    height, width = 30, 36
    transform = from_origin(0, height * 1500, 1500, 1500)
    rows, cols = np.indices((height, width), dtype="float32")
    epoch = float((date(2024, 1, 1) - date(1970, 1, 1)).days)
    spatial = cols * 1.5 + 6.0 * np.sin(rows / 4.0)
    mcd_arrays = [
        np.ones_like(spatial),
        epoch + 90.0 + spatial,
        epoch + 170.0 + 0.7 * spatial,
        epoch + 270.0 + 0.9 * spatial,
        1200.0 + 20.0 * spatial,
        800.0 + 8.0 * spatial,
        np.zeros_like(spatial),
    ]
    mcd_path = tmp_path / "mcd.tif"
    _write_raster(
        mcd_path,
        mcd_arrays,
        [
            "NumCycles",
            "Greenup_1",
            "Peak_1",
            "Dormancy_1",
            "EVI_Amplitude_1",
            "EVI_Area_1",
            "QA_Overall_1",
        ],
        transform,
    )
    mcd_score, mcd_valid, metadata = _mcd12q2_transition_score(
        mcd_path,
        2024,
        1,
        transform,
        (height, width),
        0.5,
    )
    assert mcd_valid.sum() > 900
    assert np.nanmin(mcd_score) >= 0.0
    assert np.nanmax(mcd_score) <= 1.0
    assert metadata["dataset"] == "MODIS/061/MCD12Q2"

    catcd_path = tmp_path / "catcd.tif"
    treecover = np.clip(5.0 + cols * 2.0 + 10.0 * np.sin(rows / 5.0), 0.0, 100.0)
    _write_raster(catcd_path, [treecover], ["TreeCover"], transform)
    catcd_score, catcd_valid, catcd_metadata, local_std = _catcd_structure_score(
        catcd_path,
        1,
        0,
        None,
        transform,
        (height, width),
        0.5,
    )
    assert catcd_valid.sum() > 900
    assert np.isfinite(local_std[catcd_valid]).all()
    assert "continuous tree-cover" in catcd_metadata["score_definition"]
    assert np.nanmax(catcd_score) <= 1.0


def test_continuous_enrichment_and_built_control_are_separate() -> None:
    height, width = 40, 40
    transform = from_origin(0, height * 1500, 1500, 1500)
    rows, cols = np.indices((height, width), dtype="float32")
    target = (rows + cols) / float(2 * (height - 1))
    probability = target.copy()
    valid = np.ones((height, width), dtype=bool)
    rows_out, _ = _continuous_rows(
        source_name="synthetic",
        source_year=2024,
        probability=probability,
        target=target,
        valid_mask=valid,
        transform=transform,
        top_fractions=[0.10],
        block_sizes=[10.0],
        replicates=200,
        seed=11,
        max_rank_cells=10_000,
    )
    assert rows_out[0]["target_enrichment"] > 1.0
    assert rows_out[0]["spearman_rho"] > 0.99

    categories = np.full((height, width), 2, dtype="int16")
    categories[15:25, 15:25] = CLCD_BUILT[0]
    boundary, background, radii = _built_control_masks(
        categories,
        np.ones_like(valid),
        valid,
        CLCD_BUILT,
        CLCD_VEGETATION,
        boundary_km=1.5,
        background_inner_km=3.0,
        background_outer_km=7.5,
        resolution_m=1500.0,
    )
    assert boundary.any()
    assert background.any()
    assert not np.any(boundary & background)
    assert radii["boundary_pixels"] == 1
