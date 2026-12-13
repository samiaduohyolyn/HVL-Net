"""Align large external-validation rasters to a registered prediction grid.

The reprojection is band-to-band and therefore does not materialize the full
China-wide CATCD raster in memory.  Continuous tree cover is area-averaged;
categorical CLCD is resampled by the modal class.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--catcd", type=Path, required=True)
    parser.add_argument("--catcd-output", type=Path, required=True)
    parser.add_argument("--clcd", type=Path, required=True)
    parser.add_argument("--clcd-output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def _output_profile(
    template: rasterio.io.DatasetReader,
    *,
    dtype: str,
    nodata: float | int,
) -> dict:
    profile = template.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype=dtype,
        nodata=nodata,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="DEFLATE",
        predictor=3 if dtype.startswith("float") else 2,
        BIGTIFF="IF_SAFER",
    )
    return profile


def _align(
    source_path: Path,
    output_path: Path,
    template_path: Path,
    *,
    dtype: str,
    dst_nodata: float | int,
    resampling: Resampling,
    threads: int,
    product: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(template_path) as template, rasterio.open(source_path) as source:
        if source.crs is None or template.crs is None:
            raise ValueError("Both source and template rasters must define a CRS.")
        profile = _output_profile(template, dtype=dtype, nodata=dst_nodata)
        with rasterio.open(output_path, "w", **profile) as destination:
            reproject(
                source=rasterio.band(source, 1),
                destination=rasterio.band(destination, 1),
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=template.transform,
                dst_crs=template.crs,
                dst_nodata=dst_nodata,
                resampling=resampling,
                num_threads=max(1, threads),
                init_dest_nodata=True,
            )
            destination.update_tags(
                external_validation_product=product,
                source_path=str(source_path.resolve()),
                template_path=str(template_path.resolve()),
                resampling=resampling.name,
                role="external_validation_only",
            )


def main() -> None:
    args = parse_args()
    _align(
        args.catcd,
        args.catcd_output,
        args.template,
        dtype="float32",
        dst_nodata=-9999.0,
        resampling=Resampling.average,
        threads=args.threads,
        product="CATCD tree cover",
    )
    _align(
        args.clcd,
        args.clcd_output,
        args.template,
        dtype="uint8",
        dst_nodata=0,
        resampling=Resampling.mode,
        threads=args.threads,
        product="CLCD land cover",
    )


if __name__ == "__main__":
    main()
