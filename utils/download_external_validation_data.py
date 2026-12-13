"""Submit Google Earth Engine exports used only for independent validation.

MCD12Q2 is a public catalog collection and can be exported directly.  CATCD
is distributed through a shared Earth Engine script rather than a stable
catalog ID, so the exact image/collection asset ID must be copied from the
publisher's current script and supplied explicitly.  This avoids silently
binding the experiment to an unverified community asset.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import ee
    import geemap
except ModuleNotFoundError:
    ee = None
    geemap = None


MCD12Q2_DATASET = "MODIS/061/MCD12Q2"
MCD12Q2_BANDS = [
    "NumCycles",
    "Greenup_1",
    "Peak_1",
    "Dormancy_1",
    "EVI_Amplitude_1",
    "EVI_Area_1",
    "QA_Overall_1",
]
WORLDCOVER_DATASET = "ESA/WorldCover/v200/2021"
DEFAULT_CRS = "EPSG:4326"
MAX_PIXELS = 1e13
FILE_DIMENSIONS = 8192


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "status"))
    parser.add_argument("--city", default="IM")
    parser.add_argument(
        "--products",
        nargs="+",
        choices=("mcd12q2", "catcd", "worldcover"),
        default=["mcd12q2"],
    )
    parser.add_argument("--mcd-year", type=int, default=2024)
    parser.add_argument("--catcd-year", type=int, default=2025)
    catcd_source = parser.add_mutually_exclusive_group()
    catcd_source.add_argument(
        "--catcd-image-asset",
        help="Exact publisher GEE image asset ID for the requested CATCD year.",
    )
    catcd_source.add_argument(
        "--catcd-collection-asset",
        help="Exact publisher GEE ImageCollection asset ID.",
    )
    parser.add_argument(
        "--catcd-bands",
        nargs="+",
        default=["TreeCover"],
        help="Use `TreeCover Uncertainty` when both are exposed by the asset.",
    )
    parser.add_argument(
        "--catcd-year-property",
        default="year",
        help=(
            "Numeric property used to select a year from a CATCD collection. "
            "Use system:time_start only with a publisher collection that carries dates."
        ),
    )
    parser.add_argument("--drive-folder", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _require_ee() -> None:
    if ee is None or geemap is None:
        raise ModuleNotFoundError(
            "earthengine-api and geemap are required; activate ecoregion_py312."
        )


def _initialize() -> None:
    _require_ee()
    try:
        ee.Initialize()
    except Exception:
        ee.Authenticate()
        ee.Initialize()


def _boundary_path(city: str) -> Path:
    normalized = city.strip().upper()
    path = Path("data") / "boundary" / f"{normalized}_City.geojson"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_aoi(path: Path) -> Any:
    value = geemap.geojson_to_ee(str(path))
    return value.geometry() if hasattr(value, "geometry") else ee.Geometry(value)


def _existing_descriptions() -> set[str]:
    descriptions: set[str] = set()
    for task in ee.batch.Task.list():
        status = task.status()
        if status.get("state") in {"READY", "RUNNING", "COMPLETED"}:
            description = status.get("description")
            if description:
                descriptions.add(str(description))
    return descriptions


def _submit(
    *,
    image: Any,
    description: str,
    region: Any,
    folder: str,
    scale: float,
    existing: set[str],
    overwrite: bool,
) -> str | None:
    if description in existing and not overwrite:
        print(f"Skipped existing Earth Engine task: {description}")
        return None
    task = ee.batch.Export.image.toDrive(
        image=image.clip(region),
        description=description,
        folder=folder,
        fileNamePrefix=description,
        region=region,
        scale=float(scale),
        crs=DEFAULT_CRS,
        maxPixels=MAX_PIXELS,
        fileFormat="GeoTIFF",
        fileDimensions=FILE_DIMENSIONS,
        skipEmptyTiles=True,
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    existing.add(description)
    return str(task.id)


def _mcd12q2(year: int) -> Any:
    start = f"{year:04d}-01-01"
    end = f"{year + 1:04d}-01-01"
    image = ee.ImageCollection(MCD12Q2_DATASET).filterDate(start, end).first()
    return image.select(MCD12Q2_BANDS).toFloat()


def _worldcover() -> Any:
    image = ee.Image(WORLDCOVER_DATASET)
    try:
        image.bandNames().getInfo()
        return image.select("Map")
    except Exception:
        return ee.ImageCollection(WORLDCOVER_DATASET).first().select("Map")


def _catcd(args: argparse.Namespace) -> Any:
    if args.catcd_image_asset:
        image = ee.Image(args.catcd_image_asset)
    elif args.catcd_collection_asset:
        collection = ee.ImageCollection(args.catcd_collection_asset)
        if args.catcd_year_property == "system:time_start":
            image = collection.filterDate(
                f"{args.catcd_year:04d}-01-01",
                f"{args.catcd_year + 1:04d}-01-01",
            ).first()
        else:
            image = collection.filter(
                ee.Filter.eq(args.catcd_year_property, int(args.catcd_year))
            ).first()
    else:
        raise ValueError(
            "CATCD export requires --catcd-image-asset or --catcd-collection-asset. "
            "Copy the publisher asset ID from the current shared GEE script."
        )
    return ee.Image(image).select(args.catcd_bands).toFloat()


def _status() -> None:
    rows = []
    for task in ee.batch.Task.list():
        status = task.status()
        description = str(status.get("description", ""))
        if not description.startswith("EcoRegionExternal_"):
            continue
        rows.append(
            {
                "description": description,
                "state": status.get("state"),
                "task_id": status.get("id"),
                "error_message": status.get("error_message"),
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def main() -> None:
    args = _parse_args()
    args.city = args.city.strip().upper()
    _initialize()
    if args.action == "status":
        _status()
        return

    boundary = _boundary_path(args.city)
    aoi = _load_aoi(boundary)
    folder = args.drive_folder or f"EcoRegion_external_validation_{args.city}"
    existing = _existing_descriptions()
    submitted: list[dict[str, Any]] = []
    if "mcd12q2" in args.products:
        description = f"EcoRegionExternal_MCD12Q2_{args.mcd_year}_{args.city}_500M"
        task_id = _submit(
            image=_mcd12q2(int(args.mcd_year)),
            description=description,
            region=aoi,
            folder=folder,
            scale=500,
            existing=existing,
            overwrite=bool(args.overwrite),
        )
        if task_id:
            submitted.append(
                {
                    "task_id": task_id,
                    "description": description,
                    "dataset": MCD12Q2_DATASET,
                    "year": int(args.mcd_year),
                    "bands": MCD12Q2_BANDS,
                    "scale_m": 500,
                }
            )
    if "catcd" in args.products:
        description = f"EcoRegionExternal_CATCD_{args.catcd_year}_{args.city}_30M"
        task_id = _submit(
            image=_catcd(args),
            description=description,
            region=aoi,
            folder=folder,
            scale=30,
            existing=existing,
            overwrite=bool(args.overwrite),
        )
        if task_id:
            submitted.append(
                {
                    "task_id": task_id,
                    "description": description,
                    "dataset": "CATCD publisher asset",
                    "asset": args.catcd_image_asset or args.catcd_collection_asset,
                    "year": int(args.catcd_year),
                    "bands": list(args.catcd_bands),
                    "scale_m": 30,
                }
            )
    if "worldcover" in args.products:
        description = f"EcoRegionExternal_WorldCover_2021_{args.city}_500M"
        task_id = _submit(
            image=_worldcover(),
            description=description,
            region=aoi,
            folder=folder,
            scale=500,
            existing=existing,
            overwrite=bool(args.overwrite),
        )
        if task_id:
            submitted.append(
                {
                    "task_id": task_id,
                    "description": description,
                    "dataset": WORLDCOVER_DATASET,
                    "year": 2021,
                    "bands": ["Map"],
                    "scale_m": 500,
                }
            )

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "city": args.city,
        "aoi": str(boundary.resolve()),
        "drive_folder": folder,
        "crs": DEFAULT_CRS,
        "role": "independent validation only; never model input or training target",
        "submitted_tasks": submitted,
    }
    manifest_dir = Path("data") / "external_validation"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"gee_export_manifest_{args.city}.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
