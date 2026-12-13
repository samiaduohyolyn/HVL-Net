# -*- coding: utf-8 -*-
"""Submit Google Earth Engine downloads for EcoRegion.

This is the only download script in the project. It submits GEE batch exports
to Google Drive and also provides status/cancel helpers for those tasks.

Cloud/quality masking is implemented here, not as a separate stage:
1. Load COPERNICUS/S2_SR_HARMONIZED.
2. Load COPERNICUS/S2_CLOUD_PROBABILITY.
3. Join SR and cloud-probability images by date and system:index.
4. Combine cloud probability, SCL classes, and morphological cloud-edge filtering.
5. Compute NDVI/EVI and export monthly ecological transition statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

try:
    import ee
    import geemap
except ModuleNotFoundError:
    ee = None
    geemap = None


# -----------------------------
# Project download configuration
# -----------------------------

DEFAULT_CITY = "IM"
START_DATE = date(2018, 1, 1)
END_DATE = date(2025, 12, 31)

S2_SR_DATASET = "COPERNICUS/S2_SR_HARMONIZED"
S2_CLOUD_PROBABILITY_DATASET = "COPERNICUS/S2_CLOUD_PROBABILITY"
WORLDCOVER_DATASET = "ESA/WorldCover/v200/2021"

CLOUD_PROBABILITY_THRESHOLD = 40 # 60 -> 40
SCL_CLOUD_SHADOW = 3
SCL_WATER = 6
SCL_CLOUD_MEDIUM_PROBABILITY = 8
SCL_CLOUD_HIGH_PROBABILITY = 9
SCL_THIN_CIRRUS = 10
SCL_SNOW_ICE = 11
CLOUD_EDGE_EROSION_PIXELS = 1
CLOUD_EDGE_DILATION_PIXELS = 2
EXPORT_SCALE = 500 # 1000 -> 500
EXPORT_CRS = "EPSG:4326"
MAX_PIXELS = 1e13
FILE_DIMENSIONS = 8192
DRIVE_FOLDER_PREFIX = "EcoRegion_GEE"
TEMPORAL = "monthly"
DATASET_VERSION = "V1"

VEGETATION_EXPORT_BANDS = [
    "NDVI_median",
    "NDVI_p25",
    "NDVI_p75",
    "NDVI_stddev",
    "EVI_median",
    "EVI_p25",
    "EVI_p75",
    "EVI_stddev",
    "VALID_OBS_COUNT",
    "MASK_REASON",
]

DATA_DIR = Path("data")
BOUNDARY_DIR = DATA_DIR / "boundary"


def normalize_city(city: str | None = DEFAULT_CITY) -> str:
    """Normalize a boundary city/region code such as IM, GX, QH, or XJ."""
    if city is None:
        city = DEFAULT_CITY
    city = city.strip().upper()
    if not city:
        raise ValueError("city must be a non-empty boundary code")
    return city


def require_earth_engine() -> None:
    """Raise a clear error when Earth Engine dependencies are missing."""
    if ee is None or geemap is None:
        raise ModuleNotFoundError(
            "Missing required download dependencies: earthengine-api/geemap. "
            "Install requirements.txt in the active environment."
        )


def drive_folder_for_city(city: str) -> str:
    """Return the Google Drive folder used for one AOI code."""
    return f"{DRIVE_FOLDER_PREFIX}_{city}_{EXPORT_SCALE}M"


def manifest_path_for_city(city: str) -> Path: 
    """Return local GEE manifest path for one AOI code."""
    return DATA_DIR / f"gee_drive_exports_manifest_{city}_{EXPORT_SCALE}M.json"


def project_task_suffix(city: str) -> str:
    """Return task suffix used to filter project tasks."""
    return f"_{city}_{EXPORT_SCALE}M"


# -----------------------------
# Earth Engine and AOI
# -----------------------------


def initialize_earth_engine(project: str | None = None) -> None:
    """Initialize Google Earth Engine for an optional Cloud project."""
    require_earth_engine()
    initialize_kwargs = {"project": project} if project else {}
    try:
        ee.Initialize(**initialize_kwargs)
    except Exception:
        ee.Authenticate()
        ee.Initialize(**initialize_kwargs)


def boundary_path_for_city(city: str) -> Path:
    """Resolve boundary GeoJSON by city/region code."""
    city = normalize_city(city)
    if not BOUNDARY_DIR.exists():
        raise FileNotFoundError(f"Boundary directory not found: {BOUNDARY_DIR}")

    boundary_path = BOUNDARY_DIR / f"{city}_City.geojson"
    if not boundary_path.exists():
        available = ", ".join(path.stem.replace("_City", "") for path in sorted(BOUNDARY_DIR.glob("*_City.geojson")))
        raise FileNotFoundError(
            f"Boundary file not found for city code '{city}': {boundary_path}. "
            f"Available city codes: {available}"
        )
    return boundary_path


def load_ee_aoi(aoi_path: str | Path) -> ee.Geometry:
    """Load local GeoJSON as an Earth Engine geometry."""
    aoi_object = geemap.geojson_to_ee(str(aoi_path))
    if hasattr(aoi_object, "geometry"):
        return aoi_object.geometry()
    return ee.Geometry(aoi_object)


def month_ranges(start_date: date, end_date: date) -> Iterable[tuple[date, date]]:
    """Yield monthly [start, next_start) ranges."""
    year = start_date.year
    month = start_date.month

    while date(year, month, 1) <= end_date:
        current_start = date(year, month, 1)
        next_start = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)

        yield current_start, next_start

        year = next_start.year
        month = next_start.month


def annual_ranges(start_date: date, end_date: date) -> Iterable[tuple[date, date]]:
    """Yield annual [start, next_start) ranges."""
    for year in range(start_date.year, end_date.year + 1):
        yield date(year, 1, 1), date(year + 1, 1, 1)


# -----------------------------
# Sentinel-2 cloud masking
# -----------------------------


def add_match_date(image: ee.Image) -> ee.Image:
    """Add date key for matching SR and cloud-probability images."""
    return image.set(
        "match_date",
        ee.Date(image.get("system:time_start")).format("YYYY-MM-dd"),
    )


def get_sentinel2_with_cloud_probability(
    aoi: ee.Geometry,
    start_date: date,
    end_date: date,
) -> ee.ImageCollection:
    """Join Sentinel-2 SR with Sentinel-2 cloud probability."""
    s2_sr = (
        ee.ImageCollection(S2_SR_DATASET)
        .filterBounds(aoi)
        .filterDate(start_date.isoformat(), end_date.isoformat())
        .map(add_match_date)
    )

    s2_cloud_probability = (
        ee.ImageCollection(S2_CLOUD_PROBABILITY_DATASET)
        .filterBounds(aoi)
        .filterDate(start_date.isoformat(), end_date.isoformat())
        .select("probability")
        .map(add_match_date)
    )

    join_filter = ee.Filter.And(
        ee.Filter.equals(leftField="match_date", rightField="match_date"),
        ee.Filter.equals(leftField="system:index", rightField="system:index"),
    )

    joined = ee.Join.saveFirst("cloud_probability_image").apply(
        primary=s2_sr,
        secondary=s2_cloud_probability,
        condition=join_filter,
    )

    return ee.ImageCollection(joined).filter(
        ee.Filter.notNull(["cloud_probability_image"])
    )


def mask_clouds_with_probability(image: ee.Image) -> ee.Image:
    """Mask invalid observations while preserving semantic per-image QA bands."""
    cloud_probability = ee.Image(image.get("cloud_probability_image")).select(
        "probability"
    ).rename("cloud_probability")
    scl = image.select("SCL")
    observation_mask = cloud_probability.mask().And(scl.mask())

    scl_cloud = (
        scl.eq(SCL_CLOUD_MEDIUM_PROBABILITY)
        .Or(scl.eq(SCL_CLOUD_HIGH_PROBABILITY))
        .Or(scl.eq(SCL_THIN_CIRRUS))
    )
    probability_cloud = cloud_probability.gte(CLOUD_PROBABILITY_THRESHOLD)
    raw_cloud = probability_cloud.Or(scl_cloud).updateMask(observation_mask)

    # Erode small cloud speckles, then dilate the remaining cloud cores to absorb
    # cloud-edge contamination. The original cloud mask is retained with OR.
    cloud_edge = (
        raw_cloud
        .focal_min(radius=CLOUD_EDGE_EROSION_PIXELS, units="pixels")
        .focal_max(radius=CLOUD_EDGE_DILATION_PIXELS, units="pixels")
    )
    cloud_reason = raw_cloud.Or(cloud_edge).updateMask(observation_mask)

    shadow_raw = scl.eq(SCL_CLOUD_SHADOW).updateMask(observation_mask)
    snow_raw = scl.eq(SCL_SNOW_ICE).updateMask(observation_mask)
    water_raw = scl.eq(SCL_WATER).updateMask(observation_mask)

    shadow_reason = shadow_raw.And(cloud_reason.Not()).updateMask(observation_mask)
    snow_reason = (
        snow_raw
        .And(cloud_reason.Not())
        .And(shadow_raw.Not())
        .updateMask(observation_mask)
    )
    water_reason = (
        water_raw
        .And(cloud_reason.Not())
        .And(shadow_raw.Not())
        .And(snow_raw.Not())
        .updateMask(observation_mask)
    )

    invalid_observation = (
        cloud_reason
        .Or(shadow_raw)
        .Or(snow_raw)
        .Or(water_raw)
        .updateMask(observation_mask)
    )
    valid_mask = (
        invalid_observation
        .Not()
        .rename("valid_mask")
        .uint8()
        .updateMask(observation_mask)
    )
    total_mask = (
        ee.Image.constant(1)
        .rename("total_mask")
        .uint8()
        .updateMask(observation_mask)
    )

    cloud_masked_image = image.updateMask(valid_mask)

    return (
        cloud_masked_image
        .addBands(
            ee.Image.cat(
                [
                    valid_mask,
                    total_mask,
                    cloud_reason.rename("cloud_reason").uint8(),
                    shadow_reason.rename("shadow_reason").uint8(),
                    snow_reason.rename("snow_reason").uint8(),
                    water_reason.rename("water_reason").uint8(),
                    cloud_probability.toFloat(),
                ]
            ),
            overwrite=True,
        )
        .copyProperties(image, image.propertyNames())
    )


def add_ndvi_evi(image: ee.Image) -> ee.Image:
    """Compute NDVI/EVI on semantically valid Sentinel-2 observations."""
    scaled = image.select(["B2", "B4", "B8"]).multiply(0.0001)
    # Note: Sentinel-2 SR bands are scaled by 10000, so we rescale to [0, 1] before computing indices.

    blue = scaled.select("B2")
    red = scaled.select("B4")
    nir = scaled.select("B8")

    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
    evi = (
        nir.subtract(red)
        .multiply(2.5)
        .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
        .rename("EVI")
    )

    return (
        image
        .addBands(ee.Image.cat([ndvi.toFloat(), evi.toFloat()]), overwrite=True)
        .copyProperties(image, image.propertyNames())
    )


def ndvi_evi_composite(
    aoi: ee.Geometry,
    start_date: date,
    end_date: date,
) -> tuple[ee.Image | None, int]:
    """Build ecological monthly NDVI/EVI statistics and semantic mask reasons."""
    collection = (
        get_sentinel2_with_cloud_probability(aoi, start_date, end_date)
        .map(mask_clouds_with_probability)
        .map(add_ndvi_evi)
    )

    image_count = int(collection.size().getInfo())
    if image_count == 0:
        return None, 0

    ndvi_median = collection.select("NDVI").median().rename("NDVI_median").toFloat()
    ndvi_percentiles = (
        collection
        .select("NDVI")
        .reduce(ee.Reducer.percentile([25, 75]))
        .rename(["NDVI_p25", "NDVI_p75"])
        .toFloat()
    )
    ndvi_stddev = (
        collection
        .select("NDVI")
        .reduce(ee.Reducer.stdDev())
        .rename("NDVI_stddev")
        .toFloat()
    )

    evi_median = collection.select("EVI").median().rename("EVI_median").toFloat()
    evi_percentiles = (
        collection
        .select("EVI")
        .reduce(ee.Reducer.percentile([25, 75]))
        .rename(["EVI_p25", "EVI_p75"])
        .toFloat()
    )
    evi_stddev = (
        collection
        .select("EVI")
        .reduce(ee.Reducer.stdDev())
        .rename("EVI_stddev")
        .toFloat()
    )

    valid_count = (
        collection
        .select("valid_mask")
        .sum()
        .unmask(0)
        .rename("VALID_OBS_COUNT")
        .uint16()
    )
    total_count = (
        collection
        .select("total_mask")
        .sum()
        .unmask(0)
        .rename("total_count")
        .uint16()
    )

    cloud_count = collection.select("cloud_reason").sum().unmask(0).uint16()
    shadow_count = collection.select("shadow_reason").sum().unmask(0).uint16()
    snow_count = collection.select("snow_reason").sum().unmask(0).uint16()
    water_count = collection.select("water_reason").sum().unmask(0).uint16()

    mask_reason = (
        ee.Image.constant(5)
        .rename("MASK_REASON")
        .uint8()
        .where(water_count.gt(0), 4)
        .where(snow_count.gt(0), 3)
        .where(shadow_count.gt(0), 2)
        .where(cloud_count.gt(0), 1)
        .where(valid_count.gt(0), 0)
        .where(total_count.eq(0), 5)
    )

    aoi_mask = ee.Image.constant(1).clip(aoi).mask()
    mask_reason = (
        mask_reason
        .updateMask(aoi_mask)
        .unmask(255)
        .rename("MASK_REASON")
        .uint8()
    )

    monthly_composite = (
        ndvi_median
        .addBands(
            ee.Image.cat(
                [
                    ndvi_percentiles,
                    ndvi_stddev,
                    evi_median,
                    evi_percentiles,
                    evi_stddev,
                    valid_count,
                    mask_reason,
                ]
            ),
            overwrite=True,
        )
        .clip(aoi)
        # Earth Engine image exports require all GeoTIFF bands to have one
        # compatible dtype. QA bands are converted back to integer masks during
        # local processing.
        .toFloat()
    )

    return monthly_composite, image_count


# -----------------------------
# GEE export tasks
# -----------------------------


def load_worldcover_image() -> ee.Image:
    """Load ESA WorldCover v200 2021."""
    image = ee.Image(WORLDCOVER_DATASET)

    try:
        image.bandNames().getInfo()
        return image.select("Map")
    except Exception:
        collection_image = ee.ImageCollection(WORLDCOVER_DATASET).first()
        collection_image.bandNames().getInfo()
        return collection_image.select("Map")


def existing_task_descriptions() -> set[str]:
    """Return READY/RUNNING/COMPLETED task descriptions."""
    descriptions: set[str] = set()

    for task in ee.batch.Task.list():
        try:
            status = task.status()
        except Exception:
            continue

        description = status.get("description")
        state = status.get("state")
        if description and state in {"READY", "RUNNING", "COMPLETED"}:
            descriptions.add(description)

    return descriptions


def submit_drive_export(
    image: ee.Image,
    description: str,
    region: ee.Geometry,
    existing_descriptions: set[str],
    drive_folder: str,
    overwrite: bool = False,
) -> str | None:
    """Submit one image export to Google Drive."""
    if description in existing_descriptions and not overwrite:
        tqdm.write(f"Skipped existing EE task: {description}")
        return None

    task = ee.batch.Export.image.toDrive(
        image=image.clip(region),
        description=description,
        folder=drive_folder,
        fileNamePrefix=description,
        region=region,
        scale=EXPORT_SCALE,
        crs=EXPORT_CRS,
        maxPixels=MAX_PIXELS,
        fileFormat="GeoTIFF",
        fileDimensions=FILE_DIMENSIONS,
        skipEmptyTiles=True,
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    existing_descriptions.add(description)
    return task.id


def submit_vegetation_exports(
    aoi: ee.Geometry,
    existing_descriptions: set[str],
    city: str,
    drive_folder: str,
    start_date: date = START_DATE,
    end_date: date = END_DATE,
    overwrite: bool = False,
) -> list[dict[str, str]]:
    """Submit NDVI/EVI exports using the configured temporal aggregation."""
    if TEMPORAL not in {"monthly", "annual"}:
        raise ValueError("TEMPORAL must be 'monthly' or 'annual'")
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")

    ranges = (
        list(month_ranges(start_date, end_date))
        if TEMPORAL == "monthly"
        else list(annual_ranges(start_date, end_date))
    )
    unit = "month" if TEMPORAL == "monthly" else "year"
    desc = f"Submitting {TEMPORAL} NDVI/EVI exports"
    submitted: list[dict[str, str]] = []

    for start_date, end_date in tqdm(ranges, desc=desc, unit=unit):
        period = (
            f"{start_date.year}_{start_date.month:02d}"
            if TEMPORAL == "monthly"
            else str(start_date.year)
        )

        composite, image_count = ndvi_evi_composite(aoi, start_date, end_date)
        if composite is None or image_count == 0:
            tqdm.write(f"Skipped {period}: no matched Sentinel-2 images")
            continue

        description = f"S2_NDVI_EVI_{DATASET_VERSION}_{period}_{city}_{EXPORT_SCALE}M"
        task_id = submit_drive_export(
            image=composite.select(VEGETATION_EXPORT_BANDS).toFloat(),
            description=description,
            region=aoi,
            existing_descriptions=existing_descriptions,
            drive_folder=drive_folder,
            overwrite=overwrite,
        )

        if task_id:
            submitted.append(
                {
                    "task_id": task_id,
                    "description": description,
                    "bands": ",".join(VEGETATION_EXPORT_BANDS),
                    "city": city,
                    "period": period,
                    "temporal": TEMPORAL,
                }
            )

    return submitted


def submit_worldcover_export(
    aoi: ee.Geometry,
    existing_descriptions: set[str],
    city: str,
    drive_folder: str,
    overwrite: bool = False,
) -> list[dict[str, str]]:
    """Submit WorldCover export."""
    description = f"worldcover_2021_{DATASET_VERSION}_{city}_{EXPORT_SCALE}M"
    task_id = submit_drive_export(
        image=load_worldcover_image(),
        description=description,
        region=aoi,
        existing_descriptions=existing_descriptions,
        drive_folder=drive_folder,
        overwrite=overwrite,
    )

    if not task_id:
        return []

    return [
        {
            "task_id": task_id,
            "description": description,
            "bands": "Map",
            "city": city,
            "period": "2021",
            "temporal": "static",
        }
    ]


def write_manifest(
    city: str,
    aoi_path: Path,
    drive_folder: str,
    submitted_tasks: list[dict[str, str]],
    start_date: date = START_DATE,
    end_date: date = END_DATE,
    project: str | None = None,
) -> None:
    """Write local manifest for submitted GEE tasks."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "city": city,
        "earth_engine_project": project,
        "aoi": str(aoi_path),
        "drive_folder": drive_folder,
        "local_raw_dirs": {
            "ndvi_evi": str(DATA_DIR / "ndvi_evi" / city),
            "worldcover": str(DATA_DIR / "worldcover" / city),
        },
        "scale": EXPORT_SCALE,
        "crs": EXPORT_CRS,
        "file_dimensions": FILE_DIMENSIONS,
        "temporal": TEMPORAL,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "cloud_probability_threshold": CLOUD_PROBABILITY_THRESHOLD,
        "submitted_task_count": len(submitted_tasks),
        "submitted_tasks": submitted_tasks,
    }
    manifest_path = manifest_path_for_city(city)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def submit_download_tasks(
    city: str | None = DEFAULT_CITY,
    overwrite: bool = False,
    start_date: date = START_DATE,
    end_date: date = END_DATE,
    project: str | None = None,
) -> None:
    """Submit all configured GEE download tasks."""
    city = normalize_city(city)
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    initialize_earth_engine(project=project)
    resolved_aoi_path = boundary_path_for_city(city)
    aoi = load_ee_aoi(resolved_aoi_path)
    existing_descriptions = existing_task_descriptions()
    drive_folder = drive_folder_for_city(city)

    print(f"City code: {city}")
    print(f"Earth Engine project: {project or '(account default)'}")
    print(f"AOI: {resolved_aoi_path}")
    print(f"Drive folder: {drive_folder}")
    print(f"Scale: {EXPORT_SCALE} m")
    print(f"Temporal: {TEMPORAL}")
    print(f"Date range: {start_date.isoformat()} to {end_date.isoformat()}")
    print(f"Cloud probability threshold: {CLOUD_PROBABILITY_THRESHOLD}")

    submitted_tasks: list[dict[str, str]] = []
    submitted_tasks.extend(
        submit_vegetation_exports(
            aoi=aoi,
            existing_descriptions=existing_descriptions,
            city=city,
            drive_folder=drive_folder,
            start_date=start_date,
            end_date=end_date,
            overwrite=overwrite,
        )
    )
    submitted_tasks.extend(
        submit_worldcover_export(
            aoi=aoi,
            existing_descriptions=existing_descriptions,
            city=city,
            drive_folder=drive_folder,
            overwrite=overwrite,
        )
    )

    write_manifest(
        city,
        resolved_aoi_path,
        drive_folder,
        submitted_tasks,
        start_date=start_date,
        end_date=end_date,
        project=project,
    )
    print(f"Submitted {len(submitted_tasks)} new EE task(s).")
    print(f"Manifest written to {manifest_path_for_city(city)}")
    print(f"After Drive export, place NDVI/EVI files under {DATA_DIR / 'ndvi_evi' / city}")
    print(f"After Drive export, place WorldCover files under {DATA_DIR / 'worldcover' / city}")


# -----------------------------
# Task status and cancellation
# -----------------------------


def manifest_descriptions(city: str) -> set[str]:
    """Load task descriptions from local manifest."""
    manifest_path = manifest_path_for_city(city)
    if not manifest_path.exists():
        return set()

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        task.get("description")
        for task in data.get("submitted_tasks", [])
        if task.get("description")
    }


def project_task_statuses(
    city: str | None = DEFAULT_CITY,
    project: str | None = None,
) -> list[dict[str, str]]:
    """Return task statuses associated with this project."""
    city = normalize_city(city)
    initialize_earth_engine(project=project)
    descriptions = manifest_descriptions(city)
    suffix = project_task_suffix(city)
    statuses: list[dict[str, str]] = []

    for task in ee.batch.Task.list():
        status = task.status()
        description = status.get("description", "")
        in_manifest = description in descriptions
        project_like = description.endswith(suffix)

        if descriptions and not in_manifest:
            continue
        if not descriptions and not project_like:
            continue

        statuses.append(
            {
                "description": description,
                "state": status.get("state", ""),
                "error_message": status.get("error_message", ""),
            }
        )

    return statuses


def print_task_status(
    city: str | None = DEFAULT_CITY,
    limit: int = 40,
    project: str | None = None,
) -> None:
    """Print compact GEE task status summary."""
    city = normalize_city(city)
    statuses = project_task_statuses(city, project=project)
    counts = Counter(status["state"] for status in statuses)

    print(f"City code: {city}")
    print(f"Matched tasks: {len(statuses)}")
    for state in ("READY", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"):
        print(f"{state}: {counts.get(state, 0)}")

    if not statuses:
        return

    print("\nRecent tasks:")
    for status in statuses[:limit]:
        line = f"{status['state']:10s} {status['description']}"
        if status["error_message"]:
            line += f" | {status['error_message']}"
        print(line)


def cancel_project_tasks(
    city: str | None = DEFAULT_CITY,
    confirm: bool = False,
    project: str | None = None,
) -> None:
    """Cancel READY/RUNNING project tasks."""
    if not confirm:
        raise RuntimeError("Cancellation requires --confirm-cancel")

    city = normalize_city(city)
    initialize_earth_engine(project=project)
    suffix = project_task_suffix(city)

    cancelled = 0
    for task in ee.batch.Task.list():
        status = task.status()
        description = status.get("description", "")
        state = status.get("state", "")
        if description.endswith(suffix) and state in {"READY", "RUNNING"}:
            task.cancel()
            cancelled += 1
            print(f"Cancelled: {description}")

    print(f"Cancelled {cancelled} task(s).")


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download GEE data for EcoRegion.")
    parser.add_argument(
        "action",
        choices=("submit", "status", "cancel"),
        nargs="?",
        default="submit",
    )
    parser.add_argument("--city", default=DEFAULT_CITY, help="Boundary city code, e.g. IM, GX, QH, XJ.")
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=START_DATE,
        help=f"Inclusive start date in YYYY-MM-DD format (default: {START_DATE}).",
    )
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        default=END_DATE,
        help=f"Inclusive end date in YYYY-MM-DD format (default: {END_DATE}).",
    )
    parser.add_argument(
        "--project",
        help="Google Cloud project ID used to initialize Earth Engine.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--watch", type=int, default=0)
    parser.add_argument("--confirm-cancel", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.action == "submit":
        submit_download_tasks(
            city=args.city,
            overwrite=args.overwrite,
            start_date=args.start_date,
            end_date=args.end_date,
            project=args.project,
        )
        return

    if args.action == "status":
        while True:
            print_task_status(city=args.city, project=args.project)
            if args.watch <= 0:
                return
            print(f"\nRefreshing in {args.watch} seconds...\n")
            time.sleep(args.watch)

    if args.action == "cancel":
        cancel_project_tasks(
            city=args.city,
            confirm=args.confirm_cancel,
            project=args.project,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
