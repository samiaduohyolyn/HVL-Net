"""Run the fixed DEF experiment against the three frozen M3 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
import yaml

from utils.direct_evidence import build_responses, check_grid, check_unit, read_layer


DEF_FILES = {
    "DEF-Historical": "def_historical.tif",
    "DEF-Annual-VC": "def_annual_vc.tif",
    "DEF-Annual-VC+Prior": "def_annual_vc_prior.tif",
}
SCORE_KEYS = {
    "EcoPACE": "generalized_ecotone_clean_score",
    "R": "process_rank_score",
    "K": "process_topk_score",
    "M": "process_monotonicity_score",
    "C": "process_contrast_score",
    "P": "clean_probability_score",
    "H": "morphology_quality_score",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_inputs(config):
    if config["seeds"] != [17, 29, 43]:
        raise ValueError("All three frozen M3 seeds are required.")
    paths, metrics = {}, {}
    profile = valid = None
    for seed in config["seeds"]:
        name = f"HVL-Net seed {seed}"
        root = Path(config["frozen_run_root"]) / f"seed_{seed}"
        receipt = read_json(root / "metrics/final_test_receipt.json")
        result_path = root / "final_test/metrics/final_test_metrics.json"
        if (receipt["status"] != "complete" or receipt["years"] != [2025]
                or receipt["result_json_sha256"] != file_hash(result_path)):
            raise ValueError(f"Unverified frozen final-test result for seed {seed}")
        result = read_json(result_path)
        protocol, run = result["protocol"], result["run"]
        if (
            run["seed"] != seed or run["ablation_group"] != "M3" or run["city"] != config["city"]
            or protocol["train_years"] != config["train_years"]
            or protocol["validation_years"] != [2024] or protocol["test_years"] != [config["test_year"]]
            or protocol["target"] != "L4"
        ):
            raise ValueError(f"Frozen run does not match DEF's comparison protocol: {name}.")
        metrics[name] = result["metrics"]
        paths[name] = root / f"final_test/predictions/{config['city']}_2025_boundary_prob.tif"
        with rasterio.open(paths[name]) as source:
            if profile is None:
                profile = source.profile
            check_grid(source, profile)
            mask = source.read_masks(1) > 0
        if valid is None:
            valid = mask
        elif not np.array_equal(mask, valid):
            raise ValueError("Frozen HVL-Net seeds disagree on the clean test domain.")
        if valid.sum() != metrics[name]["clean_proxy_valid_pixel_count"]:
            raise ValueError(f"Raster valid mask differs from frozen protocol for {name}.")
    return paths, metrics, profile, valid


def support_masks(paths, profile, test_valid):
    counts = {}
    shared = test_valid.copy()
    for name, path in paths.items():
        with rasterio.open(path) as source:
            check_grid(source, profile)
            valid = source.read_masks(1) > 0
        counts[name] = (int(valid.sum()), int(np.count_nonzero(valid & test_valid)))
        shared &= valid
    if not shared.any():
        raise ValueError("The maps have no common 2025 support.")
    return shared, counts


def ecopace_rows(config, paths, frozen, profile, test_valid, shared, counts, *, map_only=False):
    from argparse import Namespace
    import torch
    from train_boundary import _add_clean_score_metrics, _metrics_from_merged_maps

    torch.set_num_threads(2)
    cache = Path(config["ecopace_reference_cache"])
    mirror = Path(config["ecopace_mirror_cache"])
    manifest = read_json(cache / "manifest.json")
    keys = ("clean_valid_mask", "veg_gradient_target", "climate_gradient_target",
            "veg_climate_coupling_target")
    for key in keys:
        layer = np.load(cache / manifest["files"][key], mmap_mode="c")[0]
        other = np.load(mirror / f"{key}.npy", mmap_mode="r")[0]
        if layer.shape != test_valid.shape or other.shape != layer.shape:
            raise ValueError(f"EcoPACE cache grid shape mismatch: {key}")
        if key == "clean_valid_mask" and (
            not np.array_equal(layer > 0.5, test_valid) or not np.array_equal(other > 0.5, test_valid)
        ):
            raise ValueError("EcoPACE cache domain differs from the frozen raster.")

    options = []
    for seed in config["seeds"]:
        path = Path(config["frozen_run_root"]) / f"seed_{seed}/final_test/resolved_config.yaml"
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        options.append({
            key: value for key, value in saved.items()
            if key.startswith("selection_") or key in {
                "boundary_threshold", "tolerance_radius", "topk_percent",
                "small_component_pixels", "spatial_connectivity",
            }
        })
    if any(current != options[0] for current in options[1:]):
        raise ValueError("The frozen seeds have different EcoPACE settings.")
    args = Namespace(**options[0])
    empty = torch.zeros((1, 1, *test_valid.shape), dtype=torch.bool)

    def score(values, valid, existing, targets):
        veg, climate, coupling = targets
        prediction = torch.from_numpy(np.nan_to_num(values, nan=0.0))[None, None]
        result = _metrics_from_merged_maps(
            prediction, empty, torch.from_numpy(valid)[None, None], veg,
            lc_diagnostic_mask=empty, veg_gradient_target=veg,
            climate_gradient_target=climate, veg_climate_coupling_target=coupling,
            threshold=args.boundary_threshold, tolerance=args.tolerance_radius,
            topk_percent=args.topk_percent, small_component_pixels=args.small_component_pixels,
            spatial_connectivity=args.spatial_connectivity,
        )
        if existing:
            result["crop_overlap_disagreement_mean"] = existing["crop_overlap_disagreement_mean"]
        return _add_clean_score_metrics(result, args)

    # This replay checks that the model-independent cache is also the exact
    # proxy set used by frozen M3, including original proxy-scale calibration.
    audit_name = "HVL-Net seed 17"
    existing = frozen[audit_name]
    print("Checking EcoPACE cache against frozen seed 17 on its original domain", flush=True)
    for cache_dir in (cache, mirror):
        targets = [
            torch.from_numpy(np.load(cache_dir / f"{key}.npy", mmap_mode="c")[0])[None, None]
            for key in keys[1:]
        ]
        replay = score(read_layer(paths[audit_name], profile), test_valid, existing, targets)
        error = max(abs(replay[key] - existing[key]) for key in SCORE_KEYS.values())
        print(f"Cached targets from {cache_dir.parents[1].name}: max error {error:.5g}", flush=True)
        if error <= 1e-5:
            break
    if error > 1e-5:
        raise ValueError(f"Frozen EcoPACE replay failed, maximum component error={error:g}")
    if map_only:
        for name, existing in frozen.items():
            if name == audit_name:
                continue
            print(f"Checking EcoPACE cache against {name} on its original domain", flush=True)
            replay = score(read_layer(paths[name], profile), test_valid, existing, targets)
            replay_error = max(abs(replay[key] - existing[key]) for key in SCORE_KEYS.values())
            if replay_error > 1e-5:
                raise ValueError(f"Frozen EcoPACE replay failed for {name}: {replay_error:g}")
            error = max(error, replay_error)
    print(f"Frozen EcoPACE replay agrees (maximum error {error:.3g})", flush=True)

    rows = []
    for name, path in paths.items():
        print(f"EcoPACE on common domain: {name}", flush=True)
        prediction = read_layer(path, profile)
        check_unit(prediction)
        archived_overlap = None if map_only else frozen.get(name)
        result = score(prediction, shared, archived_overlap, targets)
        row = {"method": name, **{label: result[key] for label, key in SCORE_KEYS.items()}}
        fixed, within = counts[name]
        row.update(
            valid_raster_pixels=fixed, valid_test_pixels=within,
            fraction_of_clean_test=within / int(test_valid.sum()),
            common_test_pixels=int(shared.sum()), clean_test_pixels=int(test_valid.sum()),
        )
        if name in frozen:
            row.update({f"frozen_{label}": frozen[name][key] for label, key in SCORE_KEYS.items()})
        rows.append(row)
    return rows, error


def paired_enrichment(target, valid, high_masks, transform, block_km, replicates, seed):
    """Use identical 100 km block draws for each map's fixed top-tail mask."""
    from scripts.validate_external_process_structure_controls import _block_inverse, _block_sum

    inverse, count = _block_inverse(valid, transform, block_km)
    values = target[valid].astype("float64")
    draws = np.random.default_rng(seed).integers(0, count, (replicates, count))

    def boot_sum(weights):
        return _block_sum(inverse, weights, count)[draws].sum(axis=1)

    background = boot_sum(values) / boot_sum(np.ones_like(values))
    result = {}
    for name, mask in high_masks.items():
        high = mask[valid]
        high_count = boot_sum(high)
        result[name] = np.divide(
            boot_sum(values * high), high_count * background,
            out=np.full(replicates, np.nan), where=(high_count > 0) & (background > 0),
        )
    return result


def external_rows(config, paths, profile, shared, *, include_distance_control=True):
    from rasterio.crs import CRS
    from scipy.ndimage import distance_transform_edt
    from scripts import validate_external_process_structure_controls as external
    from scripts import validate_historical_forest_grassland_enrichment as history

    spec = config["external"]
    fraction, block = spec["top_fraction"], spec["block_km"]
    replicates, seed = spec["replicates"], spec["random_seed"]
    minimum = spec["minimum_valid_support"]
    resolution = spec["resolution_m"]
    first_model = paths["HVL-Net seed 17"]
    transform, width, height, _ = external._equal_area_grid_from_raster(first_model, resolution)
    shape = (height, width)
    equal_area = {"width": width, "height": height, "transform": transform,
                  "crs": CRS.from_epsg(6933)}
    domain_path = Path(config["prior_dir"]) / f"non_built_task_domain_mask_{config['city']}.tif"
    native = shared & (read_layer(domain_path, profile) == 1)
    probabilities = {}
    for name, path in paths.items():
        probabilities[name], support = external._reproject_weighted(
            read_layer(path, profile), native, src_transform=profile["transform"],
            src_crs=profile["crs"], target_transform=transform, target_shape=shape,
        )
    aoi, _ = history._load_vector_union(Path(config["im_boundary"]))
    historical_range, _ = history._load_vector_union(Path(config["historical_range"]))
    inside = history._rasterize_mask(aoi, transform, width, height)
    historical = history._rasterize_mask(historical_range.intersection(aoi), transform, width, height)
    common = inside & (support >= minimum)

    try:
        with rasterio.open(config["catcd_cache"]) as source:
            catcd_band = source.descriptions.index("CATCD_structure_gradient") + 1
        catcd = read_layer(config["catcd_cache"], equal_area, catcd_band)
    except rasterio.errors.RasterioIOError:
        catcd, catcd_valid, _, _ = external._catcd_structure_score(
            Path(config["catcd"]), 1, 0, None, transform, shape, minimum,
        )
        catcd[~catcd_valid] = np.nan
    catcd_common = common & np.isfinite(catcd)
    subsets = {
        "historical_forest_grassland": (historical, common),
        "CATCD": (catcd, catcd_common),
    }
    if include_distance_control:
        try:
            clcd_distance = read_layer(config["clcd_distance_cache"], equal_area)
        except rasterio.errors.RasterioIOError:
            categories, valid, _ = external._reproject_categories(Path(config["clcd"]), transform, shape)
            built = valid & np.isin(categories, external.CLCD_BUILT)
            clcd_distance = distance_transform_edt(~built, sampling=resolution) / 1000
            clcd_distance[~valid] = np.nan
        far = catcd_common & (clcd_distance > spec["clcd_exclusion_km"])
        subsets["CATCD_CLCD_distance_gt20km"] = (catcd, far)
    rows = []
    for group, (target, valid) in subsets.items():
        print(f"External validation: {group}, {valid.sum():,} common cells", flush=True)
        high_masks = {}
        group_rows = {}
        for name, probability in probabilities.items():
            if group == "historical_forest_grassland":
                high, metrics = history._threshold_metrics(probability, target, valid, fraction)
                ci = history._bootstrap_metrics(
                    probability=probability, historical=target, valid_mask=valid,
                    high_mask=high, transform=transform, block_km=block, replicates=replicates, seed=seed,
                )
                enrichment, lower, upper = (metrics["enrichment_ratio"],
                                            ci["enrichment_ci95_lower"], ci["enrichment_ci95_upper"])
                extra = {"historical_prevalence": metrics["historical_prevalence"],
                         "historical_fraction_within_high": metrics["historical_fraction_within_high_probability"]}
                threshold = metrics["threshold"]
            else:
                result, masks = external._continuous_rows(
                    source_name=group, source_year=2025, probability=probability, target=target,
                    valid_mask=valid, transform=transform, top_fractions=(fraction,), block_sizes=(block,),
                    replicates=replicates, seed=seed - round(fraction * 10_000) - round(block * 10),
                    max_rank_cells=500_000,
                )
                metrics, high = result[0], masks[fraction]
                enrichment, lower, upper = (metrics["target_enrichment"],
                                            metrics["target_enrichment_ci95_lower"], metrics["target_enrichment_ci95_upper"])
                extra = {key: metrics[key] for key in (
                    "spearman_rho", "spearman_cells", "target_contrast_top_vs_outside",
                    "target_contrast_ci95_lower", "target_contrast_ci95_upper",
                )}
                threshold = metrics["probability_threshold"]
            high_masks[name] = high
            group_rows[name] = enrichment
            rows.append(dict(
                kind="estimate", reference=group, method=name, enrichment=enrichment,
                ci95_lower=lower, ci95_upper=upper, valid_cells=int(valid.sum()),
                top_fraction_requested=fraction, top_fraction_realized=metrics["top_fraction_realized"],
                threshold=threshold, block_km=block, replicates=replicates, **extra,
            ))
        draws = paired_enrichment(target, valid, high_masks, transform, block, replicates, seed)
        pairs = [
            (f"HVL-Net seed {model_seed}", baseline)
            for model_seed in config["seeds"] for baseline in DEF_FILES if baseline in paths
        ]
        if {"DEF-Annual-VC+Prior", "DEF-Annual-VC"} <= paths.keys():
            pairs.append(("DEF-Annual-VC+Prior", "DEF-Annual-VC"))
        for name, comparison in pairs:
            delta = draws[name] - draws[comparison]
            finite = np.isfinite(delta)
            lower, upper = np.percentile(delta[finite], (2.5, 97.5))
            rows.append(dict(
                kind="paired_difference", reference=group, method=name, comparison=comparison,
                enrichment=group_rows[name] - group_rows[comparison], ci95_lower=lower, ci95_upper=upper,
                valid_cells=int(valid.sum()), top_fraction_requested=fraction, block_km=block,
                replicates=int(finite.sum()),
            ))
    return rows


def draw_maps(output, paths, profile, shared, local_boundary):
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from rasterio.features import geometry_mask, geometry_window
    from rasterio.windows import bounds, transform as window_transform, Window
    from plot.plot_colormaps import HIGH_TAIL_COLOR, probability_colormap

    local = gpd.read_file(local_boundary).to_crs(profile["crs"])
    shapes = list(local.geometry)
    full_window = Window(0, 0, profile["width"], profile["height"])
    with rasterio.open(paths["HVL-Net seed 17"]) as source:
        local_window = geometry_window(source, shapes)
    plotted = list(DEF_FILES) + ["HVL-Net seed 17"]
    records = {}
    for filename, title, window in (
        ("direct_evidence_maps.png", "Inner Mongolia · 2025 test", full_window),
        ("direct_evidence_local.png", "Hulunbuer · 2025 test", local_window),
    ):
        rows, cols = window.toslices()
        valid = shared[rows, cols].copy()
        if window == local_window:
            valid &= geometry_mask(
                shapes, out_shape=valid.shape, transform=window_transform(window, profile["transform"]),
                invert=True,
            )
        west, south, east, north = bounds(window, profile["transform"])
        extent = (west, east, south, north)
        aspect = 1 / np.cos(np.radians((south + north) / 2))
        step = max(1, int(np.ceil(max(valid.shape) / 1800)))
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.3), layout="constrained")
        fig.suptitle(title, fontsize=15)
        for axis, name in zip(axes.flat, plotted, strict=True):
            with rasterio.open(paths[name]) as source:
                values = source.read(1, window=window, masked=True).filled(np.nan)
            values[~valid] = np.nan
            threshold = float(np.quantile(values[valid], 0.90))
            high = valid & (values >= threshold)
            image = axis.imshow(
                values[::step, ::step], vmin=0, vmax=1, cmap=probability_colormap("white"),
                extent=extent, aspect=aspect, interpolation="nearest",
            )
            axis.imshow(
                np.ma.masked_equal(high[::step, ::step].astype("uint8"), 0),
                vmin=0, vmax=1, cmap=ListedColormap([HIGH_TAIL_COLOR]), alpha=0.42,
                extent=extent, aspect=aspect, interpolation="nearest",
            )
            axis.set_title(name, fontsize=10)
            axis.set_xlabel("Longitude (°E)", fontsize=8)
            axis.set_ylabel("Latitude (°N)", fontsize=8)
            axis.tick_params(labelsize=7)
            records.setdefault(filename, {})[name] = {
                "threshold": threshold, "realized_fraction": float(high.sum() / valid.sum())
            }
        bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.58, pad=0.035, aspect=40)
        bar.set_label("Continuous ecological transition-zone response")
        fig.legend(handles=[Patch(facecolor=HIGH_TAIL_COLOR, alpha=0.42,
                                  label="Within-map top 10% on displayed region")],
                   loc="outside lower center", frameon=False, fontsize=8)
        fig.savefig(output / filename, dpi=260, facecolor="white")
        plt.close(fig)
    return records


def write_report(output, eco, external, generation):
    from scripts.direct_evidence_report import render_report
    (output / "direct_evidence_report.md").write_text(
        render_report(eco, external, generation), encoding="utf-8",
    )


def evaluate(config, output, paths, frozen, profile, test_valid, generation):
    import pandas as pd

    shared, counts = support_masks(paths, profile, test_valid)
    scores, error = ecopace_rows(config, paths, frozen, profile, test_valid, shared, counts)
    eco = pd.DataFrame(scores)
    eco.to_csv(output / "direct_evidence_baselines.csv", index=False, encoding="utf-8-sig")
    external = pd.DataFrame(external_rows(config, paths, profile, shared))
    external.to_csv(output / "direct_evidence_external.csv", index=False, encoding="utf-8-sig")
    generation["ecopace_frozen_seed17_replay_max_error"] = error
    generation["map_top10"] = draw_maps(output, paths, profile, shared, config["local_boundary"])
    write_json(output / "direct_evidence_provenance.json", generation)
    write_report(output, eco, external, generation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/direct_evidence_baselines.yaml")
    parser.add_argument("--stage", choices=("all", "generate", "evaluate"), default="all")
    cli = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error(f"Run from the repository root: {ROOT}")
    config = yaml.safe_load(cli.config.read_text(encoding="utf-8"))
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    predictions, frozen, profile, test_valid = frozen_inputs(config)
    paths = {name: output / filename for name, filename in DEF_FILES.items()}
    metadata = output / "direct_evidence_provenance.json"
    if cli.stage in ("all", "generate"):
        generation = build_responses(config, profile, test_valid, paths)
        generation.update(
            config_sha256=file_hash(cli.config),
            response_sha256={name: file_hash(path) for name, path in paths.items()},
        )
        write_json(metadata, generation)
    if cli.stage in ("all", "evaluate"):
        generation = read_json(metadata)
        if generation["config_sha256"] != file_hash(cli.config) or any(
            generation["response_sha256"][name] != file_hash(path) for name, path in paths.items()
        ):
            raise ValueError("DEF response bundle does not match the fixed configuration.")
        evaluate(config, output, {**paths, **predictions}, frozen, profile, test_valid, generation)


if __name__ == "__main__":
    main()
