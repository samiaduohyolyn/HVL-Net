"""Post-hoc CLCD built-up distance and proximity-stratum sensitivity analysis.

The analysis asks whether the independent CATCD structural-gradient concordance
of M3 remains after progressively removing cells near CLCD built-up land, and
whether high model probabilities are concentrated in CLCD-defined urban
proximity strata.  CLCD is used only to define diagnostic masks.  It never
enters training, a positive target, ``generalized_ecotone_clean_score``, model
selection, or threshold tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from validate_external_process_structure_controls import (  # noqa: E402
    CLCD_BUILT,
    EQUAL_AREA_CRS,
    _block_inverse,
    _block_sum,
    _continuous_rows,
    _reproject_categories,
)


SEEDS = (17, 29, 43)
EXCLUSION_KM = (0.0, 3.0, 5.0, 10.0, 20.0)
STRATA = (
    ("urban_adjacent", "Urban-adjacent", 0.0, 3.0),
    ("peri_urban", "Peri-urban", 3.0, 10.0),
    ("rural_remote", "Rural-remote", 10.0, math.inf),
)
def _default_validation_raster(seed: int) -> Path:
    return (
        PROJECT_ROOT
        / "artifacts"
        / "validation"
        / "external_process_structure"
        / f"M3_seed{seed}_IM2025_CATCD_CLCD"
        / "rasters"
        / "external_validation_1500m.tif"
    )


DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "validation"
    / "external_process_structure"
    / "M3_multiseed_IM2025_CLCD_distance_sensitivity"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument(
        "--validation-rasters",
        nargs="+",
        type=Path,
        default=None,
        help="One existing external-validation raster per seed, in seed order.",
    )
    parser.add_argument(
        "--clcd",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "external_validation"
            / "CLCD2025"
            / "CLCD_2025_IM_500M.tif"
        ),
    )
    parser.add_argument("--clcd-year", type=int, default=2025)
    parser.add_argument("--exclusion-km", nargs="+", type=float, default=list(EXCLUSION_KM))
    parser.add_argument("--top-fraction", type=float, default=0.10)
    parser.add_argument("--block-km", type=float, default=100.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--max-rank-cells", type=int, default=500_000)
    parser.add_argument("--random-seed", type=int, default=20250915)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> list[Path]:
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")
    if not 0.0 < float(args.top_fraction) < 1.0:
        raise ValueError("top-fraction must lie in (0, 1).")
    if float(args.block_km) <= 0:
        raise ValueError("block-km must be positive.")
    if int(args.bootstrap_replicates) < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    if any(float(value) < 0 for value in args.exclusion_km):
        raise ValueError("Exclusion distances must be non-negative.")
    validation_rasters = (
        list(args.validation_rasters)
        if args.validation_rasters is not None
        else [_default_validation_raster(seed) for seed in args.seeds]
    )
    if len(validation_rasters) != len(args.seeds):
        raise ValueError("Provide exactly one validation raster per seed.")
    for path in [*validation_rasters, args.clcd]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return [Path(path) for path in validation_rasters]


def _band_index(source: rasterio.io.DatasetReader, description: str) -> int:
    descriptions = [item or "" for item in source.descriptions]
    matches = [index + 1 for index, item in enumerate(descriptions) if item == description]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {description!r} band in {source.name}; "
            f"descriptions={descriptions}."
        )
    return matches[0]


def _read_validation_raster(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as source:
        probability = source.read(_band_index(source, "model_probability")).astype(
            "float32"
        )
        target = source.read(
            _band_index(source, "CATCD_structure_gradient")
        ).astype("float32")
        nodata = source.nodata
        valid = np.isfinite(probability) & np.isfinite(target)
        if nodata is not None:
            valid &= (probability != float(nodata)) & (target != float(nodata))
        valid &= (probability >= 0.0) & (probability <= 1.0)
        return {
            "probability": probability,
            "target": target,
            "valid": valid,
            "transform": source.transform,
            "crs": source.crs,
            "shape": source.shape,
            "bounds": source.bounds,
            "nodata": nodata,
        }


def _same_grid(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return (
        first["crs"] == second["crs"]
        and first["shape"] == second["shape"]
        and first["transform"].almost_equals(second["transform"])
    )


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    table = pd.DataFrame(list(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def _bootstrap_stratum_prevalence(
    *,
    high_mask: np.ndarray,
    base_valid: np.ndarray,
    strata: dict[str, np.ndarray],
    transform: Any,
    block_km: float,
    replicates: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Bootstrap stratum/global top-probability prevalence ratios by blocks."""
    inverse, block_count = _block_inverse(base_valid, transform, block_km)
    if block_count < 2:
        raise RuntimeError("Prevalence bootstrap requires at least two blocks.")
    high_values = high_mask[base_valid].astype("float64")
    ones = np.ones_like(high_values)
    all_count = _block_sum(inverse, ones, block_count)
    all_high = _block_sum(inverse, high_values, block_count)
    per_stratum: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, mask in strata.items():
        membership = mask[base_valid].astype("float64")
        per_stratum[key] = (
            _block_sum(inverse, membership, block_count),
            _block_sum(inverse, membership * high_values, block_count),
        )
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, block_count, size=(int(replicates), block_count))

    def total(values: np.ndarray) -> np.ndarray:
        return values[sampled].sum(axis=1)

    all_prevalence = total(all_high) / np.maximum(total(all_count), 1.0)
    results: dict[str, dict[str, float]] = {}
    for key, (counts, highs) in per_stratum.items():
        sampled_count = total(counts)
        prevalence = total(highs) / np.maximum(sampled_count, 1.0)
        ratio = prevalence / np.maximum(all_prevalence, 1.0e-12)
        contrast = prevalence - all_prevalence
        valid = (
            (sampled_count > 0)
            & np.isfinite(ratio)
            & np.isfinite(contrast)
            & (all_prevalence > 0)
        )
        if int(valid.sum()) < max(100, int(replicates * 0.8)):
            raise RuntimeError(f"Too few effective bootstrap replicates for {key}.")
        ratio_ci = np.percentile(ratio[valid], (2.5, 97.5))
        contrast_ci = np.percentile(contrast[valid], (2.5, 97.5))
        results[key] = {
            "top10_prevalence_enrichment_ci95_lower": float(ratio_ci[0]),
            "top10_prevalence_enrichment_ci95_upper": float(ratio_ci[1]),
            "top10_prevalence_contrast_ci95_lower": float(contrast_ci[0]),
            "top10_prevalence_contrast_ci95_upper": float(contrast_ci[1]),
            "prevalence_bootstrap_effective_replicates": int(valid.sum()),
            "prevalence_bootstrap_spatial_blocks": int(block_count),
        }
    return results


def _analyze_seed(
    *,
    seed: int,
    raster: dict[str, Any],
    category_valid: np.ndarray,
    built: np.ndarray,
    distance_km: np.ndarray,
    exclusion_km: list[float],
    top_fraction: float,
    block_km: float,
    replicates: int,
    random_seed: int,
    max_rank_cells: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    probability = raster["probability"]
    target = raster["target"]
    base_valid = raster["valid"] & category_valid & ~built
    if int(base_valid.sum()) < 100:
        raise RuntimeError(f"Seed {seed}: fewer than 100 CLCD-valid non-built cells.")
    cell_area_km2 = abs(raster["transform"].a * raster["transform"].e) / 1.0e6
    distance_rows: list[dict[str, Any]] = []
    for index, radius in enumerate(sorted(set(exclusion_km))):
        retained = base_valid & (distance_km > float(radius))
        if int(retained.sum()) < 100:
            raise RuntimeError(
                f"Seed {seed}: fewer than 100 cells remain after {radius:g} km exclusion."
            )
        rows, _ = _continuous_rows(
            source_name="CATCD_treecover_structure_gradient",
            source_year=2025,
            probability=probability,
            target=target,
            valid_mask=retained,
            transform=raster["transform"],
            top_fractions=(float(top_fraction),),
            block_sizes=(float(block_km),),
            replicates=int(replicates),
            seed=int(random_seed) + int(seed) * 10_000 + index * 1_000,
            max_rank_cells=int(max_rank_cells),
        )
        row = rows[0]
        distance_rows.append(
            {
                "seed": int(seed),
                "exclusion_km": float(radius),
                "exclusion_rule": (
                    "retain CLCD-valid task-domain cells with Euclidean "
                    "center distance strictly greater than exclusion_km"
                ),
                "base_nonbuilt_cells": int(base_valid.sum()),
                "retained_cells": int(retained.sum()),
                "retained_area_km2": float(retained.sum() * cell_area_km2),
                "excluded_fraction_of_base": float(1.0 - retained.sum() / base_valid.sum()),
                "catcd_support": bool(
                    row["target_enrichment_ci95_lower"] > 1.0
                    and row["target_contrast_ci95_lower"] > 0.0
                ),
                **row,
            }
        )

    strata_masks = {
        key: base_valid
        & (distance_km > lower)
        & (distance_km <= upper if math.isfinite(upper) else np.ones_like(base_valid))
        for key, _label, lower, upper in STRATA
    }
    global_threshold = float(
        np.quantile(probability[base_valid], 1.0 - float(top_fraction))
    )
    global_high = base_valid & (probability >= global_threshold)
    global_prevalence = float(global_high.sum() / base_valid.sum())
    prevalence_bootstrap = _bootstrap_stratum_prevalence(
        high_mask=global_high,
        base_valid=base_valid,
        strata=strata_masks,
        transform=raster["transform"],
        block_km=block_km,
        replicates=replicates,
        seed=int(random_seed) + int(seed) * 10_000 + 90_000,
    )
    stratum_rows: list[dict[str, Any]] = []
    for order, (key, label, lower, upper) in enumerate(STRATA):
        mask = strata_masks[key]
        if int(mask.sum()) < 100:
            raise RuntimeError(f"Seed {seed}: {key} has fewer than 100 cells.")
        rows, _ = _continuous_rows(
            source_name="CATCD_treecover_structure_gradient",
            source_year=2025,
            probability=probability,
            target=target,
            valid_mask=mask,
            transform=raster["transform"],
            top_fractions=(float(top_fraction),),
            block_sizes=(float(block_km),),
            replicates=int(replicates),
            seed=int(random_seed) + int(seed) * 10_000 + 50_000 + order * 1_000,
            max_rank_cells=int(max_rank_cells),
        )
        row = rows[0]
        prevalence = float(global_high[mask].mean())
        stratum_rows.append(
            {
                "seed": int(seed),
                "stratum": key,
                "stratum_label": label,
                "stratum_order": int(order),
                "distance_lower_km_exclusive": float(lower),
                "distance_upper_km_inclusive": (
                    float(upper) if math.isfinite(upper) else "inf"
                ),
                "stratum_rule": (
                    "CLCD-derived proximity stratum; not an administrative "
                    "urban/rural classification"
                ),
                "cells": int(mask.sum()),
                "area_km2": float(mask.sum() * cell_area_km2),
                "mean_probability": float(probability[mask].mean()),
                "global_top10_threshold": global_threshold,
                "global_top10_prevalence": global_prevalence,
                "stratum_global_top10_prevalence": prevalence,
                "top10_prevalence_enrichment": float(
                    prevalence / max(global_prevalence, 1.0e-12)
                ),
                "top10_prevalence_contrast": float(prevalence - global_prevalence),
                "catcd_support": bool(
                    row["target_enrichment_ci95_lower"] > 1.0
                    and row["target_contrast_ci95_lower"] > 0.0
                ),
                **prevalence_bootstrap[key],
                **row,
            }
        )
    return distance_rows, stratum_rows


def _mean_sd(values: pd.Series) -> dict[str, float]:
    data = [float(value) for value in values]
    return {
        "mean": statistics.mean(data),
        "sample_sd": statistics.stdev(data) if len(data) > 1 else 0.0,
        "min": min(data),
        "max": max(data),
    }


def _aggregate(distance: pd.DataFrame, strata: pd.DataFrame) -> dict[str, Any]:
    distance_summary: list[dict[str, Any]] = []
    for radius, group in distance.groupby("exclusion_km", sort=True):
        distance_summary.append(
            {
                "exclusion_km": float(radius),
                "retained_cells": int(group["retained_cells"].iloc[0]),
                "retained_area_km2": float(group["retained_area_km2"].iloc[0]),
                "excluded_fraction_of_base": float(
                    group["excluded_fraction_of_base"].iloc[0]
                ),
                "target_enrichment": _mean_sd(group["target_enrichment"]),
                "target_contrast": _mean_sd(group["target_contrast_top_vs_outside"]),
                "spearman_rho": _mean_sd(group["spearman_rho"]),
                "all_seed_spatial_ci_support": bool(group["catcd_support"].all()),
            }
        )
    stratum_summary: list[dict[str, Any]] = []
    ordered = strata.sort_values(["stratum_order", "seed"])
    for key, group in ordered.groupby("stratum", sort=False):
        stratum_summary.append(
            {
                "stratum": key,
                "stratum_label": str(group["stratum_label"].iloc[0]),
                "cells": int(group["cells"].iloc[0]),
                "area_km2": float(group["area_km2"].iloc[0]),
                "target_enrichment": _mean_sd(group["target_enrichment"]),
                "target_contrast": _mean_sd(group["target_contrast_top_vs_outside"]),
                "spearman_rho": _mean_sd(group["spearman_rho"]),
                "top10_prevalence_enrichment": _mean_sd(
                    group["top10_prevalence_enrichment"]
                ),
                "mean_probability": _mean_sd(group["mean_probability"]),
                "all_seed_spatial_ci_support": bool(group["catcd_support"].all()),
            }
        )
    return {
        "n_optimization_seeds": int(distance["seed"].nunique()),
        "seeds": sorted(distance["seed"].astype(int).unique().tolist()),
        "distance_exclusion": distance_summary,
        "proximity_strata": stratum_summary,
        "all_distances_all_seeds_catcd_supported": bool(distance["catcd_support"].all()),
        "rural_remote_all_seeds_catcd_supported": bool(
            strata.loc[strata["stratum"] == "rural_remote", "catcd_support"].all()
        ),
        "urban_adjacent_top10_concentrated_all_seeds": bool(
            (
                strata.loc[
                    strata["stratum"] == "urban_adjacent",
                    "top10_prevalence_enrichment_ci95_lower",
                ]
                > 1.0
            ).all()
        ),
    }


def _write_distance_raster(
    path: Path,
    *,
    distance_km: np.ndarray,
    built: np.ndarray,
    category_valid: np.ndarray,
    reference: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nodata = -9999.0
    layers = np.stack(
        (
            np.where(category_valid, distance_km, nodata),
            np.where(category_valid, built.astype("float32"), nodata),
        )
    ).astype("float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=reference["shape"][0],
        width=reference["shape"][1],
        count=2,
        dtype="float32",
        crs=reference["crs"],
        transform=reference["transform"],
        nodata=nodata,
        compress="deflate",
        predictor=2,
    ) as destination:
        destination.write(layers)
        destination.set_band_description(1, "distance_to_CLCD_built_km")
        destination.set_band_description(2, "CLCD_built_mask")


def _write_report(
    *,
    output_dir: Path,
    summary: dict[str, Any],
    distance: pd.DataFrame,
    strata: pd.DataFrame,
    created_at: str,
    clcd_year: int,
) -> Path:
    farthest = max(item["exclusion_km"] for item in summary["distance_exclusion"])
    far = next(
        item for item in summary["distance_exclusion"] if item["exclusion_km"] == farthest
    )
    urban = next(
        item for item in summary["proximity_strata"] if item["stratum"] == "urban_adjacent"
    )
    rural = next(
        item for item in summary["proximity_strata"] if item["stratum"] == "rural_remote"
    )
    robust = summary["all_distances_all_seeds_catcd_supported"]
    rural_supported = summary["rural_remote_all_seeds_catcd_supported"]
    concentration = summary["urban_adjacent_top10_concentrated_all_seeds"]
    # The numerical robustness criterion can pass while the overall evidence
    # remains post-hoc, observational, and conditioned on overlapping masks.
    overall_confidence = "CAUTION"
    conclusion = (
        "CATCD 结构一致性在所有预声明排除距离和三个优化种子中均保持空间置信区间高于零假设"
        if robust
        else "至少一个排除距离或优化种子的 CATCD 结构一致性未保持空间置信区间高于零假设"
    )
    rural_text = (
        "且在 >10 km 的乡村远离层仍成立"
        if rural_supported
        else "但在 >10 km 的乡村远离层并非所有种子均成立"
    )
    concentration_text = (
        "城市邻近层的全域 top-10% 概率占比在三个种子中均高于全域基线"
        if concentration
        else "城市邻近层的全域 top-10% 概率占比并非三个种子均显著高于全域基线"
    )
    min_retained = int(distance.loc[distance["exclusion_km"] == farthest, "retained_cells"].min())
    text = f"""## Material Passport

- Origin Skill: academic-research-suite
- Origin Mode: validate
- Origin Date: {created_at}
- Verification Status: ANALYZED
- Version Label: clcd_distance_sensitivity_v1
- Overall Confidence: {overall_confidence}

# CLCD 建设用地距离排除与城市邻近度分层敏感性分析

## 结论

{conclusion}，{rural_text}。在排除 CLCD 建设用地及其 {farthest:g} km 邻域后，保留至少 {min_retained:,} 个 1.5-km 等面积网格；CATCD 梯度富集为 {far['target_enrichment']['mean']:.3f} ± {far['target_enrichment']['sample_sd']:.3f}（三个优化种子的均值 ± 样本标准差），Spearman ρ 为 {far['spearman_rho']['mean']:.3f} ± {far['spearman_rho']['sample_sd']:.3f}。

分层结果显示，乡村远离层的 CATCD 富集为 {rural['target_enrichment']['mean']:.3f} ± {rural['target_enrichment']['sample_sd']:.3f}；城市邻近层为 {urban['target_enrichment']['mean']:.3f} ± {urban['target_enrichment']['sample_sd']:.3f}。{concentration_text}：其 top-10% 概率占比相对全域为 {urban['top10_prevalence_enrichment']['mean']:.3f} ± {urban['top10_prevalence_enrichment']['sample_sd']:.3f} 倍。该浓集是需要披露的关联性诊断，不是土地覆盖泄漏的因果证明。

## 预声明分析口径

- 区域：内蒙古全域任务域；EPSG:6933、1.5 km 等面积网格。
- 优化种子：{', '.join(str(value) for value in summary['seeds'])}。
- 距离排除：{', '.join(f'{value:g}' for value in sorted(distance['exclusion_km'].unique()))} km；0 km 表示仅排除 CLCD {clcd_year} 建设用地像元。
- 城市邻近度分层：城市邻近 `(0, 3] km`、城郊过渡 `(3, 10] km`、乡村远离 `>10 km`。
- “城乡”仅指 CLCD 建设用地欧氏距离分层，不是行政城乡分类，也不删除农田类别。
- 每个种子、距离与分层分别使用 2,000 次、100 km 空间块 bootstrap；误差线为种子内空间 95% CI。
- 每个保留域或分层内重新定义概率 top 10%，用于 CATCD 富集；面板 d 则固定使用各自种子的全域 top-10% 阈值。

## 证据边界

- CATCD 是独立的连续树冠结构梯度代理，支持结构一致性而非像元级真值精度。
- CLCD 只定义后验诊断掩膜；不进入训练、L4 正标签、`generalized_ecotone_clean_score`、模型选择或主排序。
- 距离阈值为相关且嵌套的敏感性条件，不应被当作五个独立重复实验。
- CLCD 与模型预测均为 {clcd_year} 年数据；该同年对照消除了先前由跨年数据带来的时间错配。

## Figure contract

- Core conclusion: 检验 CATCD 结构一致性是否独立于 CLCD 建设用地邻近性，并定位高概率的城市邻近浓集。
- Archetype: quantitative grid。
- Panel a: 排除距离下的 CATCD 富集及空间 CI。
- Panel b: 排除距离下的 CATCD top-10% 绝对对比及空间 CI。
- Panel c: 三个城市邻近度层内的 CATCD 富集及空间 CI。
- Panel d: 各层对全域 top-10% 高概率的相对浓集及空间 CI。
- Backend/export: Python；7.16 × 5.15 in；SVG/PDF 可编辑矢量，PNG 300 dpi，TIFF 600 dpi。

## Fallacy scan

- Coverage: 11/11 checked.
- Simpson's paradox: 已通过城市邻近度分层显式检查；分层与全域方向均需同时报告。
- Ecological fallacy: CAUTION — 网格级富集不能证明每个像元都是真实生态过渡带。
- Berkson's paradox: CAUTION — CATCD 有效支持与任务域掩膜共同限定分析样本。
- Collider bias: N/A — 未拟合协变量调整的因果模型。
- Base-rate neglect: 已报告全域 top-10% 基线及各层相对占比。
- Regression to the mean: N/A — 无极端组前后测设计。
- Survivorship bias: CAUTION — 仅分析 CATCD、CLCD 和模型均有效的网格。
- Look-elsewhere effect: CAUTION — 五个阈值相关且未做多重比较校正；完整曲线全部报告。
- Garden of forking paths: CAUTION — 这是后验敏感性分析，不是前瞻性预注册实验。
- Correlation is not causation: CAUTION — 距离关联不能证明模型学习了 CLCD 类别。
- Reverse causality: N/A — 不提出方向性因果主张。

## Reproducibility

- 脚本、固定距离、固定分层、随机种子、空间块大小、bootstrap 次数与逐种子源数据均已序列化。
- 本报告为一次确定性分析运行，未进行独立复跑，因此 Verification Status 为 `ANALYZED` 而不是 `VERIFIED`。
"""
    path = output_dir / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    args = _parse_args()
    validation_paths = _validate_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rasters = [_read_validation_raster(path) for path in validation_paths]
    reference = rasters[0]
    if str(reference["crs"]) != EQUAL_AREA_CRS:
        raise ValueError(f"Expected {EQUAL_AREA_CRS}, found {reference['crs']}.")
    for path, raster in zip(validation_paths[1:], rasters[1:], strict=True):
        if not _same_grid(reference, raster):
            raise ValueError(f"Validation raster grid mismatch: {path}")
        shared = reference["valid"] & raster["valid"]
        if shared.any():
            maximum_target_difference = float(
                np.nanmax(np.abs(reference["target"][shared] - raster["target"][shared]))
            )
            if maximum_target_difference > 1.0e-6:
                raise ValueError(
                    "CATCD target differs among seed rasters; maximum difference="
                    f"{maximum_target_difference}."
                )

    categories, category_valid, clcd_metadata = _reproject_categories(
        Path(args.clcd), reference["transform"], reference["shape"]
    )
    built = category_valid & np.isin(categories, list(CLCD_BUILT))
    if not built.any():
        raise RuntimeError("No CLCD built-up cells remain on the analysis grid.")
    sampling = (abs(reference["transform"].e), abs(reference["transform"].a))
    distance_km = distance_transform_edt(~built, sampling=sampling).astype("float32") / 1000.0

    distance_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    for seed, raster in zip(args.seeds, rasters, strict=True):
        current_distance, current_strata = _analyze_seed(
            seed=int(seed),
            raster=raster,
            category_valid=category_valid,
            built=built,
            distance_km=distance_km,
            exclusion_km=[float(value) for value in args.exclusion_km],
            top_fraction=float(args.top_fraction),
            block_km=float(args.block_km),
            replicates=int(args.bootstrap_replicates),
            random_seed=int(args.random_seed),
            max_rank_cells=int(args.max_rank_cells),
        )
        distance_rows.extend(current_distance)
        stratum_rows.extend(current_strata)

    distance_table = pd.DataFrame(distance_rows).sort_values(["seed", "exclusion_km"])
    strata_table = pd.DataFrame(stratum_rows).sort_values(["seed", "stratum_order"])
    distance_path = output_dir / "tables" / "distance_exclusion_by_seed.csv"
    strata_path = output_dir / "tables" / "proximity_strata_by_seed.csv"
    _write_csv(distance_path, distance_table.to_dict(orient="records"))
    _write_csv(strata_path, strata_table.to_dict(orient="records"))

    aggregate = _aggregate(distance_table, strata_table)
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    summary = {
        "created_at": created_at,
        "verification_status": "ANALYZED",
        "overall_confidence": "CAUTION",
        "analysis_role": (
            "post-hoc CLCD diagnostic only; excluded from training, positive labels, "
            "generalized_ecotone_clean_score, threshold tuning, and model selection"
        ),
        "prediction_year": 2025,
        "clcd_year": int(args.clcd_year),
        "catcd_year": 2025,
        "analysis_grid": {
            "crs": str(reference["crs"]),
            "resolution_m": float(abs(reference["transform"].a)),
            "shape": list(reference["shape"]),
            "cell_area_km2": float(
                abs(reference["transform"].a * reference["transform"].e) / 1.0e6
            ),
            "clcd_valid_cells": int(category_valid.sum()),
            "clcd_built_cells": int(built.sum()),
        },
        "declared_settings": {
            "exclusion_km": sorted(set(float(value) for value in args.exclusion_km)),
            "proximity_strata": [
                {
                    "key": key,
                    "label": label,
                    "lower_km_exclusive": lower,
                    "upper_km_inclusive": upper if math.isfinite(upper) else "inf",
                }
                for key, label, lower, upper in STRATA
            ],
            "top_fraction": float(args.top_fraction),
            "spatial_block_km": float(args.block_km),
            "bootstrap_replicates": int(args.bootstrap_replicates),
            "random_seed": int(args.random_seed),
            "distance_metric": "Euclidean cell-center distance on EPSG:6933 grid",
        },
        "aggregate": aggregate,
        "source_inputs": {
            "validation_rasters": [str(path.resolve()) for path in validation_paths],
            "clcd": str(Path(args.clcd).resolve()),
            "clcd_reprojection": clcd_metadata,
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    distance_raster_path = output_dir / "rasters" / "clcd_built_distance_1500m.tif"
    _write_distance_raster(
        distance_raster_path,
        distance_km=distance_km,
        built=built,
        category_valid=category_valid,
        reference=reference,
    )
    # Rendering is separated from this diagnostic analysis.  The publication
    # panels are generated by plot/figS10_clcd_distance_sensitivity.py.
    figure_paths: list[Path] = []
    report_path = _write_report(
        output_dir=output_dir,
        summary=aggregate,
        distance=distance_table,
        strata=strata_table,
        created_at=created_at,
        clcd_year=int(args.clcd_year),
    )
    manifest = {
        "analysis_script": str(Path(__file__).resolve()),
        "summary": str(summary_path.resolve()),
        "report": str(report_path.resolve()),
        "source_data": [str(distance_path.resolve()), str(strata_path.resolve())],
        "diagnostic_raster": str(distance_raster_path.resolve()),
        "figures": [str(path.resolve()) for path in figure_paths],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"aggregate": aggregate, "manifest": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
