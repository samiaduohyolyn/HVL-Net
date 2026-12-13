"""Summarize registered M3 external validation across optimization seeds."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = tuple(
    PROJECT_ROOT
    / "artifacts"
    / "validation"
    / "external_process_structure"
    / f"M3_seed{seed}_IM2025_CATCD_CLCD"
    / "summary.json"
    for seed in (17, 29, 43)
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "validation"
    / "external_process_structure"
    / "M3_multiseed_IM2025_CATCD_CLCD"
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _seed_from_path(path: Path) -> int:
    for part in path.parts:
        if part.startswith("M3_seed"):
            return int(part.split("seed", 1)[1].split("_", 1)[0])
    raise ValueError(f"Cannot infer seed from {path}")


def _read_rows(paths: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        catcd = payload["clean_external_concordance"]["CATCD"]
        controls = payload["isolated_landcover_negative_controls"]
        clcd = controls["CLCD_built_boundary"]
        worldcover = controls["WorldCover_built_boundary"]
        rows.append(
            {
                "seed": _seed_from_path(path),
                "catcd_enrichment": catcd["target_enrichment"],
                "catcd_enrichment_ci95_lower": catcd["target_enrichment_ci95_lower"],
                "catcd_enrichment_ci95_upper": catcd["target_enrichment_ci95_upper"],
                "catcd_target_contrast": catcd["target_contrast_top_vs_outside"],
                "catcd_target_contrast_ci95_lower": catcd["target_contrast_ci95_lower"],
                "catcd_target_contrast_ci95_upper": catcd["target_contrast_ci95_upper"],
                "catcd_spearman_rho": catcd["spearman_rho"],
                "catcd_top10_threshold": catcd["probability_threshold"],
                "clcd_probability_contrast": clcd["probability_contrast_boundary_minus_background"],
                "clcd_probability_contrast_ci95_lower": clcd["probability_contrast_ci95_lower"],
                "clcd_probability_contrast_ci95_upper": clcd["probability_contrast_ci95_upper"],
                "clcd_enrichment": clcd["top_probability_enrichment"],
                "clcd_enrichment_ci95_lower": clcd["top_probability_enrichment_ci95_lower"],
                "clcd_enrichment_ci95_upper": clcd["top_probability_enrichment_ci95_upper"],
                "clcd_diagnostic": clcd["diagnostic"],
                "clcd_year": int(clcd["source_year"]),
                "worldcover_probability_contrast": worldcover["probability_contrast_boundary_minus_background"],
                "worldcover_probability_contrast_ci95_lower": worldcover["probability_contrast_ci95_lower"],
                "worldcover_probability_contrast_ci95_upper": worldcover["probability_contrast_ci95_upper"],
                "worldcover_enrichment": worldcover["top_probability_enrichment"],
                "worldcover_enrichment_ci95_lower": worldcover["top_probability_enrichment_ci95_lower"],
                "worldcover_enrichment_ci95_upper": worldcover["top_probability_enrichment_ci95_upper"],
                "worldcover_diagnostic": worldcover["diagnostic"],
                "source_summary": str(path.resolve()),
            }
        )
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


def _mean_sd(values: pd.Series) -> dict[str, float]:
    data = [float(value) for value in values]
    return {
        "mean": statistics.mean(data),
        "sample_sd": statistics.stdev(data) if len(data) > 1 else 0.0,
        "min": min(data),
        "max": max(data),
    }


def _aggregate(table: pd.DataFrame) -> dict[str, Any]:
    clcd_years = sorted({int(value) for value in table["clcd_year"]})
    return {
        "n_optimization_seeds": int(len(table)),
        "seeds": table["seed"].astype(int).tolist(),
        "catcd": {
            "target_enrichment": _mean_sd(table["catcd_enrichment"]),
            "target_contrast": _mean_sd(table["catcd_target_contrast"]),
            "spearman_rho": _mean_sd(table["catcd_spearman_rho"]),
            "all_spatial_ci_above_enrichment_null": bool(
                (table["catcd_enrichment_ci95_lower"] > 1.0).all()
            ),
            "all_spatial_ci_above_contrast_null": bool(
                (table["catcd_target_contrast_ci95_lower"] > 0.0).all()
            ),
        },
        "clcd_built_boundary_negative_control": {
            "source_years": clcd_years,
            "top_probability_enrichment": _mean_sd(table["clcd_enrichment"]),
            "probability_contrast": _mean_sd(table["clcd_probability_contrast"]),
            "shortcut_signal_seed_count": int(
                (table["clcd_diagnostic"] == "SHORTCUT_SIGNAL_DETECTED").sum()
            ),
        },
        "worldcover_built_boundary_negative_control": {
            "top_probability_enrichment": _mean_sd(table["worldcover_enrichment"]),
            "probability_contrast": _mean_sd(table["worldcover_probability_contrast"]),
            "shortcut_signal_seed_count": int(
                (table["worldcover_diagnostic"] == "SHORTCUT_SIGNAL_DETECTED").sum()
            ),
        },
        "interpretation": (
            "CATCD supplies independent continuous structural concordance. CLCD and "
            "WorldCover are isolated land-cover negative controls and never enter "
            "training, clean scoring, or model selection. A shortcut signal is an "
            "association warning, not causal proof of land-cover leakage."
        ),
    }


def _write_report(
    table: pd.DataFrame,
    aggregate: dict[str, Any],
    output_dir: Path,
) -> Path:
    catcd = aggregate["catcd"]
    clcd = aggregate["clcd_built_boundary_negative_control"]
    clcd_year_label = "/".join(str(value) for value in clcd["source_years"])
    worldcover = aggregate["worldcover_built_boundary_negative_control"]
    text = f"""# M3 多种子独立验证汇总（内蒙古全域）

## 结论

CATCD 2025 连续树冠覆盖结构梯度对 M3 提供了稳定的独立外部支持：三个优化种子的 top-10% 目标富集均显著高于 1，富集倍数为 {catcd['target_enrichment']['mean']:.3f} ± {catcd['target_enrichment']['sample_sd']:.3f}（种子间样本标准差），Spearman ρ 为 {catcd['spearman_rho']['mean']:.3f} ± {catcd['spearman_rho']['sample_sd']:.3f}。

与此同时，CLCD {clcd_year_label} 建设用地边界负对照在 {clcd['shortcut_signal_seed_count']}/3 个种子上触发 `SHORTCUT_SIGNAL_DETECTED`，top-10% 富集为 {clcd['top_probability_enrichment']['mean']:.3f} ± {clcd['top_probability_enrichment']['sample_sd']:.3f}。WorldCover 2021 在 {worldcover['shortcut_signal_seed_count']}/3 个种子上触发同一警报。因此当前结果应表述为“存在独立结构一致性证据，但伴随建设用地边界关联风险”，不宜表述为无条件通过外部验证。

## 统计口径

- 验证区域：内蒙古全域任务域；统一 EPSG:6933、1.5 km 分析网格。
- 优化种子：17、29、43；各种子分别使用 2,000 次、100 km 空间块 bootstrap。
- CATCD：clean 外部结构梯度一致性，仅验证树冠结构子类型，不作为训练标签或模型选择依据。
- CLCD/WorldCover：隔离的建设用地边界负对照，不进入 clean score、训练、阈值选择或正样本构造。
- bootstrap 区间描述种子内空间不确定性；三个优化种子不与空间块混合作为同一种重复单位，也未计算不恰当的合并显著性。

## 解释边界

CLCD 负对照为正说明模型高值与部分建设用地邻域共现，需要在论文中披露并继续做距离排除/城乡分层敏感性检查；它不能单独证明模型直接学习了土地覆盖，因为 M3 输入与 L4 正标签均不含土地覆盖。CATCD 梯度也可能响应普通林缘、人工林或扰动，因此它支持“结构一致性”，不等同于像元级生态过渡带真值精度。
"""
    path = output_dir / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    inputs = [Path(path) for path in args.inputs]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = _read_rows(inputs)
    table_path = output_dir / "tables" / "external_validation_multiseed_summary.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    aggregate = _aggregate(table)
    aggregate_path = output_dir / "summary.json"
    aggregate_path.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Keep statistical aggregation independent from rendering.  The canonical
    # CATCD/CLCD panels are generated by the retained Fig. S9/S10 modules in plot/.
    figure_paths: list[Path] = []
    report_path = _write_report(table, aggregate, output_dir)
    manifest = {
        "inputs": [str(path.resolve()) for path in inputs],
        "source_data": str(table_path.resolve()),
        "summary": str(aggregate_path.resolve()),
        "report": str(report_path.resolve()),
        "figures": [str(path.resolve()) for path in figure_paths],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
