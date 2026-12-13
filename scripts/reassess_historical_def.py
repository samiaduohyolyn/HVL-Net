"""Compare the existing historical DEF map and frozen M3 maps on their exact intersection."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.direct_evidence_report import _table
from scripts.run_direct_evidence_baselines import (
    DEF_FILES, SCORE_KEYS, ecopace_rows, external_rows, file_hash, frozen_inputs,
    read_json, support_masks, write_json, yaml,
)
from utils.direct_evidence import write_response


BASELINE = "DEF-Historical"
EXPECTED_PIXELS = 6_097_969
EXPECTED_MASK = "008d9bedae24ed2f3bfb723b1a57ac17d13e43d5beade5d2c88df145cac4a682"


def seed_summary(metric_values, scope):
    summary = []
    for metric, estimates in metric_values.items():
        baseline = float(estimates.loc[BASELINE])
        seeds = estimates.drop(index=BASELINE)
        if len(seeds) != 3:
            raise ValueError("Seed aggregation requires the three frozen maps.")
        summary.append({
            "scope": scope, "metric": metric, "DEF_Historical": baseline,
            "HVL_mean": float(seeds.mean()), "HVL_sample_sd": float(seeds.std(ddof=1)),
            "mean_minus_DEF": float((seeds - baseline).mean()),
            **{f"seed_{name.rsplit(' ', 1)[-1]}_minus_DEF": float(value - baseline)
               for name, value in seeds.items()},
        })
    return summary


def render_report(eco, summary, external, comparison, provenance):
    score_columns = list(SCORE_KEYS)
    score_table = _table(
        ["方法", *score_columns],
        [[name, *(f"{row[key]:.6f}" for key in score_columns)] for name, row in eco.iterrows()],
    )
    summary_table = _table(
        ["指标", "HVL-Net 均值", "样本标准差", "均值−DEF-Historical"],
        [[row.metric, f"{row.HVL_mean:.6f}", f"{row.HVL_sample_sd:.6f}", f"{row.mean_minus_DEF:+.6f}"]
         for row in summary.itertuples(index=False) if row.scope == "EcoPACE"],
    )
    before_table = _table(
        ["种子", "frozen_EcoPACE", "旧 EcoPACE", "旧−frozen", "新 EcoPACE", "新−旧", "旧 H", "新 H"],
        [[row.method, f"{row.frozen_EcoPACE:.6f}", f"{row.previous_common_EcoPACE:.6f}",
          f"{row.previous_common_minus_frozen:+.6f}", f"{row.common_map_only_EcoPACE:.6f}",
          f"{row.map_only_minus_previous_common:+.6f}", f"{row.previous_common_H:.6f}",
          f"{row.common_map_only_H:.6f}"] for row in comparison.itertuples(index=False)],
    )
    estimates = external[external.kind == "estimate"].set_index(["reference", "method"])
    deltas = external[external.kind == "paired_difference"].set_index(["reference", "method"])

    def interval(row):
        return f"{row.enrichment:.3f} [{row.ci95_lower:.3f}, {row.ci95_upper:.3f}]"

    ext_table = _table(
        ["方法", "历史交错带富集", "CATCD 富集", "CATCD ρ", "CATCD 高尾−其余域"],
        [[method, interval(estimates.loc["historical_forest_grassland", method]),
          interval(estimates.loc["CATCD", method]),
          f"{estimates.loc['CATCD', method].spearman_rho:.3f}",
          f"{estimates.loc['CATCD', method].target_contrast_top_vs_outside:.3f}"]
         for method in eco.index],
    )
    paired_table = _table(
        ["HVL-Net 种子", "历史交错带富集差", "CATCD 富集差"],
        [[seed, interval(deltas.loc["historical_forest_grassland", seed]),
          interval(deltas.loc["CATCD", seed])] for seed in eco.index if seed != BASELINE],
    )
    external_findings = []
    for reference, label in (("historical_forest_grassland", "历史交错带"), ("CATCD", "CATCD")):
        pairs = deltas.loc[reference]
        external_findings.append(
            f"{label}的配对富集区间有 {int((pairs.ci95_upper < 0).sum())}/3 个支持 DEF-Historical 更高，"
            f"{int((pairs.ci95_lower > 0).sum())}/3 个支持 HVL-Net 更高。"
        )
    count = provenance["common_test_pixels"]
    full = provenance["frozen_test_pixels"]
    aggregate = summary.loc[summary.metric.eq("EcoPACE")].iloc[0]
    per_method = eco.drop(index=BASELINE).EcoPACE
    n_higher = int((per_method > eco.loc[BASELINE, "EcoPACE"]).sum())
    return f"""# DEF-Historical 与 HVL-Net 的共同域重评价

HVL-Net 三种子的 EcoPACE 均值为 **{aggregate.HVL_mean:.6f} ± {aggregate.HVL_sample_sd:.6f}**（样本标准差）。相对 DEF-Historical 的均值差为 **{aggregate.mean_minus_DEF:+.6f}**，{n_higher}/3 个种子的点估计高于 DEF-Historical。全部结果来自现有连续图。

## 旧 EcoPACE 与 frozen_EcoPACE

- `frozen_EcoPACE` 直接读取各冻结结果中的 `generalized_ecotone_clean_score`。原 final-test 路径为 `train_boundary.run_final_test` → `_threshold_sweep_rows_from_maps` → `_add_model_selection_metrics` / `_add_clean_score_metrics`。原 clean 掩膜有 {full:,} 像元，H 含由滑窗重叠像元计算的窗间重叠项。
- 旧 `EcoPACE` 使用 `scripts/run_direct_evidence_baselines.py` 的 `ecopace_rows`，先调用 `_metrics_from_merged_maps`，再调用同一 `_add_clean_score_metrics`。旧表的六图交集与本次四图交集逐像元一致。旧表在共同域重算 R、K、M、C、P 和最终图形态，但对 HVL-Net 沿用了完整测试域归档的窗间重叠标量。旧表中三个 HVL-Net 的 H 恰与冻结 H 相同。其分数变化来自有效像元变化带来的排序、前 10% 集合、分位、对比和 Brier 参考变化。
- 两列使用相同的 2025 植被、气候和滞后响应代理。代理在 Gaussian 窗口合并后的原完整 clean 域由 `_normalize_clean_full_map_references` 按 P02–P98 校准。共同域仅索引已有校准值，所有最终概率保持原 [0,1] 值。原域三种子的总分和六分项均已复算，最大误差为 {provenance['frozen_replay_max_abs_error']:.3g}。

{before_table}

## 四幅图的共同域

DEF-Historical 的原生图有效像元为 {provenance['historical_valid_pixels']:,}。它与三个 HVL-Net GeoTIFF 的有效掩膜在同一 EPSG:4326 网格上逐像元求交，得到 {count:,} 个像元，占原完整 clean 域的 {count / full:.2%}。三种子的原 clean 掩膜逐像元一致。交集 GeoTIFF 中 1 表示共同域，0 表示域外，数组哈希随结果保存。

H 使用 `_morphology_quality` 已有的最终图分支。四幅图均使用共同掩膜上的固定 0.30 阈值、3%/6%/10% 面积阈值、8 邻接和原形态参数。最终图缺少窗间重叠逐像元数据，四幅图的 H 统一由最终图可计算项得到。原 `frozen_*` 指标连同其窗间项保留在 CSV，冻结文件维持原样。R、K、M、C、P、H 的总分权重仍为 0.35、0.20、0.05、0.20、0.15、0.05。

{score_table}

{summary_table}

三种子以等权汇总。标准差采用 n−1 分母。差值定义为 HVL-Net 减 DEF-Historical。种子间标准差与下文的空间块置信区间描述不同的变异来源。

## 外部参考

{''.join(external_findings)}

{ext_table}

{paired_table}

外部分析从同一原生像元交集出发，沿用 EPSG:6933 的 1.5 km 格网、面积加权重投影和至少 50% 的网格支持要求。历史交错带与 CATCD 各有 {int(estimates.loc['historical_forest_grassland', BASELINE].valid_cells):,} 和 {int(estimates.loc['CATCD', BASELINE].valid_cells):,} 个公共网格。各方法在同域分别取 P90 作为 top-10% 操作点。方括号为 2,000 次 100 km 空间块 Bootstrap 的 95% 百分位区间，配对富集差使用相同的空间块抽样。高尾对比为高响应区平均冠层梯度减去其余区域的平均梯度。

DEF-Historical 表示 2018–2023 年已生成的静态多年先验。HVL-Net 使用 2018–2023 年训练、2024 年冻结后对 2025 年观测作年度映射。1990–2020 年的历史森林—草原范围检验多年空间对应，2025 CATCD 检验独立的冠层结构一致性。两者都仅覆盖部分生态过渡类型。静态先验和年度预测的时间支持不同，本对照的排序同时反映时段和映射方法的差异。历史填补缓存缺少逐像元供体年份记录。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/direct_evidence_baselines.yaml")
    cli = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error(f"Run from the repository root: {ROOT}")
    config = yaml.safe_load(cli.config.read_text(encoding="utf-8"))
    source = Path(config["output_dir"])
    output = source / "historical_common_domain"
    model_paths, frozen, profile, valid = frozen_inputs(config)
    historical = source / DEF_FILES[BASELINE]
    provenance = read_json(source / "direct_evidence_provenance.json")
    if file_hash(historical) != provenance["response_sha256"][BASELINE]:
        raise ValueError("The historical response differs from the recorded DEF map.")
    paths = {BASELINE: historical, **model_paths}
    shared, counts = support_masks(paths, profile, valid)
    digest = hashlib.sha256(shared.tobytes()).hexdigest()
    if int(shared.sum()) != EXPECTED_PIXELS or digest != EXPECTED_MASK:
        raise ValueError("The four-way intersection differs from the fixed 2025 domain.")
    old_path = source / "direct_evidence_baselines.csv"
    old_hash = file_hash(old_path)
    old = pd.read_csv(old_path).set_index("method").loc[list(paths)]
    if not old.common_test_pixels.eq(EXPECTED_PIXELS).all():
        raise ValueError("The original DEF table reports a different common domain.")
    print(f"Fixed four-map intersection: {EXPECTED_PIXELS:,} pixels, SHA-256 {digest}", flush=True)
    output.mkdir(parents=True, exist_ok=True)

    scored, error = ecopace_rows(config, paths, frozen, profile, valid, shared, counts, map_only=True)
    eco = pd.DataFrame(scored).set_index("method")
    eco["morphology_scope"] = "final_map"
    comparison = []
    for name in frozen:
        before, after = old.loc[name], eco.loc[name]
        process_metrics = ["R", "K", "M", "C", "P"]
        np.testing.assert_allclose(
            after[process_metrics].astype(float), before[process_metrics].astype(float), atol=1e-6, rtol=0,
        )
        delta = after.EcoPACE - before.EcoPACE
        np.testing.assert_allclose(delta, 0.05 * (after.H - before.H), atol=1e-6, rtol=0)
        comparison.append({
            "method": name, "frozen_EcoPACE": after.frozen_EcoPACE,
            "previous_common_EcoPACE": before.EcoPACE, "previous_common_H": before.H,
            "previous_common_minus_frozen": before.EcoPACE - after.frozen_EcoPACE,
            "common_map_only_EcoPACE": after.EcoPACE, "common_map_only_H": after.H,
            "map_only_minus_previous_common": delta,
        })
    comparison = pd.DataFrame(comparison)
    eco.to_csv(output / "historical_common_ecopace.csv", encoding="utf-8-sig")
    comparison.to_csv(output / "historical_common_score_audit.csv", index=False, encoding="utf-8-sig")

    external = pd.DataFrame(external_rows(config, paths, profile, shared, include_distance_control=False))
    estimates = external[external.kind == "estimate"].set_index(["reference", "method"])
    catcd = estimates.loc["CATCD"]
    summaries = seed_summary(eco[list(SCORE_KEYS)], "EcoPACE") + seed_summary({
        "historical_enrichment": estimates.loc["historical_forest_grassland", "enrichment"],
        "catcd_enrichment": catcd.enrichment, "catcd_spearman_rho": catcd.spearman_rho,
        "catcd_high_minus_outside": catcd.target_contrast_top_vs_outside,
    }, "external")
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "historical_common_hvl_summary.csv", index=False, encoding="utf-8-sig")
    external.to_csv(output / "historical_common_external.csv", index=False, encoding="utf-8-sig")

    if file_hash(old_path) != old_hash:
        raise RuntimeError("The prior DEF results changed during re-evaluation.")
    frozen_inputs(config)
    write_response(output / "common_valid_test_mask.tif", shared.astype("float32"), profile)
    audit = {
        "common_test_pixels": EXPECTED_PIXELS, "mask_sha256_c_order_uint8": digest,
        "frozen_test_pixels": int(valid.sum()), "historical_valid_pixels": counts[BASELINE][0],
        "shape": list(shared.shape), "crs": str(profile["crs"]),
        "transform": list(profile["transform"])[:6],
        "input_prediction_sha256": {name: file_hash(path) for name, path in paths.items()},
        "previous_def_table_sha256": old_hash,
        "frozen_replay_max_abs_error": error, "morphology_scope": "final_map",
    }
    write_json(output / "historical_common_provenance.json", audit)
    (output / "historical_common_report.md").write_text(
        render_report(eco, summary, external, comparison, audit), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
