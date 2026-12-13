"""Render the DEF report from completed evaluations."""

def _table(headers, rows):
    lines = [f"| {' | '.join(headers)} |", f"| {' | '.join(['---'] * len(headers))} |"]
    lines.extend(f"| {' | '.join(row)} |" for row in rows)
    return "\n".join(lines)


def _interval(row):
    return f"{row.enrichment:.3f} [{row.ci95_lower:.3f}, {row.ci95_upper:.3f}]"


def render_report(eco, external, provenance):
    estimates = external[external.kind == "estimate"].set_index(["reference", "method"])
    differences = external[external.kind == "paired_difference"].set_index(
        ["reference", "method", "comparison"]
    )
    seeds = [f"HVL-Net seed {seed}" for seed in (17, 29, 43)]
    references = ["historical_forest_grassland", "CATCD", "CATCD_CLCD_distance_gt20km"]
    baselines = ["DEF-Historical", "DEF-Annual-VC", "DEF-Annual-VC+Prior"]
    score_columns = ["EcoPACE", "R", "K", "M", "C", "P", "H"]
    scored = eco.set_index("method")
    counts = scored.iloc[0]
    scores = _table(
        ["方法", *score_columns, "覆盖 clean 域"],
        [[name, *(f"{row[key]:.4f}" for key in score_columns), f"{row.fraction_of_clean_test:.2%}"]
         for name, row in scored.iterrows()],
    )
    independent = _table(
        ["方法", "历史交错带富集", "CATCD 富集", "CATCD ρ", "CATCD 高尾−余域", "CLCD >20 km CATCD 富集"],
        [[name, _interval(estimates.loc[references[0], name]), _interval(estimates.loc["CATCD", name]),
          f"{estimates.loc['CATCD', name].spearman_rho:.3f}",
          f"{estimates.loc['CATCD', name].target_contrast_top_vs_outside:.3f}",
          _interval(estimates.loc[references[2], name])] for name in scored.index],
    )
    comparisons = _table(
        ["方法差值（前者−后者）", "历史交错带", "CATCD", "CLCD >20 km"],
        [[f"{method} − {baseline}", *(_interval(differences.loc[ref, method, baseline]) for ref in references)]
         for method, baseline in differences.loc[references[0]].index],
    )
    interpretations = []
    for name in baselines:
        higher = sum(scored.loc[seed, "EcoPACE"] > scored.loc[name, "EcoPACE"] for seed in seeds)
        paired_summary = []
        for reference, label in zip(references, ("历史交错带", "CATCD", "排除建设用地后 CATCD"), strict=True):
            pairs = [differences.loc[reference, seed, name] for seed in seeds]
            model_higher = sum(row.ci95_lower > 0 for row in pairs)
            baseline_higher = sum(row.ci95_upper < 0 for row in pairs)
            paired_summary.append(f"{label} {model_higher}/{baseline_higher}/{3 - model_higher - baseline_higher}")
        interpretations.append(
            f"- **{name}** 的 EcoPACE 为 {scored.loc[name, 'EcoPACE']:.4f}。HVL-Net 有 {higher}/3 个种子得分更高。"
            f"富集配对区间按支持 HVL-Net、支持 DEF、包含零统计种子数，依次为{'，'.join(paired_summary)}。"
        )
    annual = baselines[1]
    annual_diffs = differences.xs(annual, level="comparison")
    consistent = all(annual_diffs.loc[ref, seed].ci95_lower > 0 for ref in references for seed in seeds)
    higher_all = all(scored.loc[seed, "EcoPACE"] > scored.loc[annual, "EcoPACE"] for seed in seeds)
    if higher_all and consistent:
        advantage = "对同年双证据基线，三个种子均获得更高 EcoPACE，且三项外部富集的配对区间均支持 HVL-Net 优势。"
    elif higher_all:
        advantage = "对同年双证据基线，三个种子均获得更高 EcoPACE。外部富集结果未同时在所有参考和种子上支持优势。"
    elif consistent:
        advantage = "对同年双证据基线，三项外部富集的配对区间均支持 HVL-Net 优势。EcoPACE 排名在种子间未一致支持这一方向。"
    else:
        advantage = "对同年双证据基线，EcoPACE 与三项外部富集未共同支持 HVL-Net 的一致优势。"
    detail = ""
    if all(annual_diffs.loc["CATCD", seed].ci95_upper < 0 for seed in seeds):
        detail += "同年双证据 DEF 在 CATCD top-10% 富集上领先三个种子，三个配对区间均排除零。"
    if all(estimates.loc["CATCD", seed].spearman_rho > estimates.loc["CATCD", annual].spearman_rho
           for seed in seeds):
        detail += "HVL-Net 三个种子的 CATCD 全域 Spearman 点估计均更高，表明其全域排序与冠层梯度更一致。"
    if all(scored.loc[seed, metric] > scored.loc[annual, metric] for seed in seeds for metric in ("P", "H")):
        detail += "三个种子在 EcoPACE 的 P 和 H 分项也均更高。"
    prior_delta = scored.loc[baselines[2], "EcoPACE"] - scored.loc[annual, "EcoPACE"]
    prior_external = "、".join(_interval(differences.loc[ref, baselines[2], annual]) for ref in references)
    history_cache = provenance["historical_cache"]
    if "historical_archive_quantile_max_error" in provenance:
        history_cache = (
            "原连续 L4 TIFF 截断。按 canonical 构建流程从训练期观测重建，"
            "监督掩膜与存档逐像元一致，三个源的校准分位数最大绝对误差 "
            f"{provenance['historical_archive_quantile_max_error']:.3g}，"
            f"监督域内 L 均值绝对误差 {provenance['historical_archive_mean_error']:.3g}。"
            "原 TIFF 无法读取，因此无法验证连续像元的逐值相等。"
        )
    else:
        history_cache = (
            "复用 canonical L4 与历史 Evc。从 R 与冲突图反推 q_lag，"
            f"复原 L 的最大绝对误差 {provenance['historical_max_reconstruction_error']:.3g}。"
        )
    return f"""# 直接生态证据融合对照

## 实验结果

{advantage}

{detail}

{chr(10).join(interpretations)}

引入历史滞后先验后，EcoPACE 相对双证据变化 **{prior_delta:+.4f}**。历史交错带、CATCD 和排除建设用地后的 CATCD 配对富集变化依次为 {prior_external}，括号内为 95% 区间。

### EcoPACE

{scores}

R 为过程秩一致性，K 为高分尾部一致性，M 为分位单调性，C 为标准化过程对比度，P 为连续数值一致性，H 为空间形态质量。使用冻结权重 0.35、0.20、0.05、0.20、0.15、0.05。对三个种子的原始全 clean 域值见 CSV 中的 `frozen_*` 列。共同域为 {int(counts.common_test_pixels):,}/{int(counts.clean_test_pixels):,} 个原 clean 像元。

### 外部生态验证

{independent}

富集为高尾参考均值除以参考全域均值。历史参考为二值历史范围，CATCD 为连续冠层梯度。对比度为高尾与其余区域的平均冠层梯度之差。方括号为 100 km 空间块 Bootstrap 的 95% 百分位区间。高尾为各自域内 P90 及以上像元，阈值并列时实际面积可超过 10%，实际比例见 CSV。

{comparisons}

各参考使用所有六幅图在同一 EPSG:6933、1.5 km 格网上的公共支持。共同原生有效域先执行面积加权聚合，再保留有效覆盖至少 50% 的等面积网格。历史范围用像元中心栅格化，CATCD 沿用冠层百分比梯度及 P05–P95 映射，CLCD 2025 欧氏中心距离严格大于 20 km 的子域重新取 P90。三项外部参考的配对有效网格数依次为 {', '.join(f'{int(estimates.loc[ref, annual].valid_cells):,}' for ref in references)}。Bootstrap 固定每幅图原来的阈值与高尾掩膜，重采样 2,000 次。同参考的配对差使用相同空间块抽样。区间描述固定地图的空间不确定性，三个训练种子分别报告。配对区间按单项比较计算。

## 代码审查和实现

- `utils/ecotone_prior.py` 的 `build_vegetation_gradient_prior` 从训练期填补 NDVI/EVI 均值与月内标准差均值构造四项 Sobel 梯度。权重依次为 0.35、0.35、0.15、0.15。气候由 `build_climate_gradient_prior` 使用 `utils/hydrothermal.py` 的 NumPy 水热状态、Sobel 和 5×5 局部标准差，在 TerraClimate 原生网格上计算再重投影。滞后耦合由 `build_veg_climate_coupling_prior` 用训练期月气候态去季节化，测试滞后 0–3 月并要求至少 24 对。它使用敏感度梯度 0.70 和局部异质性 0.30，选择滞后时考虑配对支持、两指数一致性、相关支持和符号稳定性。
- `calibrate_process_evidence` 在训练期共同域去掉一像元边缘后应用 P02–P98 校准。`combine_gradient_ecotone_prior` 的 L 为 Σ(wqE)/Σ(wq)。其三源质量为 qv、qc、√(qv·qc)·q_lag。R 为有效权重覆盖率乘 exp(−2×源间冲突)，用于训练可靠性，连续响应保持共识均值。0.35 的可靠性阈值用于诊断置信核心。
- `datasets/ndvi_evi.py` 和 `datasets/climate.py` 加载已对齐的 Sentinel-2 与 TerraClimate 月序列。`train_boundary.py` 的 `_clean_valid_mask` 要求至少 50% 月份有原始植被观测，气候对齐后全部有效，并排除预声明非建设任务域外的像元。2024 年冻结和 2025 年测试使用同一评价定义。分析复用 seed 17、29、43 的 2025 冻结 GeoTIFF 和最终测试记录。
- 年度 `_build_clean_metric_targets` 用 `losses/consistency_losses.py` 的年度填补 NDVI/EVI 均值 Sobel 通道平均生成 Yv。Yc 用对齐气候窗的水分胁迫、水量平衡和热状态构建梯度与异质性。Yvc 用一阶差分之后的 0–3 月响应斜率，其理论配对上限 11、10、9、8。三个目标经 Gaussian 窗口合并后，在原 clean 域做 P02–P98。植被、气候和耦合代理只在评分阶段读取。两个已有缓存的气候代理存在数值差异，评分采用通过 seed 17 原域复算的缓存，EcoPACE 总分和六个分项最大绝对误差 {provenance['ecopace_frozen_seed17_replay_max_error']:.3g}。
- 历史外部验证沿用 `validate_historical_forest_grassland_enrichment.py` 的二值范围与富集计算。CATCD 沿用 `validate_external_process_structure_controls.py` 的连续参考和统计。CLCD 距离沿用 `analyze_clcd_distance_stratification_sensitivity.py`。原有 CLCD 与 WorldCover 项目均以建设用地边界和背景环进行负对照，WorldCover 也定义预声明任务域。独立参考只用于评分。

## 时间支持、缺测与解释

- **DEF-Historical** 使用 2018–2023 年 canonical L(u) 和原监督域。{history_cache} 归档植被填补程序可以跨数据年份取供体，现有历史栅格缺少逐像元供体年月。历史组因此表示项目既有多年先验及其预处理条件。在该组和 HVL-Net 间，年度信息与学习映射的贡献无法单独识别。
- **DEF-Annual-VC** 使用 2025 年相同月数据源，仅纳入 QA 确认的原始 Sentinel-2 观测构造 NDVI/EVI 均值和月内标准差均值。先按各梯度有效域 min–max，再对组内合成采用 P02–P98。植被最终校准范围为 {provenance['annual_vegetation_final_bounds']}。TerraClimate 标准化均值和标准差取自 2018–2023 年，气候分量、合成和回到植被网格后的 P02–P98 校准取自 2025 年无标签有效分布，回投影后的范围为 {provenance['annual_climate_final_bounds']}。这些步骤与评价代理及外部参考隔离。植被梯度需要 3×3 有效邻域，气候沿用 95% 原生观测支持和一格边缘缓冲。每个来源按观测质量加权并以有效权重之和归一化。无可用来源时输出 NoData。
- **DEF-Annual-VC+Prior** 添加 2018–2023 年的历史 Evc，质量采用 √(年度 qv·年度 qc)·历史 q_lag。在 2025 clean 域共有 {provenance['positive_prior_quality_in_test_pixels']:,} 个像元具备正的历史耦合有效权重。年度观测最多提供 12 对原值，且单年无法独立建立月气候态，因此没有运行 DEF-Annual-Full。
- 年度 DEF 直接复用了 NDVI/EVI 年度均值梯度和物理水热状态的统计思想，EcoPACE 的 R、K、M、C 会奖励与同源代理更一致的排序和空间梯度，P 也受三源代理均值和响应尺度影响。植被的 QA、离散度通道与空间算子实现，气候的原生网格、归一化位置与掩膜，以及耦合的时段和去季节化方法都有明确差异。DEF 全图一次构建，形态 H 按原函数的全图分支处理。HVL-Net 继续使用归档的窗间重叠不一致性标量，该标量对应各自原 clean 域。
- 同年双证据对照最接近检验学习映射的额外价值。两者共享 2025 数据源，HVL-Net 还接收填补序列和时序输入，因此比较同时涵盖时间表征与观测利用方式。VC+Prior 对照检验固定规则加入历史滞后信息后的效果。历史森林—草原参考是 1990–2020 年的土地覆盖衍生空间范围，CATCD 约束冠层结构子类型。二者都用于补足年度同源代理的比较，无法覆盖所有广义生态过渡类型。

## 复现

```powershell
conda activate ecoregion_py312
python -m pytest -q tests/smoke/test_direct_evidence.py
python scripts/run_direct_evidence_baselines.py --config configs/experiments/direct_evidence_baselines.yaml
```

`--stage generate` 和 `--stage evaluate` 可分开运行。GeoTIFF 保持原始 [0,1]、原生仿射网格和 NoData。比较图使用共同域和固定 [0,1] 色标。全区和局部各用自身窗口计算高尾阈值，阈值及 SHA-256 记录在 `direct_evidence_provenance.json`。
"""
