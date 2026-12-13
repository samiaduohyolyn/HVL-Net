# HVL-Net

HVL-Net (HydroVeg-LagNet) is a weakly supervised method for continuous ecological transition mapping from monthly Sentinel-2 vegetation observations and TerraClimate hydrothermal variables. Its output is a `[0, 1]` field of relative ecological transition response intensity.

| Manuscript component | Implementation |
| --- | --- |
| Continuous weak supervision from multisource ecological evidence (Section III-B) | [L4 prior](utils/ecotone_prior.py) |
| HVL-Net and Lagged Hydrothermal Process-Guided Fusion (Section III-C) | [Model](models/ecotone_pipeline.py), [LHPGF](models/fusion/physics_guided_alignment.py) |
| Reliability-weighted training (Section III-D) | [Loss](losses/boundary_losses.py), [stratified sampler](utils/stratified_sampler.py), [paper configuration](configs/experiments/main_ecotone_refined.yaml) |
| Ecological Process-Aligned Comprehensive Evaluation (Section IV-C) | [Full-map evaluator](train_boundary.py), [metric implementations](metrics/), [protocol](experiments/protocol.py) |

The canonical L4 target combines vegetation gradients, hydrothermal gradients, and lagged vegetation–climate coupling. Land cover is used to define the non-built analysis domain and for separate diagnostics. The training target and prediction network use vegetation and climate process evidence, and cropland is eligible within the analysis domain.

## Installation

Run commands from the repository root. Python 3.12 is used for HVL-Net and the main evaluation pipeline.

```bash
conda create -n ecoregion_py312 python=3.12 pip
conda activate ecoregion_py312
```

Install the PyTorch build that matches your device. The development environment used the CUDA 13.0 build.

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

For a CPU-only environment, install the CPU wheels.

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install -r requirements.txt
python run.py --stage fusion-check --device cpu
python -m pytest -q
```

The tests use synthetic data. Checks requiring separately fetched author source are skipped when that source is absent. Windows users with a long system temp path can add `--basetemp` with a short, dedicated test directory.

## Reproduce the Inner Mongolia experiment

Supply the area of interest, monthly vegetation and climate files, and the WorldCover domain input described in [Data preparation](docs/data.md). The commands below use random seed 17. Training uses 72 months from 2018–2023 and one multiyear target. Validation and final test each use 12 months, from 2024 and 2025 respectively.

```bash
python run.py --stage process --city IM
python run.py --stage build-ecotone-prior --city IM --ecotone-prior-variant L4
python train_boundary.py --mode train --experiment-protocol paper --city IM --config configs/experiments/main_ecotone_refined.yaml --ablation-group M3 --device cuda --seed 17 --output-dir artifacts/runs/process/M3/seed_17
python train_boundary.py --mode freeze-selection --experiment-protocol paper --city IM --config configs/experiments/main_ecotone_refined.yaml --ablation-group M3 --checkpoint artifacts/runs/process/M3/seed_17/checkpoints/best_full_map_selection.pt --output-dir artifacts/runs/process/M3/seed_17
python train_boundary.py --mode final-test --frozen-evaluation artifacts/runs/process/M3/seed_17/metrics/frozen_final_test.json --device cuda --output-dir artifacts/runs/process/M3/seed_17/final_test
```

The final-test directory contains the continuous GeoTIFF, NumPy array, PNG preview, and `metrics/final_test_result.json`. The score labeled **EcoPACE** in the manuscript is stored as `generalized_ecotone_clean_score`. Annual evaluation references are derived from the evaluation year's vegetation and climate observations. The fixed 0.30 operating point and upper quantiles are used in morphology evaluation. See [Reproduction guide](docs/reproduction.md) for the nine predictive baselines, DEF-Historical, ablations, robustness tests, external validation, and zero-shot transfer to XJ, GX, and QH.

## Citation

Jing Chen, Xusa Guo, Shengyi Yang, Weiping Ding, and Celimuge Wu. “HVL-Net: Weakly Supervised Continuous Ecotone Representation via Lagged Hydrothermal Vegetation Fusion.” [Citation metadata](CITATION.cff).
