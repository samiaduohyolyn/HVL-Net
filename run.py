# -*- coding: utf-8 -*-
"""EcoRegion project entry point.

Pipeline structure:
1. download: submit GEE exports for Sentinel-2 NDVI/EVI and WorldCover.
2. process: clip TerraClimate to AOI and build ecological Sentinel-2
vegetation reconstruction rasters with semantic uncertainty bands.
3. encoders: run modality-specific encoder forward checks.
4. vegetation-check: audit processed vegetation QA and encoder confidence inputs.
5. vegetation-loader-check: validate Dataset/DataLoader vegetation patches.
6. climate-loader-check: validate TerraClimate Dataset/DataLoader patches.
7. landcover-loader-check: validate ESA WorldCover Dataset/DataLoader patches.
8. fusion-check: validate physics-guided vegetation-climate alignment.
9. landcover-fusion-check: validate static landcover prior fusion.
10. boundary-head-check: validate ecological boundary intensity decoder.
11. sliding-window-check: validate deterministic patch prediction merging.
12. loss-metrics-check: validate unlabeled boundary losses and metrics.
13. full-pipeline-check: validate one real multimodal batch end to end.
14. visualization-check: validate boundary debug-map visualization utilities.
15. geospatial-visualization-check: validate CRS-aware map export utilities.
16. build-ecotone-prior: build the canonical L4 ecological-transition weak-label prior.
17. build-landcover-diagnostic-prior: build the isolated LC-only L0 diagnostic.
18. visualize-ecotone-prior: visualize gradient-based ecotone prior layers.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EcoRegion project pipeline.")
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "download",
            "process",
            "status",
            "cancel",
            "encoders",
            "vegetation-check",
            "vegetation-loader-check",
            "climate-loader-check",
            "landcover-loader-check",
            "fusion-check",
            "landcover-fusion-check",
            "boundary-head-check",
            "sliding-window-check",
            "loss-metrics-check",
            "full-pipeline-check",
            "visualization-check",
            "geospatial-visualization-check",
            "build-ecotone-prior",
            "build-landcover-diagnostic-prior",
            "visualize-ecotone-prior",
        ),
        default="all",
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--city",
        default="IM",
        help="Boundary code in data/boundary, e.g. IM, GX, QH, XJ.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite local processed outputs or resubmit matching GEE tasks.",
    )
    parser.add_argument(
        "--watch",
        type=int,
        default=0,
        help="Refresh interval in seconds for --stage status.",
    )
    parser.add_argument(
        "--confirm-cancel",
        action="store_true",
        help="Required for --stage cancel.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device for --stage encoders, e.g. cpu or cuda.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for Dataset/DataLoader sanity stages.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=16,
        help="Spatial patch size for Dataset/DataLoader sanity stages.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker count for Dataset/DataLoader sanity stages.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=None,
        help="Chronological monthly year subset for vegetation/climate loader checks.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Sliding-window stride for --stage sliding-window-check.",
    )
    parser.add_argument(
        "--ecotone-positive-width-pixels",
        type=int,
        default=4,
        help="Positive soft belt radius in pixels around gradient-consensus ridges.",
    )
    parser.add_argument(
        "--ecotone-uncertain-width-pixels",
        type=int,
        default=10,
        help="Uncertain soft belt radius in pixels around gradient-consensus ridges.",
    )
    parser.add_argument(
        "--ecotone-min-component-pixels",
        type=int,
        default=128,
        help="Minimum gradient ridge connected component size in pixels.",
    )
    parser.add_argument(
        "--ecotone-prior-variant",
        type=str.upper,
        choices=("L4",),
        default="L4",
        help="Build the canonical three-evidence L4 process prior.",
    )
    parser.add_argument(
        "--ecotone-conflict-strength",
        type=float,
        default=2.0,
        help="Lambda in reliability = coverage * exp(-lambda * quality-weighted conflict).",
    )
    parser.add_argument(
        "--ecotone-lag-gradient-weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the discrete selected-lag Sobel term in coupling evidence; "
            "defaults to zero to avoid argmax-switch fragmentation."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.stage in ("all", "download"):
        from utils.download_data import submit_download_tasks

        submit_download_tasks(city=args.city, overwrite=args.overwrite)

    if args.stage in ("all", "process"):
        from utils.process_data import process_all

        process_all(
            overwrite=args.overwrite,
            city=args.city,
        )

    if args.stage == "status":
        from utils.download_data import print_task_status

        while True:
            print_task_status(city=args.city)
            if args.watch <= 0:
                break
            print(f"\nRefreshing in {args.watch} seconds...\n")
            time.sleep(args.watch)

    if args.stage == "cancel":
        from utils.download_data import cancel_project_tasks

        cancel_project_tasks(city=args.city, confirm=args.confirm_cancel)

    if args.stage == "encoders":
        from tests.smoke.test_encoders import run_encoder_smoke_check

        run_encoder_smoke_check(device=args.device)

    if args.stage == "vegetation-check":
        from models.encoders.vegetation.diagnostics import print_processed_vegetation_audit

        print_processed_vegetation_audit(city=args.city)

    if args.stage == "vegetation-loader-check":
        from datasets.ndvi_evi import run_vegetation_dataloader_sanity_test

        run_vegetation_dataloader_sanity_test(
            city=args.city,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            num_workers=args.num_workers,
            years=args.years,
        )

    if args.stage == "climate-loader-check":
        from datasets.climate import run_climate_dataloader_sanity_test

        run_climate_dataloader_sanity_test(
            city=args.city,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            num_workers=args.num_workers,
            years=args.years,
        )

    if args.stage == "landcover-loader-check":
        from datasets.landcover import run_landcover_dataloader_sanity_test

        run_landcover_dataloader_sanity_test(
            city=args.city,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            num_workers=args.num_workers,
        )

    if args.stage == "fusion-check":
        from tests.smoke.test_fusion import run_physics_fusion_smoke_check

        run_physics_fusion_smoke_check(device=args.device)

    if args.stage == "landcover-fusion-check":
        from tests.smoke.test_fusion import run_landcover_fusion_smoke_check

        run_landcover_fusion_smoke_check(device=args.device)

    if args.stage == "boundary-head-check":
        from tests.smoke.test_boundary_head import run_boundary_head_smoke_check

        run_boundary_head_smoke_check(device=args.device)

    if args.stage == "sliding-window-check":
        from utils.sliding_window import run_sliding_window_sanity_test

        stride = args.stride or max(args.patch_size // 2, 1)
        run_sliding_window_sanity_test(patch_size=args.patch_size, stride=stride)

    if args.stage == "loss-metrics-check":
        from tests.smoke.test_losses_metrics import run_losses_metrics_smoke_check

        run_losses_metrics_smoke_check(device=args.device)

    if args.stage == "full-pipeline-check":
        from tests.integration.test_full_pipeline_batch import run_full_pipeline_batch_check

        run_full_pipeline_batch_check(
            city=args.city,
            years=args.years,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            num_workers=args.num_workers,
            device=args.device,
        )

    if args.stage == "visualization-check":
        from plot.training_visualization import run_visualization_sanity_test

        run_visualization_sanity_test(device=args.device)

    if args.stage == "geospatial-visualization-check":
        from plot.geospatial_visualization import run_geospatial_visualization_sanity_test

        run_geospatial_visualization_sanity_test()

    if args.stage == "build-ecotone-prior":
        from utils.ecotone_prior import build_ecotone_prior_for_city

        build_ecotone_prior_for_city(
            city=args.city,
            overwrite=args.overwrite,
            prior_variant="L4",
            ecotone_positive_width_pixels=args.ecotone_positive_width_pixels,
            ecotone_uncertain_width_pixels=args.ecotone_uncertain_width_pixels,
            ecotone_min_component_pixels=args.ecotone_min_component_pixels,
            conflict_strength=args.ecotone_conflict_strength,
            lag_gradient_weight=args.ecotone_lag_gradient_weight,
        )

    if args.stage == "build-landcover-diagnostic-prior":
        from diagnostics.landcover.prior import build_landcover_diagnostic_prior_for_city

        build_landcover_diagnostic_prior_for_city(
            city=args.city,
            overwrite=args.overwrite,
        )

    if args.stage == "visualize-ecotone-prior":
        from plot.plot_ecotone_prior import visualize_ecotone_prior_for_city

        visualize_ecotone_prior_for_city(city=args.city)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
