"""Build the 12 regional historical, CATCD and CLCD validation map figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plot.fig_regional_catcd_validation_maps import draw as draw_catcd
from plot.fig_regional_clcd_validation_maps import draw as draw_clcd
from plot.fig_regional_historical_probability_validation import draw as draw_historical
from plot.publication_figure_common import DEFAULT_OUTPUT_DIR
from plot.publication_utils import setup_publication_style
from plot.regional_validation_common import REGIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preview-dpi", type=int, default=300)
    parser.add_argument("--publication-dpi", type=int, default=600)
    parser.add_argument(
        "--regions",
        nargs="*",
        choices=[region for region, _, _ in REGIONS],
        help="Optional subset; omit to build all four registered regions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "source_data").mkdir(parents=True, exist_ok=True)
    setup_publication_style()

    selected = set(args.regions or [region for region, _, _ in REGIONS])
    records: list[dict[str, object]] = []
    for region, _, _ in REGIONS:
        if region not in selected:
            continue
        for builder in (draw_historical, draw_catcd, draw_clcd):
            record = builder(
                output_dir,
                args.preview_dpi,
                args.publication_dpi,
                region=region,
            )
            records.append(record)
            print(f"built {record['stem']}", flush=True)

    manifest_path = output_dir / "regional_validation_manifest.json"
    manifest_path.write_text(
        json.dumps({"records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"built": len(records), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
