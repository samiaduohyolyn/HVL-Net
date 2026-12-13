"""Python 3.8-only runner for the pinned author UNetMamba comparison.

The data preparation, weak-supervision loss, validation selection, final-test
freeze, probability export and profiling code is intentionally shared with the
other deep baselines.  This small entry point isolates the author model in its
required Python/PyTorch/CUDA environment without duplicating or drifting from
the registered comparison protocol.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

import semantic_segmentation_baselines as shared_runner


UNETMAMBA_METHOD = "unetmamba_full"
REQUIRED_PYTHON = (3, 8)


def require_python38(version_info: Optional[Sequence[int]] = None) -> None:
    """Fail before model construction unless the isolated Python 3.8 runtime is active."""
    version = sys.version_info if version_info is None else version_info
    actual = (int(version[0]), int(version[1]))
    if actual != REQUIRED_PYTHON:
        raise RuntimeError(
            "UNetMamba must run in the isolated Python 3.8 environment "
            "ecoregion_unetmamba_py38; got Python %d.%d." % actual
        )


def validate_unetmamba_args(args: argparse.Namespace) -> None:
    """Keep this entry point single-method so its environment cannot mix baselines."""
    if getattr(args, "mode", None) == "final-test":
        if not getattr(args, "frozen_evaluation", None):
            raise ValueError("--frozen-evaluation is required for UNetMamba final-test mode.")
        manifest = shared_runner.load_frozen_comparison_manifest(
            args.frozen_evaluation,
            expected_family="semantic_segmentation_baseline",
        )
        if str(manifest["method"]) != UNETMAMBA_METHOD:
            raise ValueError(
                "The isolated runner accepts only an UNetMamba frozen manifest; got %r."
                % (manifest["method"],)
            )
        return
    methods = tuple(str(method) for method in getattr(args, "methods", ()))
    if methods != (UNETMAMBA_METHOD,):
        raise ValueError(
            "The isolated runner accepts exactly --methods unetmamba_full; got %r. "
            "Run all other methods with semantic_segmentation_baselines.py." % (methods,)
        )


def dispatch(args: argparse.Namespace) -> None:
    """Execute one of the shared, protocol-identical UNetMamba data flows."""
    validate_unetmamba_args(args)
    if args.mode == "train-validate":
        shared_runner.run(args)
    elif args.mode == "final-test":
        shared_runner.run_final_test(args)
    elif args.mode == "profile":
        shared_runner.run_efficiency_profile(args)
    else:
        raise ValueError("Unsupported UNetMamba mode %r." % (args.mode,))


def main() -> None:
    args = shared_runner.parse_args()
    require_python38()
    dispatch(args)


if __name__ == "__main__":
    main()
