"""Dummy-tensor boundary decoder smoke checks."""

from __future__ import annotations


def run_boundary_head_smoke_check(device: str = "cpu") -> None:
    """Run gradient-aware boundary-head smoke checks."""
    from models.decoder.boundary_head import run_boundary_head_smoke_test

    run_boundary_head_smoke_test(device=device)


def test_boundary_head_cpu() -> None:
    """Pytest-friendly CPU boundary-head smoke check."""
    run_boundary_head_smoke_check(device="cpu")
