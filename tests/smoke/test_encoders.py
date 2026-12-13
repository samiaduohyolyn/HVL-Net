"""Dummy-tensor encoder smoke checks."""

from __future__ import annotations


def run_encoder_smoke_check(device: str = "cpu") -> None:
    """Run the existing encoder smoke checks through the tests namespace."""
    from models.encoders.smoke_test import run_encoder_smoke_tests

    run_encoder_smoke_tests(device=device)


def test_encoders_cpu() -> None:
    """Pytest-friendly CPU encoder smoke check."""
    run_encoder_smoke_check(device="cpu")
