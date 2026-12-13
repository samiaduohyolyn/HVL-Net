"""Shared experiment protocols, efficiency profiles, and result artifacts."""

from .protocol import PAPER_PROTOCOL, PaperExperimentProtocol, validate_deep_training_budget

__all__ = ["PAPER_PROTOCOL", "PaperExperimentProtocol", "validate_deep_training_budget"]
