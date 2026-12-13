"""Vegetation temporal ecological encoder."""

__all__ = ["VegetationEncoder", "VEGETATION_FEATURE_ORDER"]


def __getattr__(name: str):
    if name == "VegetationEncoder":
        from .encoder import VegetationEncoder

        return VegetationEncoder
    if name == "VEGETATION_FEATURE_ORDER":
        from .encoder import VEGETATION_FEATURE_ORDER

        return VEGETATION_FEATURE_ORDER
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
