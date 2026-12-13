"""Climate temporal encoder."""

__all__ = ["ClimateEncoder", "CLIMATE_FEATURE_ORDER"]


def __getattr__(name: str):
    if name == "ClimateEncoder":
        from .encoder import ClimateEncoder

        return ClimateEncoder
    if name == "CLIMATE_FEATURE_ORDER":
        from .encoder import CLIMATE_FEATURE_ORDER

        return CLIMATE_FEATURE_ORDER
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
