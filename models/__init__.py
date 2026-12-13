"""Model package for EcoRegion ecological representation learning."""

__all__ = [
    "VegetationEncoder",
    "ClimateEncoder",
    "LandcoverEncoder",
]


def __getattr__(name: str):
    if name == "VegetationEncoder":
        from .encoders.vegetation.encoder import VegetationEncoder

        return VegetationEncoder
    if name == "ClimateEncoder":
        from .encoders.climate.encoder import ClimateEncoder

        return ClimateEncoder
    if name == "LandcoverEncoder":
        from .encoders.landcover.encoder import LandcoverEncoder

        return LandcoverEncoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
