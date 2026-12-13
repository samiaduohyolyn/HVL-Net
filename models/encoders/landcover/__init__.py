"""Landcover semantic-spatial encoder."""

__all__ = ["LandcoverEncoder"]


def __getattr__(name: str):
    if name == "LandcoverEncoder":
        from .encoder import LandcoverEncoder

        return LandcoverEncoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
