"""Public package interface for model0 utilities."""

from typing import Any

__all__ = ["SpatialSplitter"]


def __getattr__(name: str) -> Any:
    if name == "SpatialSplitter":
        from .spatialSplit import SpatialSplitter

        return SpatialSplitter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
