"""Public package interface for model0 utilities."""

from .sampler import sample_records

__all__ = ["sample_records", "train_test_spatialsplit"]


def __getattr__(name: str):
    if name == "train_test_spatialsplit":
        from .spatialSplit import train_test_spatialsplit

        return train_test_spatialsplit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
