from __future__ import annotations

import importlib

import pandas as pd
import pytest

sampler_module = importlib.import_module("model0.utils.sampler")
utils_module = importlib.import_module("model0.utils")
Sampler = sampler_module.Sampler


def test_utils_exports_sampler_only() -> None:
    assert utils_module.Sampler is Sampler
    assert not hasattr(utils_module, "StratifiedSampler")
    assert not hasattr(utils_module, "sample_records")
    for name in ("stratified_subsample", "drop_sparse_subsample", "sparse_by_group"):
        assert not hasattr(Sampler, name)


@pytest.mark.parametrize("random_state", [0, 42, "7"])
def test_sampler_keeps_dataset_and_normalizes_seed(random_state: int | str) -> None:
    dataset = pd.DataFrame({"species": ["oak"]})
    sampler = Sampler(dataset=dataset, random_state=random_state)

    assert sampler._dataset is dataset
    assert sampler._random_state == int(random_state)


def test_sampler_defaults_to_seed_42() -> None:
    assert Sampler(dataset=pd.DataFrame())._random_state == 42
