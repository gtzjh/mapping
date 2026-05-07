"""Generic stratified sampling utilities for model0."""

from __future__ import annotations

import logging
from typing import Annotated

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


logger = logging.getLogger(__name__)


class _SampleRecordsConfig(BaseModel):
    """Input validation for stratified record sampling."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset: pd.DataFrame
    target_num: Annotated[int, Field(strict=True, ge=0)]
    stratified_col: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]
    random_state: int = 42

    @model_validator(mode="after")
    def _validate_stratified_column_exists(self) -> _SampleRecordsConfig:
        if self.stratified_col not in self.dataset.columns:
            raise ValueError(f"stratified_col not found in dataset: {self.stratified_col}")
        return self


def sample_records(
    dataset: pd.DataFrame,
    target_num: int,
    stratified_col: str,
    random_state: int = 42,
) -> pd.DataFrame:
    """Downsample records to at most ``target_num`` by ``stratified_col`` strata.

    Missing values in ``stratified_col`` are kept as a valid stratum.
    """
    config = _SampleRecordsConfig(
        dataset=dataset,
        target_num=target_num,
        stratified_col=stratified_col,
        random_state=random_state,
    )

    if config.dataset.empty or len(config.dataset) <= config.target_num:
        return config.dataset.copy()

    if config.target_num == 0:
        return config.dataset.iloc[0:0].copy()

    # factorize keeps missing stratification values as a stable sampleable stratum.
    stratum_codes, stratum_values = pd.factorize(
        config.dataset[config.stratified_col],
        sort=False,
        use_na_sentinel=False,
    )
    strata = pd.Series(stratum_codes, index=config.dataset.index)
    sampling_strategy = _allocate_stratified_sample_counts(
        stratum_counts=strata.value_counts(sort=False),
        target_count=config.target_num,
    )
    resample_mask = strata.isin(sampling_strategy)
    resample_records = config.dataset.loc[resample_mask]
    resample_strata = strata.loc[resample_mask]

    sampled_records = _sample_by_allocated_strata(
        records=resample_records,
        strata=resample_strata,
        sampling_strategy=sampling_strategy,
        random_state=config.random_state,
    )

    deleted_strata_count = len(stratum_values) - len(sampling_strategy)
    if deleted_strata_count:
        logger.warning(
            "Undersampling removed all records for "
            f"{deleted_strata_count} strata in {config.stratified_col!r}. "
            f"Original strata: {len(stratum_values)}, "
            f"kept strata: {len(sampling_strategy)}."
        )

    return sampled_records.sort_index()


def _sample_by_allocated_strata(
    records: pd.DataFrame,
    strata: pd.Series,
    sampling_strategy: dict[int, int],
    random_state: int,
) -> pd.DataFrame:
    """Sample records according to exact per-stratum target counts."""
    sampled_parts = [
        records.loc[strata == stratum].sample(n=target_count, random_state=random_state)
        for stratum, target_count in sampling_strategy.items()
    ]
    return pd.concat(sampled_parts)


def _allocate_stratified_sample_counts(
    stratum_counts: pd.Series,
    target_count: int,
) -> dict[int, int]:
    """Allocate exact downsample counts proportionally across strata."""
    # First assign the integer part of each proportional quota.
    total_count = int(stratum_counts.sum())
    raw_targets = stratum_counts * target_count / total_count
    allocated_counts = raw_targets.astype(int)
    remaining_count = target_count - int(allocated_counts.sum())

    # Give remaining slots to largest fractional remainders, then larger strata.
    if remaining_count:
        priority = pd.DataFrame(
            {
                "fraction": raw_targets - allocated_counts,
                "count": stratum_counts,
            }
        )
        priority = priority.loc[priority["fraction"] > 0]
        priority = priority.sort_values(
            by=["fraction", "count"],
            ascending=[False, False],
            kind="mergesort",
        )
        for stratum in priority.index[:remaining_count]:
            allocated_counts.loc[stratum] += 1

    return {
        int(stratum): int(count)
        for stratum, count in allocated_counts.items()
        if int(count) > 0
    }
