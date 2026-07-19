"""model0 通用采样工具。"""

from __future__ import annotations

from decimal import Decimal
import logging
from numbers import Real
from typing import cast

import pandas as pd


logger = logging.getLogger(__name__)

__all__ = ["Sampler"]


def _validate_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("dataset must be a pandas.DataFrame")
    return dataset


def _validate_random_state(random_state: int) -> int:
    try:
        converted_random_state = int(random_state)
    except TypeError as error:
        raise TypeError("random_state must be convertible to an integer") from error
    except (ValueError, OverflowError) as error:
        raise ValueError("random_state must be convertible to an integer") from error

    if (
        isinstance(random_state, (Real, Decimal))
        and random_state != converted_random_state
    ):
        raise ValueError("random_state must be an integer")

    return converted_random_state


def _validate_nonnegative_integer(value: int, parameter_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{parameter_name} must be an integer")
    if value < 0:
        raise ValueError(f"{parameter_name} must be greater than or equal to 0")
    return value


def _validate_positive_integer(value: int, parameter_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{parameter_name} must be an integer")
    if value < 1:
        raise ValueError(f"{parameter_name} must be greater than or equal to 1")
    return value


def _validate_column_name(
    dataset: pd.DataFrame,
    column_name: str,
    parameter_name: str,
) -> str:
    if not isinstance(column_name, str):
        raise TypeError(f"{parameter_name} must be a string")
    normalized_name = column_name.strip()
    if not normalized_name:
        raise ValueError(f"{parameter_name} must be a non-empty string")
    if normalized_name not in dataset.columns:
        raise ValueError(f"{parameter_name} not found in dataset: {normalized_name}")
    return normalized_name


def _validate_unique_index(dataset: pd.DataFrame) -> None:
    if not dataset.index.is_unique:
        raise ValueError("dataset index must be unique for sparse_by_group")


class Sampler:
    """对数据框执行下采样。

    这个类在构造阶段绑定输入数据和随机种子，随后由具体方法接收需要使用
    的分层列并执行采样策略。分层列中的缺失值会被视为一个有效类别，而
    不是自动丢弃。

    参数:
        dataset: 待处理的数据框。
        random_state: 传给 ``pandas.DataFrame.sample`` 的随机种子，
            默认值为 ``42``。必须可转换为整数；无效类型会抛出
            ``TypeError``，无效数值会抛出 ``ValueError``。

    示例:
        >>> import pandas as pd
        >>> records = pd.DataFrame({
        ...     "species": ["oak", "oak", "oak", "oak", "pine", "pine"],
        ...     "value": [0, 1, 2, 3, 4, 5],
        ... })
        >>> sampler = Sampler(records, random_state=0)
        >>> sampled = sampler.stratified_subsample(
        ...     target_num=3,
        ...     stratified_col="species",
        ... )
        >>> len(sampled)
        3
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        random_state: int = 42,
    ) -> None:
        self._dataset = _validate_dataset(dataset)
        self._random_state = _validate_random_state(random_state)

    def stratified_subsample(
        self, target_num: int, stratified_col: str
    ) -> pd.DataFrame:
        """按指定分层列，将记录下采样到最多 ``target_num`` 行。

        该方法会尽量保持各类别在原始数据中的比例。若某些类别因为目标数量
        太小而无法获得任何样本，会记录 warning。分层列中的缺失值会作为
        一个有效类别参与采样。

        参数:
            target_num: 目标记录数。必须是严格整数且大于等于 ``0``。
                当值为 ``0`` 时，返回列结构相同的空数据框。
            stratified_col: 用来定义分层类别的列名。必须是非空字符串，
                且存在于 ``dataset.columns``。

        返回:
            下采样后的数据框副本，按原始索引排序。

        异常:
            TypeError: 当参数类型不合法时抛出。
            ValueError: 当数量范围、列名或列存在性不满足要求时抛出。

        示例:
            >>> import pandas as pd
            >>> records = pd.DataFrame({
            ...     "species": ["oak", "oak", "oak", "oak", "pine", "pine"],
            ...     "value": [0, 1, 2, 3, 4, 5],
            ... })
            >>> sampler = Sampler(records, random_state=0)
            >>> sampled = sampler.stratified_subsample(
            ...     target_num=3,
            ...     stratified_col="species",
            ... )
            >>> sampled["species"].value_counts().sort_index().to_dict()
            {'oak': 2, 'pine': 1}
        """
        target_num = _validate_nonnegative_integer(target_num, "target_num")
        stratified_col = _validate_column_name(
            self._dataset,
            stratified_col,
            "stratified_col",
        )

        # 已经小于目标数量的数据无需抽样。
        if self._dataset.empty or len(self._dataset) <= target_num:
            return self._dataset.copy()

        if target_num == 0:
            return self._dataset.iloc[0:0].copy()

        # 按分层比例分配每个类别的精确抽样数量。
        strata, stratum_values = self._factorize_strata(stratified_col)
        sampling_strategy = self._allocate_stratified_sample_counts(
            stratum_counts=strata.value_counts(sort=False),
            target_count=target_num,
        )
        resample_mask = strata.isin(sampling_strategy)
        resample_records = self._dataset.loc[resample_mask]
        resample_strata = strata.loc[resample_mask]

        sampled_records = self._sample_by_allocated_strata(
            records=resample_records,
            strata=resample_strata,
            sampling_strategy=sampling_strategy,
        )

        # 目标数量过小时，提示被整体删除的稀疏类别数量。
        deleted_strata_count = len(stratum_values) - len(sampling_strategy)
        if deleted_strata_count:
            logger.warning(
                "Undersampling removed all records for "
                f"{deleted_strata_count} strata in {stratified_col!r}. "
                f"Original strata: {len(stratum_values)}, "
                f"kept strata: {len(sampling_strategy)}."
            )

        return sampled_records.sort_index()

    def drop_sparse_subsample(
        self, min_records: int, stratified_col: str
    ) -> pd.DataFrame:
        """删除记录数少于 ``min_records`` 的分层类别。

        该方法先统计指定分层列中每个类别的记录数，再删除记录数
        小于阈值的类别。缺失值会作为一个有效类别统计；如果缺失值类别的
        记录数达到阈值，也会被保留。

        参数:
            min_records: 保留类别所需的最少记录数。必须是严格正整数。
            stratified_col: 用来定义分层类别的列名。必须是非空字符串，
                且存在于 ``dataset.columns``。

        返回:
            过滤后的数据框副本，按原始索引排序。

        异常:
            TypeError: 当参数类型不合法时抛出。
            ValueError: 当数量范围、列名或列存在性不满足要求时抛出。

        示例:
            >>> import pandas as pd
            >>> records = pd.DataFrame({
            ...     "species": ["oak", "oak", "pine", None, None],
            ...     "value": [0, 1, 2, 3, 4],
            ... })
            >>> sampler = Sampler(records)
            >>> filtered = sampler.drop_sparse_subsample(
            ...     min_records=2,
            ...     stratified_col="species",
            ... )
            >>> result = (
            ...     len(filtered),
            ...     int(filtered["species"].eq("oak").sum()),
            ...     int(filtered["species"].isna().sum()),
            ... )
            >>> result
            (4, 2, 2)
        """
        min_records = _validate_positive_integer(min_records, "min_records")
        stratified_col = _validate_column_name(
            self._dataset,
            stratified_col,
            "stratified_col",
        )

        strata, _ = self._factorize_strata(stratified_col)
        kept_strata = (
            strata.value_counts(sort=False)
            .loc[lambda counts: counts >= min_records]
            .index
        )
        return self._dataset.loc[strata.isin(kept_strata)].copy().sort_index()

    def sparse_by_group(self, keep_records: int, group_id_col: str) -> pd.DataFrame:
        """按固定分组限制每组最多保留 ``keep_records`` 条记录。

        该方法直接在完整数据框上按 ``group_id_col`` 分组。记录数小于或
        等于 ``keep_records`` 的组会完整保留；记录数更大的组会无放回
        随机抽取 ``keep_records`` 条记录。缺失分组值会作为一个有效组。

        参数:
            keep_records: 每个组最多保留的记录数。必须是严格正整数。
            group_id_col: 用来定义固定分组的列名。

        返回:
            重采样后的数据框副本，按原始索引排序。

        异常:
            TypeError: 当参数类型不合法时抛出。
            ValueError: 当数量范围、列名、列存在性或数据索引不满足要求时抛出。
        """
        keep_records = _validate_positive_integer(keep_records, "keep_records")
        group_id_col = _validate_column_name(
            self._dataset,
            group_id_col,
            "group_id_col",
        )
        _validate_unique_index(self._dataset)

        # 空数据框没有可抽样分组，直接保留列结构返回副本。
        if self._dataset.empty:
            return self._dataset.copy()

        # 只对超过阈值的组抽样，小组完整保留。
        sampled_parts = [
            group.sample(n=keep_records, random_state=self._random_state)
            if len(group) > keep_records
            else group
            for _, group in self._dataset.groupby(
                group_id_col,
                dropna=False,
                sort=False,
            )
        ]
        return pd.concat(sampled_parts).sort_index().copy()

    def _factorize_strata(self, stratified_col: str) -> tuple[pd.Series, pd.Index]:
        """返回稳定的类别编码，并将缺失值保留为有效类别。"""
        stratum_codes, stratum_values = pd.factorize(
            self._dataset[stratified_col],
            sort=False,
            use_na_sentinel=False,
        )
        return pd.Series(stratum_codes, index=self._dataset.index), stratum_values

    def _sample_by_allocated_strata(
        self,
        records: pd.DataFrame,
        strata: pd.Series,
        sampling_strategy: dict[int, int],
    ) -> pd.DataFrame:
        """按每个类别已分配的目标数量抽取记录。"""
        sampled_parts = [
            records.loc[strata == stratum].sample(
                n=target_count,
                random_state=self._random_state,
            )
            for stratum, target_count in sampling_strategy.items()
        ]
        return pd.concat(sampled_parts)

    @staticmethod
    def _allocate_stratified_sample_counts(
        stratum_counts: pd.Series,
        target_count: int,
    ) -> dict[int, int]:
        """按类别比例分配精确的下采样记录数。"""
        # 先给每个类别分配比例配额的整数部分。
        total_count = int(stratum_counts.sum())
        raw_targets = stratum_counts * target_count / total_count
        allocated_counts = raw_targets.astype(int)
        remaining_count = target_count - int(allocated_counts.sum())

        # 剩余名额优先给小数余量更大、原始记录数更多的类别。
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
            cast(int, stratum): int(count)
            for stratum, count in allocated_counts.items()
            if int(count) > 0
        }
