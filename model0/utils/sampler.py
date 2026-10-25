"""采样接口；分层下采样暂存于三引号中，当前停用。"""

from __future__ import annotations

import pandas as pd

__all__ = ["Sampler"]


class Sampler:
    """保存数据与随机种子，暂不提供采样方法。"""

    def __init__(self, dataset: pd.DataFrame, random_state: int = 42) -> None:
        self._dataset = dataset
        self._random_state = int(random_state)

    """
    def stratified_subsample(
        self, target_num: int, stratified_col: str
    ) -> pd.DataFrame:
        # 按类别比例下采样；缺失值单独成类，返回按索引排序的副本。
        import logging

        stratified_col = stratified_col.strip()
        if self._dataset.empty or len(self._dataset) <= target_num:
            return self._dataset.copy()
        if target_num == 0:
            return self._dataset.iloc[0:0].copy()

        codes, _ = pd.factorize(
            self._dataset[stratified_col], sort=False, use_na_sentinel=False
        )
        strata = pd.Series(codes, index=self._dataset.index)
        counts = strata.value_counts(sort=False)
        raw_targets = counts * target_num / len(self._dataset)
        allocated = raw_targets.astype(int)
        remaining = target_num - int(allocated.sum())

        # 剩余名额按小数余量、原类别数量排序分配，平局保持原顺序。
        if remaining:
            priority = pd.DataFrame(
                {"fraction": raw_targets - allocated, "count": counts}
            )
            priority = priority.loc[priority["fraction"] > 0].sort_values(
                ["fraction", "count"], ascending=False, kind="mergesort"
            )
            allocated.loc[priority.index[:remaining]] += 1

        strategy = allocated.loc[allocated > 0]
        if len(strategy) < len(counts):
            logging.getLogger(__name__).warning(
                "Undersampling removed all records for %s strata in %r. "
                "Original strata: %s, kept strata: %s.",
                len(counts) - len(strategy), stratified_col, len(counts), len(strategy),
            )

        return pd.concat(
            [
                self._dataset.loc[strata == stratum].sample(
                    n=int(count), random_state=self._random_state
                )
                for stratum, count in strategy.items()
            ]
        ).sort_index()
    """
