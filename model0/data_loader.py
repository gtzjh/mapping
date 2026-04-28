"""用于组装训练与测试数据集。

数据集组装阶段依次执行以下操作：
1. 按致敏名录拆分正负样本。
2. 可选地将正样本筛选为目标物种。
3. 可选地按物种最小记录数筛选正样本。
4. 按配置匹配负样本：可按正样本的 genus 分布匹配，或按负样本整体分层抽样。
5. 统一负样本 species 标签为 `negative`。
6. 合并正负样本并去重。
7. 可选地按物种抽样。
8. 输出描述性统计。

以上已被废弃

重来：
按年份筛选样本点
国家、大洲、或坐标系筛选样本点
按照致敏物种名录筛选正样本，
（可选）由用户指定只保留部分正样本，或由用户指定排除部分正样本
其余的作为负样本，且把 物种列 （比如species） 统一修改为 negative


为每个点都匹配对应的网格
按网格进行数据集划分：测试、训练、验证
要检查训练、验证和测试集中不同类别的数量分布
"""



from typing import Any, Literal

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


def split_by_allergen_list(
    data: pd.DataFrame,
    allergen_csv_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按致敏名录将数据拆分为正负样本。"""

    logger.info("开始执行: 按致敏名录拆分正负样本")
    allergen_df = pd.read_csv(allergen_csv_path, encoding='utf-8')
    if 'speciesKey' in allergen_df.columns:
        if 'speciesKey' not in data.columns:
            raise ValueError("输入数据中缺少 speciesKey 字段")

        allergen_species_keys = set(
            pd.to_numeric(allergen_df['speciesKey'], errors='coerce')
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if not allergen_species_keys:
            raise ValueError("致敏名录中的 speciesKey 为空，无法完成正负样本拆分")

        data_species_keys = pd.to_numeric(data['speciesKey'], errors='coerce')
        positive_mask = data_species_keys.isin(allergen_species_keys)
        logger.info("按 speciesKey 拆分正负样本，致敏名录键值数: %s", len(allergen_species_keys))
    else:
        raise ValueError("致敏名录中缺少 speciesKey 字段")

    positive_data = data[positive_mask].copy()
    negative_data = data[~positive_mask].copy()

    logger.info("拆分结果: 正样本 %s 条, 负样本 %s 条", len(positive_data), len(negative_data))
    return positive_data, negative_data


def filter_by_target_species(
    data: pd.DataFrame,
    target_species: str | list[str] | tuple[str, ...] | None,
) -> pd.DataFrame:
    """筛选目标物种，仅保留指定物种的记录。

    Args:
        data: 输入的 DataFrame，需包含 ``species`` 字段。
        target_species: 目标物种学名，可为单个字符串、字符串列表/元组，
            或 ``None``（不筛选，返回原数据）。

    Returns:
        pd.DataFrame: 仅保留目标物种记录后的 DataFrame。

    Raises:
        ValueError: 当 ``target_species`` 类型不合法时抛出。

    Example:
        >>> df = filter_by_target_species(df, "Betula pendula")
        >>> df = filter_by_target_species(df, ["Betula pendula", "Alnus glutinosa"])
    """
    if target_species is None:
        return data

    if isinstance(target_species, str):
        species_set = {target_species}
    elif isinstance(target_species, (list, tuple)):
        species_set = set(target_species)
    else:
        raise ValueError(
            f"target_species 必须为 str、list、tuple 或 None，"
            f"当前为 {type(target_species).__name__}"
        )

    logger.info("开始执行: 筛选目标物种 (%s 个)", len(species_set))

    if 'species' not in data.columns:
        logger.warning("数据中没有 species 字段，跳过目标物种筛选")
        return data

    before_count = len(data)
    result = data[data['species'].isin(species_set)].copy()
    after_count = len(result)
    removed_count = before_count - after_count

    logger.info(
        "目标物种筛选完成: 保留 %s 个物种，删除 %s 条记录，剩余 %s 条",
        data[data['species'].isin(species_set)]['species'].nunique(),
        removed_count,
        after_count,
    )

    return result


def filter_species_by_min_records(
    data: pd.DataFrame,
    min_records: int,
) -> pd.DataFrame:
    """按物种最小记录数筛选数据。

    统计每个 ``species`` 的记录数，剔除记录数少于 ``min_records`` 的整个物种。

    Args:
        data: 输入的 DataFrame。
        min_records: 每个物种允许保留的最小记录数。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        ValueError: 当 ``min_records`` 小于 1 时抛出。
    """
    logger.info("开始执行: 按物种最小记录数筛选")

    if min_records < 1:
        raise ValueError(f"min_records 必须为正整数，当前值: {min_records}")

    if 'species' not in data.columns:
        logger.warning("数据中没有 species 字段，跳过此筛选")
        return data

    species_counts = data.groupby('species', dropna=False).size().sort_values()
    removed_species_counts = species_counts[species_counts < min_records]

    if removed_species_counts.empty:
        logger.info(
            "按物种最小记录数筛选: 没有 species 的记录数少于 %s，保留全部 %s 条记录",
            min_records,
            len(data),
        )
        return data

    for species_name, count in removed_species_counts.items():
        display_name = '<NA>' if pd.isna(species_name) else str(species_name)
        logger.info(
            "剔除 species '%s': %s 条记录（少于阈值 %s）",
            display_name,
            int(count),
            min_records,
        )

    group_sizes = data.groupby('species', dropna=False)['species'].transform('size')
    result = data[group_sizes >= min_records].copy()

    logger.info(
        "按物种最小记录数筛选完成: 剔除 %s 个 species，共 %s 条记录，剩余 %s 条记录",
        len(removed_species_counts),
        int(removed_species_counts.sum()),
        len(result),
    )

    return result


def match_negative_samples_by_genus(
    negative_data: pd.DataFrame,
    genus_counts: dict[str, int]
) -> pd.DataFrame:
    """从负样本中按genus匹配记录。

    根据正样本的 genus 分布，从负样本中提取对应数量的记录。
    当某个 genus 的负样本总量多于目标数时，按 species 分组并在组内按
    coordinateUncertaintyInMeters 升序排序，再按各物种记录占比进行分层抽样
    （多退少补），直到提取指定数量的记录。最后输出该属匹配了多少条负样本记录。

    Args:
        negative_data: 负样本DataFrame。
        genus_counts: 正样本的{genus: count}字典。

    Returns:
        pd.DataFrame: 匹配后的负样本DataFrame。

    Raises:
        ValueError: 当negative_data缺少必要字段时抛出。

    Example:
        >>> genus_counts = {'Poa': 1000, 'Trifolium': 2000}
        >>> matched = match_negative_samples_by_genus(negative_df, genus_counts)
    """
    logger.info("开始执行: 按属匹配负样本")
    if 'genus' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 genus 字段")
    if 'species' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 species 字段")
    if 'coordinateUncertaintyInMeters' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 coordinateUncertaintyInMeters 字段")

    selected_samples = []

    def _allocate_quotas_by_species(
        species_counts: pd.Series,
        target_count: int,
    ) -> dict[str, int]:
        """按物种占比分配抽样配额（多退少补）。"""
        total_count = int(species_counts.sum())
        if target_count >= total_count:
            return {species: int(count) for species, count in species_counts.items()}

        exact_shares = species_counts * target_count / total_count
        quotas = np.floor(exact_shares).astype(int).to_dict()
        allocated = sum(quotas.values())
        remaining = target_count - allocated

        # 先按小数部分从大到小补配额；同分时优先原始记录数更多的物种。
        order = sorted(
            species_counts.index.tolist(),
            key=lambda species: (
                float(exact_shares[species] - quotas[species]),
                int(species_counts[species]),
            ),
            reverse=True,
        )

        while remaining > 0:
            updated = False
            for species in order:
                if quotas[species] < int(species_counts[species]):
                    quotas[species] += 1
                    remaining -= 1
                    updated = True
                    if remaining == 0:
                        break
            if not updated:
                break

        if remaining > 0:
            for species in species_counts.sort_values(ascending=False).index.tolist():
                if remaining == 0:
                    break
                available = int(species_counts[species]) - quotas[species]
                if available <= 0:
                    continue
                add_count = min(available, remaining)
                quotas[species] += add_count
                remaining -= add_count

        return quotas

    for genus, target_count in genus_counts.items():
        genus_negative = negative_data[negative_data['genus'] == genus].copy()

        if len(genus_negative) == 0:
            logger.info("genus '%s': 该属在负样本中没有记录，无法匹配负样本", genus)
            continue

        if len(genus_negative) <= target_count:
            selected_samples.append(genus_negative)
            matched_count = len(genus_negative)
            logger.info(
                "genus '%s': 该属负样本总数 (%s) 小于等于目标数 (%s)，全部保留，"
                "匹配了 %s 条负样本记录",
                genus,
                len(genus_negative),
                target_count,
                matched_count,
            )
            continue

        species_counts = genus_negative['species'].value_counts()
        quotas = _allocate_quotas_by_species(species_counts, target_count)

        sampled_species_frames = []
        for species_name, quota in quotas.items():
            if quota <= 0:
                continue
            species_group = genus_negative[genus_negative['species'] == species_name]
            selected_group = species_group.sort_values(
                by='coordinateUncertaintyInMeters',
                ascending=True,
            ).head(quota)
            sampled_species_frames.append(selected_group)

        if not sampled_species_frames:
            logger.info("genus '%s': 该属未抽取到负样本记录", genus)
            continue

        selected_df = pd.concat(sampled_species_frames, ignore_index=True)
        if len(selected_df) > target_count:
            selected_df = selected_df.sort_values(
                by='coordinateUncertaintyInMeters',
                ascending=True,
            ).head(target_count)

        matched_count = len(selected_df)
        logger.info(
            "genus '%s': 匹配了 %s 条负样本记录",
            genus,
            matched_count,
        )

        selected_samples.append(selected_df)

    if not selected_samples:
        logger.warning("没有匹配到任何负样本")
        return pd.DataFrame()

    result = pd.concat(selected_samples, ignore_index=True)
    return result


def match_negative(
    negative_data: pd.DataFrame,
    target_negative_count: int,
) -> pd.DataFrame:
    """按负样本 species 分层抽样，构造负样本集。"""
    logger.info(
        "开始执行: 按负样本 species 分层抽样，目标数量与正样本一致 (%s 条)",
        target_negative_count,
    )

    if 'species' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 species 字段")

    if len(negative_data) <= target_negative_count:
        logger.info(
            "负样本总数 (%s) 小于等于目标数 (%s)，全部保留",
            len(negative_data),
            target_negative_count,
        )
        return negative_data.copy()

    negative_species_counts = negative_data['species'].value_counts()
    total_negative_count = int(negative_species_counts.sum())
    species_quotas = np.ceil(
        negative_species_counts * target_negative_count / total_negative_count
    ).astype(int)
    sampled_negative_frames = [
        negative_data[negative_data['species'] == species_name].sample(
            n=quota,
            random_state=42,
        )
        for species_name, quota in species_quotas.items()
        if quota > 0
    ]

    matched_negative = (
        pd.concat(sampled_negative_frames, ignore_index=True)
        if sampled_negative_frames else pd.DataFrame()
    )

    logger.info(
        "负样本分层抽样完成: 从 %s 条候选记录中选出 %s 条",
        len(negative_data),
        len(matched_negative),
    )
    return matched_negative


def load(
    clean_df: pd.DataFrame,
    target_species: str | list[str] | tuple[str, ...] | None = None,
    min_species_records: int = 150,
    match_negative_by: Literal["genus", "all"] = "all",
) -> pd.DataFrame:
    """根据清洗后的全量数据组装最终实验数据集。

    Args:
        clean_df: 经过 ``clean_data`` 清洗后的全量 DataFrame。
        target_species: 目标物种学名，可为单个字符串、字符串列表/元组，
            或 ``None``（使用全部致敏物种）。
        min_species_records: 正样本中每个 species 允许保留的最小记录数，
            默认 ``150``。
        match_negative_by: 负样本匹配方式，``"genus"`` 表示按正样本 genus
            分布匹配，``"all"`` 表示按负样本整体 species 分层抽样，
            默认 ``"all"``。

    Returns:
        pd.DataFrame: 合并并处理后的最终数据集。
    """
    # 按致敏名录拆分正负样本。
    positive_data, negative_data = split_by_allergen_list(
        data=clean_df,
        allergen_csv_path='data/allergen_data_speciesKey.csv',
    )

    # 筛选目标物种
    positive_data = filter_by_target_species(positive_data, target_species)

    # 仅在正样本内执行最小记录数筛选，避免影响负样本池。
    positive_data = filter_species_by_min_records(
        positive_data,
        min_records=min_species_records,
    )

    if positive_data.empty:
        raise ValueError(
            "正样本在目标物种筛选和最小记录数过滤后为空，"
            f"无法继续组装数据集。target_species={target_species!r}, "
            f"min_species_records={min_species_records}"
        )

    if match_negative_by == "genus":
        if 'genus' not in positive_data.columns:
            raise ValueError("数据中缺少 genus 字段")

        genus_counts = positive_data['genus'].value_counts().to_dict()
        logger.info("正样本包含 %s 个属", len(genus_counts))
        for genus, count in sorted(genus_counts.items(), key=lambda x: -x[1]):
            logger.info("  %s: %s 条记录", genus, count)

        matched_negative = match_negative_samples_by_genus(
            negative_data,
            genus_counts,
        )
    elif match_negative_by == "all":
        matched_negative = match_negative(
            negative_data=negative_data,
            target_negative_count=len(positive_data),
        )
    else:
        raise ValueError(
            f"match_negative_by 必须为 'genus' 或 'all'，当前值: {match_negative_by!r}"
        )

    logger.info("开始执行: 统一设置负样本 species 标签")
    matched_negative = matched_negative.copy()
    matched_negative['species'] = 'negative'
    logger.info("已将 %s 条负样本的 species 设置为 'negative'", len(matched_negative))

    logger.info("开始执行: 合并正负样本数据")
    final_data = pd.concat([positive_data, matched_negative], ignore_index=True)
    logger.info("正负样本合并完成: 总计 %s 条记录", len(final_data))
    logger.info("  正样本: %s 条", len(positive_data))
    logger.info("  负样本: %s 条", len(matched_negative))

    # 以 species + 坐标去重，降低同点重复记录对训练的干扰。
    final_data = final_data.drop_duplicates(
        subset=["species", "latitude", "longitude"]
    )

    return final_data
