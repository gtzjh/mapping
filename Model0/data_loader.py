"""GSE数据集加载、清洗和统计分析模块。

该模块提供函数用于处理 GloBI Species Event (GSE) 数据，支持以下操作：
- 按坐标不确定性筛选
- 按年份筛选
- 删除波段列中有空值的记录
- 按物种记录数阈值筛选
- 描述性统计和物种×年份交叉分析
- 筛选物种
"""

from typing import Any
import pandas as pd


def filter_by_coordinate_uncertainty(
    data: pd.DataFrame,
    max_uncertainty: float = 10.0
) -> pd.DataFrame:
    """按坐标不确定性筛选记录。

    保留坐标不确定性在 0 到 max_uncertainty 米之间的记录。

    Args:
        data: 输入的 DataFrame。
        max_uncertainty: 最大允许的坐标不确定性（米），默认10米。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        ValueError: 当 max_uncertainty 为负数时抛出。

    Example:
        >>> df = filter_by_coordinate_uncertainty(df, max_uncertainty=15.0)
    """
    if max_uncertainty < 0:
        raise ValueError(
            f"max_uncertainty 必须为非负数，当前值: {max_uncertainty}"
        )

    if 'coordinateUncertaintyInMeters' not in data.columns:
        print("数据中没有 coordinateUncertaintyInMeters 字段，跳过此筛选")
        return data

    before_count = len(data)

    result = data[
        data['coordinateUncertaintyInMeters'].notna()
        & (data['coordinateUncertaintyInMeters'] >= 0.0)
        & (data['coordinateUncertaintyInMeters'] <= max_uncertainty)
    ].copy()

    after_count = len(result)
    removed_count = before_count - after_count

    print(
        f"筛选坐标不确定性 0 ≤ uncertainty ≤ {max_uncertainty}m: "
        f"删除 {removed_count} 条，剩余 {after_count} 条"
    )

    return result


def filter_by_year(
    data: pd.DataFrame,
    year_range: tuple[int, int] = (2017, 2024)
) -> pd.DataFrame:
    """按年份筛选记录。

    保留指定年份范围内的记录。

    Args:
        data: 输入的 DataFrame。
        year_range: 年份范围元组 (min_year, max_year)，默认 (2017, 2024)。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        ValueError: 当 min_year > max_year 时抛出。

    Example:
        >>> df = filter_by_year(df, year_range=(2018, 2023))
    """
    min_year, max_year = year_range

    if min_year > max_year:
        raise ValueError(
            f"min_year ({min_year}) 不能大于 max_year ({max_year})"
        )

    if 'year' not in data.columns:
        print("数据中没有 year 字段，跳过此筛选")
        return data

    before_count = len(data)

    result = data[
        (data['year'] >= min_year) & (data['year'] <= max_year)
    ].copy()

    after_count = len(result)
    removed_count = before_count - after_count

    print(
        f"筛选年份 {min_year}-{max_year}: 删除 {removed_count} 条，"
        f"剩余 {after_count} 条"
    )

    return result


def remove_empty_records(data: pd.DataFrame) -> pd.DataFrame:
    """删除波段列中有任何空值的记录。

    检查 A00-A63 波段列，如果其中任何一个为空，则删除该记录。

    Args:
        data: 输入的 DataFrame。

    Returns:
        pd.DataFrame: 删除空记录后的 DataFrame。

    Example:
        >>> df = remove_empty_records(df)
    """
    band_columns = [
        f'{"A"}{i:02d}'
        for i in range(64)
    ]

    check_fields = [col for col in band_columns if col in data.columns]

    if not check_fields:
        print("数据中没有找到波段列（A00-A63），跳过此操作")
        return data

    before_count = len(data)

    result = data.dropna(subset=check_fields, how='any').copy()

    after_count = len(result)
    removed_count = before_count - after_count

    print(
        f"删除 {removed_count} 条空记录（检查了 {len(check_fields)} 个波段列），"
        f"剩余 {after_count} 条"
    )

    return result


def filter_species_by_threshold(
    data: pd.DataFrame,
    min_records_per_year: int = 500
) -> pd.DataFrame:
    """筛选满足记录数阈值的物种。

    保留在每一年的记录数都大于等于 min_records_per_year 的物种。

    Args:
        data: 输入的 DataFrame。
        min_records_per_year: 每年最少记录数阈值，默认500。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        ValueError: 当 min_records_per_year 为负数时抛出。

    Example:
        >>> df = filter_species_by_threshold(df, min_records_per_year=1000)
    """
    if min_records_per_year < 0:
        raise ValueError(
            f"min_records_per_year 必须为非负数，当前值: {min_records_per_year}"
        )

    if 'species' not in data.columns or 'year' not in data.columns:
        print("数据中缺少 species 或 year 字段，跳过此筛选")
        return data

    before_species = data['species'].nunique()
    before_records = len(data)

    species_year_counts = (
        data.groupby(['species', 'year'])
        .size()
        .reset_index(name='count')
    )

    min_counts_by_species = species_year_counts.groupby('species')['count'].min()

    valid_species = (
        min_counts_by_species[min_counts_by_species >= min_records_per_year].index
    )

    result = data[data['species'].isin(valid_species)].copy()

    after_species = len(valid_species)
    after_records = len(result)

    removed_species = before_species - after_species
    removed_records = before_records - after_records

    print(
        f"物种筛选（阈值: 每年 >= {min_records_per_year} 条记录）: "
        f"删除 {removed_species} 个物种，保留 {after_species} 个物种; "
        f"删除 {removed_records} 条记录，剩余 {after_records} 条记录"
    )

    return result


def describe_data(
    data: pd.DataFrame,
    show_crosstab: bool = True
) -> dict[str, Any]:
    """生成数据描述性统计。

    包含基本统计信息和物种×年份交叉表（如果数据中存在这些字段）。

    Args:
        data: 输入的 DataFrame。
        show_crosstab: 是否输出交叉统计表到日志，默认 True。

    Returns:
        dict[str, Any]: 包含统计信息的字典。

    Example:
        >>> stats = describe_data(df, show_crosstab=True)
        >>> print(f"总记录数: {stats['total_records']}")
    """
    stats: dict[str, Any] = {
        'total_records': len(data),
        'num_columns': len(data.columns),
        'columns': list(data.columns)
    }

    if 'species' in data.columns:
        stats['num_species'] = data['species'].nunique()
        stats['species_list'] = data['species'].unique().tolist()

    if 'year' in data.columns:
        stats['num_years'] = data['year'].nunique()
        stats['year_range'] = (
            int(data['year'].min()),
            int(data['year'].max()),
        )

    missing = data.isnull().sum()
    stats['missing_values'] = missing[missing > 0].to_dict()

    if 'species' in data.columns and 'year' in data.columns:
        crosstab = pd.crosstab(
            data['species'],
            data['year'],
            margins=True,
            margins_name='Total',
        )
        total_row = crosstab.loc['Total':, :]
        data_rows = (
            crosstab.drop('Total', axis=0).sort_values('Total', ascending=False)
        )
        crosstab = pd.concat([data_rows, total_row])
        stats['crosstab'] = crosstab

        if show_crosstab:
            print("物种×年份记录数分布统计完成")
            crosstab_str = crosstab.to_string()
            print(f"\n{crosstab_str}")

    print(
        f"数据统计完成: {stats['total_records']} 条记录，"
        f"{stats['num_columns']} 个字段"
    )

    return stats['crosstab']


def filter_species_by_list(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """筛选物种列表中的物种。

    排除在 species_list 中的物种。
    """
    species_list = [
        # 部分草本植物光谱特征不明显，识别难度极大，暂不考虑
        "Parietaria judaica", "Plantago lanceolata", "Poa pratensis",
        "Phleum pratense", "Dactylis glomerata", "Lolium perenne",
        'Triticum aestivum'  # 普通小麦没有必要再识别
        'Betula pendula'     # 桦树确实也比较难识别
    ]

    return data[~data['species'].isin(species_list)]


if __name__ == '__main__':
    df = pd.read_csv('data/GSE/negative_data.csv', encoding='utf-8')

    # 数据清洗和筛选
    df = filter_by_coordinate_uncertainty(df, max_uncertainty=15.0)
    df = filter_by_year(df, year_range=(2017, 2024))
    df = remove_empty_records(df)
    df = filter_species_by_threshold(df, min_records_per_year=10)
    df = filter_species_by_list(df)

    # 查看统计信息
    stats = describe_data(df, show_crosstab=True)

    print(df)
