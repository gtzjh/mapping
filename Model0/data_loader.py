"""用于构建训练与测试数据集的完整流程。

数据清洗与筛选：
1. 从 `data/GSE.csv` 读取植物观测记录及波段特征。
2. 按年份筛选样本。
3. 按坐标不确定性筛选：剔除 `coordinateUncertaintyInMeters` 为空的记录，
   并保留该字段在 0 到指定阈值（如 15m）之间的记录。
4. 删除波段列中存在空值的记录。
5. 剔除指定物种。
6. 按 species 记录数阈值筛选，剔除记录数少于指定值的物种。
7. 可选地通过空间连接补充国家/大洲字段，并按区域筛选候选样本。

正负样本提取与匹配：
8. 从致敏名录中提取 `speciesKey`。
9. 在清洗后的数据中筛选致敏物种作为正样本，其余样本作为负样本候选。
10. 基于正样本的 `genus` 字段统计各属记录数，得到 `[genus, count]` 配对。
   对于每个 `(genus, count)`:
   - 从负样本候选中筛选该属的全部记录；
   - 若记录数小于等于 `count`，则全部保留；
   - 若记录数大于 `count`，则按 `species` 分组并在组内按
     `coordinateUncertaintyInMeters` 升序排序，再按各物种记录占比进行分层抽样
     （多退少补），直到提取 `count` 条记录；
   - 输出该属匹配了多少条负样本记录。

数据合并与统计：
11. 将匹配后的负样本 `species` 标签统一设置为 `negative`。
12. 合并正样本与匹配后的负样本。
13. 输出最后数据集的描述性统计。
"""

from pathlib import Path
from typing import Any

import logging
import yaml
import geopandas as gpd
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
    """按致敏名录将数据拆分为正负样本。

    Args:
        data: 输入的全量样本 DataFrame。
        allergen_csv_path: 致敏名录文件路径，使用 ``speciesKey`` 字段，

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            按致敏名录拆分后的 ``(positive_data, negative_data)``。

    Raises:
        ValueError: 当输入数据缺少必要字段或名录缺少
            ``speciesKey`` / ``species_name`` 字段时抛出。
    """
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


def _attach_fields_by_spatial_join(
    data: pd.DataFrame,
    shapefile_path: str,
    join_columns: tuple[str, ...],
    primary_join_column: str,
    log_prefix: str,
    longitude_col: str = 'longitude',
    latitude_col: str = 'latitude',
) -> pd.DataFrame:
    """通过点面空间连接为点数据补充指定字段。"""
    logger.info("开始执行: 点面空间连接补充字段")
    required_point_columns = {longitude_col, latitude_col}
    missing_point_columns = required_point_columns - set(data.columns)
    if missing_point_columns:
        missing_str = ", ".join(sorted(missing_point_columns))
        raise ValueError(f"点数据缺少必要字段: {missing_str}")

    shape_path = Path(shapefile_path)
    if not shape_path.exists():
        raise FileNotFoundError(f"未找到面要素文件: {shape_path}")

    shape_gdf = gpd.read_file(shape_path)
    required_shape_columns = set(join_columns)
    missing_shape_columns = required_shape_columns - set(shape_gdf.columns)
    if missing_shape_columns:
        missing_str = ", ".join(sorted(missing_shape_columns))
        raise ValueError(f"面要素缺少必要属性字段: {missing_str}")

    if shape_gdf.crs is None:
        logger.warning("面要素 CRS 为空，按 EPSG:4326 处理")
        shape_gdf = shape_gdf.set_crs(epsg=4326)
    elif shape_gdf.crs.to_epsg() != 4326:
        shape_gdf = shape_gdf.to_crs(epsg=4326)

    base_data = data.drop(columns=list(join_columns), errors='ignore').copy()
    point_gdf = gpd.GeoDataFrame(
        base_data,
        geometry=gpd.points_from_xy(
            base_data[longitude_col],
            base_data[latitude_col],
        ),
        crs='EPSG:4326',
    )

    joined = gpd.sjoin(
        point_gdf,
        shape_gdf[[*join_columns, 'geometry']],
        how='left',
        predicate='within',
    )

    result = pd.DataFrame(
        joined.drop(columns=['geometry', 'index_right'], errors='ignore')
    )
    for col in join_columns:
        result[col] = result[col].fillna('UNKNOWN')

    total_count = len(result)
    unknown_count = int((result[primary_join_column] == 'UNKNOWN').sum())
    matched_count = total_count - unknown_count
    match_rate = (matched_count / total_count * 100.0) if total_count > 0 else 0.0

    logger.info(
        "%s空间连接完成: 总计 %s 条, 匹配 %s 条 (%.2f%%), UNKNOWN %s 条",
        log_prefix,
        total_count,
        matched_count,
        match_rate,
        unknown_count,
    )

    result = result[result[primary_join_column] != 'UNKNOWN']
    return result


def attach_region_fields_by_spatial_join(
    data: pd.DataFrame,
    region_shapefile_path: str = 'data/GISData/regions/ISO3166A2_4326.shp',
    longitude_col: str = 'longitude',
    latitude_col: str = 'latitude',
) -> pd.DataFrame:
    """通过点面空间连接为点数据补充国家/大洲字段。

    Args:
        data: 输入点数据，需包含经纬度字段。
        region_shapefile_path: 国家/地区面要素路径。
        longitude_col: 经度字段名，默认 ``longitude``。
        latitude_col: 纬度字段名，默认 ``latitude``。

    Returns:
        pd.DataFrame: 新增 ``Code`` 与 ``Continent`` 字段后的数据。

    Raises:
        ValueError: 当输入缺少经纬度字段或面要素缺少必要属性时抛出。
        FileNotFoundError: 当面要素文件不存在时抛出。
    """
    logger.info("开始执行: 补充国家/大洲字段")
    return _attach_fields_by_spatial_join(
        data=data,
        shapefile_path=region_shapefile_path,
        join_columns=('Code', 'Continent'),
        primary_join_column='Code',
        log_prefix='',
        longitude_col=longitude_col,
        latitude_col=latitude_col,
    )


def attach_ecoregion_fields_by_spatial_join(
    data: pd.DataFrame,
    ecoregion_shapefile_path: str = 'data/GISData/Ecoregions2017.shp',
    longitude_col: str = 'longitude',
    latitude_col: str = 'latitude',
) -> pd.DataFrame:
    """通过点面空间连接为点数据补充生态区域字段。

    Args:
        data: 输入点数据，需包含经纬度字段。
        ecoregion_shapefile_path: 生态区域面要素路径。
        longitude_col: 经度字段名，默认 ``longitude``。
        latitude_col: 纬度字段名，默认 ``latitude``。

    Returns:
        pd.DataFrame: 新增 ``ECO_NAME`` 与 ``BIOME_NAME`` 字段后的数据。

    Raises:
        ValueError: 当输入缺少经纬度字段或面要素缺少必要属性时抛出。
        FileNotFoundError: 当面要素文件不存在时抛出。
    """
    logger.info("开始执行: 补充生态区域字段")
    return _attach_fields_by_spatial_join(
        data=data,
        shapefile_path=ecoregion_shapefile_path,
        join_columns=('ECO_NAME', 'BIOME_NAME'),
        primary_join_column='ECO_NAME',
        log_prefix='生态区域',
        longitude_col=longitude_col,
        latitude_col=latitude_col,
    )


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
    logger.info("开始执行: 坐标不确定性筛选")
    if max_uncertainty < 0:
        raise ValueError(
            f"max_uncertainty 必须为非负数，当前值: {max_uncertainty}"
        )

    if 'coordinateUncertaintyInMeters' not in data.columns:
        logger.warning("数据中没有 coordinateUncertaintyInMeters 字段，跳过此筛选")
        return data

    before_count = len(data)

    result = data[
        data['coordinateUncertaintyInMeters'].notna()
        & (data['coordinateUncertaintyInMeters'] >= 0.0)
        & (data['coordinateUncertaintyInMeters'] <= max_uncertainty)
    ].copy()

    after_count = len(result)
    removed_count = before_count - after_count

    logger.info(
        f"筛选坐标不确定性 0 ≤ uncertainty ≤ {max_uncertainty}m: "
        f"删除 {removed_count} 条，剩余 {after_count} 条"
    )

    return result


def filter_by_year(
    data: pd.DataFrame,
    years: int | tuple[int, ...] | list[int] = (2017, 2024)
) -> pd.DataFrame:
    """按年份筛选记录。

    保留指定离散年份集合内的记录。

    Args:
        data: 输入的 DataFrame。
        years: 单个年份或年份集合，默认 (2017, 2024)。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        TypeError: 当 years 不是 int/tuple/list，或其中包含非 int 元素时抛出。
        ValueError: 当 years 为空时抛出。

    Example:
        >>> df = filter_by_year(df, years=(2018, 2020, 2023))
    """
    logger.info("开始执行: 年份筛选")
    if isinstance(years, int):
        year_values = [years]
    else:
        try:
            year_values = list(years)
        except TypeError as exc:
            raise TypeError(
                f"years 必须是 int 或可迭代的年份集合，当前为 {type(years).__name__}"
            ) from exc

    if not year_values:
        raise ValueError("years 不能为空")

    if not all(isinstance(y, int) for y in year_values):
        raise TypeError("years 中的所有元素必须为 int")

    if 'year' not in data.columns:
        logger.warning("数据中没有 year 字段，跳过此筛选")
        return data

    before_count = len(data)

    result = data[data['year'].isin(year_values)].copy()

    after_count = len(result)
    removed_count = before_count - after_count
    display_years = ", ".join(map(str, sorted(set(year_values))))

    logger.info(
        f"筛选年份 [{display_years}]: 删除 {removed_count} 条，"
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
    logger.info("开始执行: 删除空值记录")
    band_columns = [
        f'{"A"}{i:02d}'
        for i in range(64)
    ] + ["latitude", "longitude"]

    check_fields = [col for col in band_columns if col in data.columns]

    if not check_fields:
        logger.warning("数据中没有找到波段列（A00-A63），跳过此操作")
        return data

    before_count = len(data)

    result = data.dropna(subset=check_fields, how='any').copy()

    after_count = len(result)
    removed_count = before_count - after_count

    logger.info(
        f"删除 {removed_count} 条空记录（检查了 {len(check_fields)} 个波段列），"
        f"剩余 {after_count} 条"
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
        # 从负样本候选中筛选该属的全部记录
        genus_negative = negative_data[negative_data['genus'] == genus].copy()

        if len(genus_negative) == 0:
            logger.info("genus '%s': 该属在负样本中没有记录，无法匹配负样本", genus)
            continue

        # 若记录数小于等于 count，则全部保留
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

        # 若记录数大于 count，则按 species 分组并在组内按
        # coordinateUncertaintyInMeters 升序排序，再按各物种记录占比进行分层抽样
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

        # 输出该属匹配了多少条负样本记录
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


def filter_species_by_list(
    data: pd.DataFrame,
    species_list: list[str]
) -> pd.DataFrame:
    """筛选物种列表中的物种。

    排除在 species_list 中的物种。

    Args:
        data: 输入的 DataFrame。
        species_list: 需要排除的物种列表，默认使用预定义列表。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Example:
        >>> df = filter_species_by_list(df, ['Species A', 'Species B'])
    """
    logger.info("开始执行: 排除指定物种")

    if 'species' not in data.columns:
        logger.warning("数据中没有 species 字段，跳过此筛选")
        return data

    before_count = len(data)
    result = data[~data['species'].isin(species_list)].copy()
    after_count = len(result)
    removed_count = before_count - after_count

    logger.info(
        f"排除指定物种: 删除 {removed_count} 条记录，"
        f"剩余 {after_count} 条记录"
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


def filter_samples_by_region_codes(
    data: pd.DataFrame,
    region_codes: list[str] | None = None,
    continents: list[str] | None = None,
) -> pd.DataFrame:
    """按国家/地区代码与大洲进行联合筛选样点。

    Args:
        data: 输入的 DataFrame。
        region_codes: 需要保留的 ISO3166A2 代码列表，默认 None。
        continents: 需要保留的大洲列表，默认 None。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        ValueError: 当筛选条件为空时抛出。
    """
    logger.info("开始执行: 按国家/地区与大洲筛选样点")
    required_columns = {'Code', 'Continent'}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        logger.warning(
            "数据中缺少字段 %s，跳过国家/地区筛选",
            sorted(missing_columns),
        )
        return data

    normalized_codes = {
        code.strip().upper()
        for code in (region_codes or [])
        if isinstance(code, str) and code.strip()
    }
    normalized_continents = {
        continent.strip().upper()
        for continent in (continents or [])
        if isinstance(continent, str) and continent.strip()
    }
    if not normalized_codes and not normalized_continents:
        raise ValueError("region_codes 和 continents 不能同时为空")

    before_count = len(data)
    code_mask = pd.Series(True, index=data.index)
    continent_mask = pd.Series(True, index=data.index)

    if normalized_codes:
        code_mask = data['Code'].astype(str).str.upper().isin(normalized_codes)
    if normalized_continents:
        continent_mask = data['Continent'].astype(str).str.upper().isin(
            normalized_continents
        )

    # 联合筛选：当两个条件都提供时，必须同时满足
    result = data[code_mask & continent_mask].copy()
    after_count = len(result)
    removed_count = before_count - after_count

    logger.info(
        "按国家/地区联合筛选(Code in %s, Continent in %s): 删除 %s 条记录，剩余 %s 条记录",
        sorted(normalized_codes) if normalized_codes else "ALL",
        sorted(normalized_continents) if normalized_continents else "ALL",
        removed_count,
        after_count,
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
        >>> logger.info("总记录数: %s", stats['total_records'])
    """
    logger.info("开始执行: 生成描述性统计")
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
            logger.info("物种×年份记录数分布统计完成")
            crosstab_str = crosstab.to_string()
            logger.info("\n%s", crosstab_str)

    logger.info(
        f"数据统计完成: {stats['total_records']} 条记录，"
        f"{stats['num_columns']} 个字段"
    )

    return stats


def load_data(
    data_path: str = 'data/GSE.csv',
    allergen_path: str = 'data/allergen_data_speciesKey.csv',
    region_shapefile_path: str = 'data/GISData/regions/ISO3166A2_4326.shp',
    ecoregion_shapefile_path: str = 'data/GISData/Ecoregions2017.shp',
    filter_region_codes: list[str] | None = None,
    filter_continents: list[str] | None = None,
    target_year: int | tuple[int, ...] | list[int] = 2017,
    max_uncertainty: float = 15.0,
    exclude_species: bool = True,
    min_species_records: int | None = None,
    sample: bool = False,
) -> pd.DataFrame:
    """
    Args:
        data_path: 全量样本文件路径，默认 'data/GSE.csv'。
        allergen_path: 致敏名录路径，默认 'data/allergen_data_speciesKey.csv'。
        region_shapefile_path: 国家/地区面要素路径，默认
            'data/GISData/regions/ISO3166A2_4326.shp'。
        ecoregion_shapefile_path: 生态区域面要素路径，默认
            'data/GISData/Ecoregions2017.shp'。
        filter_region_codes: 需要保留的国家/地区代码列表（ISO3166A2），
            默认 None（不筛选）。
        filter_continents: 需要保留的大洲列表（Continent 字段），
            默认 None（不筛选）。
        target_year: 目标年份或离散年份集合，默认 2017。
        max_uncertainty: 最大坐标不确定性（米），默认 15.0。
        exclude_species: 是否启用默认排除物种列表，默认 True。
        min_species_records: 每个 species 允许保留的最小记录数。若为 None，
            则不启用该筛选。
        sample: 是否按物种进行抽样（每个物种最多保留 30 条且仅保留
            记录数不少于 30 的物种），默认 False。

    Returns:
        pd.DataFrame: 合并并处理后的最终数据集。
    """
    logger.info("开始执行: 训练数据准备流程编排")
    
    # 步骤 1: 从 data/GSE.csv 读取植物观测记录及波段特征
    all_data = pd.read_csv(data_path, encoding='utf-8')
    logger.info("全量样本加载完成: %s 条记录", len(all_data))

    # 步骤 2: 按年份筛选样本
    all_data = filter_by_year(all_data, years=target_year)

    # 步骤 3: 按坐标不确定性筛选
    all_data = filter_by_coordinate_uncertainty(all_data, max_uncertainty)

    # 步骤 4: 删除波段列中存在空值的记录
    all_data = remove_empty_records(all_data)

    # 步骤 5: 剔除指定物种
    if exclude_species:
        _data_config_path = Path(__file__).parent / "excluded_species.yml"
        with open(_data_config_path, encoding="utf-8") as f:
            _data_config = yaml.safe_load(f)
        excluded_species_list = _data_config.get("exclude_species") or []
        if excluded_species_list:
            all_data = filter_species_by_list(all_data, excluded_species_list)

    # 步骤 6: 补充生态区域字段
    all_data = attach_ecoregion_fields_by_spatial_join(
        all_data,
        ecoregion_shapefile_path=ecoregion_shapefile_path,
    )

    # 步骤 7: 可选的地理区域筛选
    if filter_region_codes or filter_continents:
        all_data = attach_region_fields_by_spatial_join(
            all_data,
            region_shapefile_path=region_shapefile_path,
        )
        all_data = filter_samples_by_region_codes(
            all_data,
            region_codes=filter_region_codes,
            continents=filter_continents,
        )

    # 步骤 8-9: 从致敏名录提取 speciesKey 或物种名，拆分正负样本
    positive_data, negative_data = split_by_allergen_list(
        data=all_data,
        allergen_csv_path=allergen_path,
    )

    # 步骤 10: 基于正样本的 genus 统计，匹配负样本
    logger.info("开始执行: 统计属记录数分布")
    if 'genus' not in positive_data.columns:
        raise ValueError("数据中缺少 genus 字段")

    genus_counts = positive_data['genus'].value_counts().to_dict()
    logger.info("正样本包含 %s 个属", len(genus_counts))
    for genus, count in sorted(genus_counts.items(), key=lambda x: -x[1]):
        logger.info("  %s: %s 条记录", genus, count)

    matched_negative = match_negative_samples_by_genus(
        negative_data, genus_counts
    )

    # 步骤 11: 将所有非致敏样本的 species 标签统一设置为 negative
    logger.info("开始执行: 统一设置负样本 species 标签")
    matched_negative = matched_negative.copy()
    matched_negative['species'] = 'negative'
    logger.info("已将 %s 条负样本的 species 设置为 '%s'", len(matched_negative), 'negative')

    # 步骤 12: 合并正样本与匹配后的负样本
    logger.info("开始执行: 合并正负样本数据")
    final_data = pd.concat([positive_data, matched_negative], ignore_index=True)
    logger.info("正负样本合并完成: 总计 %s 条记录", len(final_data))
    logger.info("  正样本: %s 条", len(positive_data))
    logger.info("  负样本: %s 条", len(matched_negative))

    # 步骤 13: 删除重复的记录
    final_data = final_data.drop_duplicates(
        subset=["species", "latitude", "longitude", "year"]
    )

    # 步骤 14: 按物种最小记录数筛选
    if min_species_records is not None:
        final_data = filter_species_by_min_records(
            final_data,
            min_records=min_species_records,
        )

    # 步骤 15: 输出最后数据集的描述性统计
    if sample:
        logger.info("开始执行: 按物种采样（每个物种 30 条）")
        species_list = final_data["species"].unique()
        sampled_data = []
        for species in species_list:
            species_data = final_data[final_data["species"] == species]
            if len(species_data) >= 30:
                sampled_species = species_data.sample(n=30, random_state=42)
                sampled_data.append(sampled_species)
        final_data = (
            pd.concat(sampled_data, ignore_index=True)
            if sampled_data else final_data
        )
        logger.info("采样完成，当前记录数: %s", len(final_data))

    describe_data(final_data, show_crosstab=True)

    return final_data


if __name__ == '__main__':
    # 执行数据准备流程
    final_dataset = load_data(
        data_path='data/GSE.csv',
        allergen_path='data/allergen_data_speciesKey.csv',
        region_shapefile_path='data/GISData/regions/ISO3166A2_4326.shp',
        ecoregion_shapefile_path='data/GISData/Ecoregions2017.shp',
        # filter_region_codes: list[str] | None = None,
        filter_continents = ["Europe",],
        target_year=2017,
        max_uncertainty=15.0,
        exclude_species=True,
        min_species_records=10,
    )

    print(final_dataset.columns)
