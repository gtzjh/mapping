"""用于准备训练和测试数据集：

数据清洗与筛选：
1. 分别加载致敏植物观测记录（正样本）和非致敏植物观测记录（负样本）
2. 分别坐标不确定性筛选：剔除 `coordinateUncertaintyInMeters` 为空的记录，筛选该字段小于指定阈值（15m） 的记录
3. 分别删除波段列中有空值的记录
4. 对正样本, 剔除部分指定的致敏植物
5. 分别进行描述性统计：物种 x 年份
6. 对正样本、负样本，分别按照年份筛选
7. 对年份筛选后的正样本（比如这里是已经筛选出的样本都是2017年）, 统计这一年内每个物种的记录数量，对于这一年内记录数量少于200条的物种，直接剔除这个物种在当年的所有记录


负样本匹配：
8. 对正样本:
    统计每个[属一级]（genus这个字段）下有多少观测记录 -> 输出为dict类型的 [属-记录数量对]
    [属-记录数量对] 这个dict中，会包含多个不同的属性值，比如 genus 为 `Poa` 的记录数有1000条，genus 为 `Trifolium` 的记录数有2000条，genus 为 `Lolium` 的记录数有3000条
9. 根据正样本的每个 [属-记录数量对]，从负样本中提取同属的物种记录
    
    for genus, count in [属-记录数量对]:
        从负样本中筛选出属于genus的所有记录，统计总共提取出来多少记录
        如果提取出来的记录数，小于count:
            return 提取负样本中所有记录
        如果提取出来的记录数，大于count:
            按照物种species进行分组，组内按照 `coordinateUncertaintyInMeters` 字段升序排序
            按照 species 进行分层提取，直至提取到与count一致的记录数
        描述性统计：统计这个genus下匹配了多少个负样本，分别由哪些物种，每一个物种由多少条记录
        把所有提取到的负样本的 species 一列，统一改为 `negative`

10. 把所有正负样本合并到一个数据集中
11. 对数据集进行描述性统计（物种 x 年份）

"""

from pathlib import Path
from typing import Any
import logging
import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)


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
    required_point_columns = {longitude_col, latitude_col}
    missing_point_columns = required_point_columns - set(data.columns)
    if missing_point_columns:
        missing_str = ", ".join(sorted(missing_point_columns))
        raise ValueError(f"点数据缺少必要字段: {missing_str}")

    region_path = Path(region_shapefile_path)
    if not region_path.exists():
        raise FileNotFoundError(f"未找到国家/地区面要素文件: {region_path}")

    region_gdf = gpd.read_file(region_path)
    required_region_columns = {'Code', 'Continent'}
    missing_region_columns = required_region_columns - set(region_gdf.columns)
    if missing_region_columns:
        missing_str = ", ".join(sorted(missing_region_columns))
        raise ValueError(f"面要素缺少必要属性字段: {missing_str}")

    if region_gdf.crs is None:
        logger.warning("面要素 CRS 为空，按 EPSG:4326 处理")
        region_gdf = region_gdf.set_crs(epsg=4326)
    elif region_gdf.crs.to_epsg() != 4326:
        region_gdf = region_gdf.to_crs(epsg=4326)

    base_data = data.drop(columns=['Code', 'Continent'], errors='ignore').copy()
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
        region_gdf[['Code', 'Continent', 'geometry']],
        how='left',
        predicate='within',
    )

    result = pd.DataFrame(
        joined.drop(columns=['geometry', 'index_right'], errors='ignore')
    )
    result['Code'] = result['Code'].fillna('UNKNOWN')
    result['Continent'] = result['Continent'].fillna('UNKNOWN')

    total_count = len(result)
    unknown_count = int((result['Code'] == 'UNKNOWN').sum())
    matched_count = total_count - unknown_count
    match_rate = (matched_count / total_count * 100.0) if total_count > 0 else 0.0

    logger.info(
        "空间连接完成: 总计 %s 条, 匹配 %s 条 (%.2f%%), UNKNOWN %s 条",
        total_count,
        matched_count,
        match_rate,
        unknown_count,
    )

    # 把"UNKNOWN"的记录删除
    result = result[result['Code'] != 'UNKNOWN']

    return result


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
    required_point_columns = {longitude_col, latitude_col}
    missing_point_columns = required_point_columns - set(data.columns)
    if missing_point_columns:
        missing_str = ", ".join(sorted(missing_point_columns))
        raise ValueError(f"点数据缺少必要字段: {missing_str}")

    ecoregion_path = Path(ecoregion_shapefile_path)
    if not ecoregion_path.exists():
        raise FileNotFoundError(f"未找到生态区域面要素文件: {ecoregion_path}")

    ecoregion_gdf = gpd.read_file(ecoregion_path)
    required_ecoregion_columns = {'ECO_NAME', 'BIOME_NAME'}
    missing_ecoregion_columns = required_ecoregion_columns - set(ecoregion_gdf.columns)
    if missing_ecoregion_columns:
        missing_str = ", ".join(sorted(missing_ecoregion_columns))
        raise ValueError(f"面要素缺少必要属性字段: {missing_str}")

    if ecoregion_gdf.crs is None:
        logger.warning("面要素 CRS 为空，按 EPSG:4326 处理")
        ecoregion_gdf = ecoregion_gdf.set_crs(epsg=4326)
    elif ecoregion_gdf.crs.to_epsg() != 4326:
        ecoregion_gdf = ecoregion_gdf.to_crs(epsg=4326)

    base_data = data.drop(columns=['ECO_NAME', 'BIOME_NAME'], errors='ignore').copy()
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
        ecoregion_gdf[['ECO_NAME', 'BIOME_NAME', 'geometry']],
        how='left',
        predicate='within',
    )

    result = pd.DataFrame(
        joined.drop(columns=['geometry', 'index_right'], errors='ignore')
    )
    result['ECO_NAME'] = result['ECO_NAME'].fillna('UNKNOWN')
    result['BIOME_NAME'] = result['BIOME_NAME'].fillna('UNKNOWN')

    total_count = len(result)
    unknown_count = int((result['ECO_NAME'] == 'UNKNOWN').sum())
    matched_count = total_count - unknown_count
    match_rate = (matched_count / total_count * 100.0) if total_count > 0 else 0.0

    logger.info(
        "生态区域空间连接完成: 总计 %s 条, 匹配 %s 条 (%.2f%%), UNKNOWN %s 条",
        total_count,
        matched_count,
        match_rate,
        unknown_count,
    )

    # 把"UNKNOWN"的记录删除
    result = result[result['ECO_NAME'] != 'UNKNOWN']

    return result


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
    if isinstance(years, int):
        year_values = [years]
    elif isinstance(years, (tuple, list)):
        year_values = list(years)
    else:
        raise TypeError(
            f"years 类型必须是 int、tuple[int, ...] 或 list[int]，当前为 {type(years).__name__}"
        )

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


def filter_species_by_count_in_year(
    data: pd.DataFrame,
    min_records: int = 200
) -> pd.DataFrame:
    """筛选单年内记录数达到阈值的物种。

    对于数据集中的物种，统计每个物种的记录数，剔除记录数少于阈值的物种。
    该函数适用于已经筛选为单一年份的数据。

    Args:
        data: 输入的 DataFrame（应该已经是单一年份的数据）。
        min_records: 最小记录数阈值，默认200。

    Returns:
        pd.DataFrame: 筛选后的 DataFrame。

    Raises:
        ValueError: 当 min_records 为负数时抛出。

    Example:
        >>> df = filter_species_by_count_in_year(df, min_records=200)
    """
    if min_records < 0:
        raise ValueError(
            f"min_records 必须为非负数，当前值: {min_records}"
        )

    if 'species' not in data.columns:
        logger.warning("数据中缺少 species 字段，跳过此筛选")
        return data

    before_species = data['species'].nunique()
    before_records = len(data)

    species_counts = data['species'].value_counts()
    valid_species = species_counts[species_counts >= min_records].index

    result = data[data['species'].isin(valid_species)].copy()

    after_species = len(valid_species)
    after_records = len(result)

    removed_species = before_species - after_species
    removed_records = before_records - after_records

    logger.info(
        f"物种筛选（阈值: >= {min_records} 条记录）: "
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
        >>> logger.info("总记录数: %s", stats['total_records'])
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
            logger.info("物种×年份记录数分布统计完成")
            crosstab_str = crosstab.to_string()
            logger.info("\n%s", crosstab_str)

    logger.info(
        f"数据统计完成: {stats['total_records']} 条记录，"
        f"{stats['num_columns']} 个字段"
    )

    return stats


def get_genus_counts(data: pd.DataFrame) -> dict[str, int]:
    """统计各genus的记录数。

    统计数据集中每个属（genus）的观测记录数量。

    Args:
        data: 输入的 DataFrame。

    Returns:
        dict[str, int]: 字典，键为genus名称，值为记录数量。

    Raises:
        ValueError: 当数据中缺少 genus 字段时抛出。

    Example:
        >>> genus_counts = get_genus_counts(df)
        >>> logger.info("%s", genus_counts)
        {'Poa': 1000, 'Trifolium': 2000, 'Lolium': 3000}
    """
    if 'genus' not in data.columns:
        raise ValueError("数据中缺少 genus 字段")

    genus_counts = data['genus'].value_counts().to_dict()
    return genus_counts


def match_negative_samples_by_genus(
    negative_data: pd.DataFrame,
    genus_counts: dict[str, int]
) -> pd.DataFrame:
    """从负样本中按genus匹配记录。

    根据正样本的genus分布，从负样本中提取对应数量的记录。
    采用轮询策略：对于每个genus，从各species中轮流提取记录，
    每次每个species提取一条（按coordinateUncertaintyInMeters升序排序后）。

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
    if 'genus' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 genus 字段")
    if 'species' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 species 字段")
    if 'coordinateUncertaintyInMeters' not in negative_data.columns:
        raise ValueError("负样本数据中缺少 coordinateUncertaintyInMeters 字段")

    selected_samples = []

    for genus, target_count in genus_counts.items():
        # 1. 筛选该genus的所有负样本
        genus_negative = negative_data[negative_data['genus'] == genus].copy()

        if len(genus_negative) == 0:
            logger.warning("genus '%s' 在负样本中没有记录，跳过", genus)
            continue

        # 2. 按species分组，组内按coordinateUncertaintyInMeters升序排序
        genus_negative = genus_negative.sort_values(
            ['species', 'coordinateUncertaintyInMeters']
        )

        # 3. 如果负样本数量 <= target_count，全部提取
        if len(genus_negative) <= target_count:
            selected_samples.append(genus_negative)
            logger.warning(
                "genus '%s': 负样本不足，提取全部 %s 条",
                genus,
                len(genus_negative),
            )
            continue

        # 4. 轮询提取：从各species按顺序提取，每次每个species提取一条
        species_groups = {
            name: group.reset_index(drop=True)
            for name, group in genus_negative.groupby('species')
        }
        species_indices = {name: 0 for name in species_groups}

        selected_rows = []
        remaining = target_count

        while remaining > 0:
            extracted_this_round = False
            for species_name in species_groups:
                if remaining == 0:
                    break
                idx = species_indices[species_name]
                group = species_groups[species_name]
                if idx < len(group):
                    selected_rows.append(group.iloc[idx])
                    species_indices[species_name] += 1
                    remaining -= 1
                    extracted_this_round = True

            if not extracted_this_round:
                # 所有species都用完了
                break

        # 5. 统计输出
        selected_df = pd.DataFrame(selected_rows)
        logger.info("genus '%s': 提取 %s 条负样本", genus, len(selected_df))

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


def prepare_training_data(
    positive_path: str = 'data/GSE/data.csv',
    negative_path: str = 'data/GSE/negative_data.csv',
    region_shapefile_path: str = 'data/GISData/regions/ISO3166A2_4326.shp',
    filter_region_codes: list[str] | None = None,
    filter_continents: list[str] | None = None,
    target_year: int | tuple[int, ...] | list[int] = 2017,
    max_uncertainty: float = 15.0,
    min_records_per_species: int = 200,
    exclude_species: list[str] | None = None
) -> pd.DataFrame:
    """完整的数据准备流程。

    编排从数据加载到最终合并的完整流程，包括数据清洗、筛选、
    负样本匹配等13个步骤。

    Args:
        positive_path: 正样本文件路径，默认 'data/GSE/data.csv'。
        negative_path: 负样本文件路径，默认 'data/GSE/negative_data.csv'。
        region_shapefile_path: 国家/地区面要素路径，默认
            'data/GISData/regions/ISO3166A2_4326.shp'。
        filter_region_codes: 需要保留的国家/地区代码列表（ISO3166A2），
            默认 None（不筛选）。
        filter_continents: 需要保留的大洲列表（Continent 字段），
            默认 None（不筛选）。
        target_year: 目标年份或离散年份集合，默认 2017。
        max_uncertainty: 最大坐标不确定性（米），默认 15.0。
        min_records_per_species: 单年内物种最小记录数，默认 200。
        exclude_species: 需要排除的物种列表，默认 None。

    Returns:
        pd.DataFrame: 合并后的DataFrame，包含正负样本。

    Example:
        >>> final_data = prepare_training_data(
        ...     positive_path='data/GSE/data.csv',
        ...     negative_path='data/GSE/negative_data.csv',
        ...     filter_region_codes=['CN', 'US'],
        ...     filter_continents=['Asia', 'North America'],
        ...     target_year=2017,
        ...     max_uncertainty=15.0,
        ...     min_records_per_species=200,
        ...     exclude_species=['Species A', 'Species B']
        ... )
    """
    # === 步骤1: 加载数据 ===
    logger.info("=" * 60)
    logger.info("步骤1: 加载数据")
    positive_data = pd.read_csv(positive_path, encoding='utf-8')
    negative_data = pd.read_csv(negative_path, encoding='utf-8')
    logger.info("正样本: %s 条记录", len(positive_data))
    logger.info("负样本: %s 条记录", len(negative_data))

    # === 步骤2: 空间连接补充国家/大洲字段 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤2: 空间连接补充国家/大洲字段")
    positive_data = attach_region_fields_by_spatial_join(
        positive_data,
        region_shapefile_path=region_shapefile_path,
    )
    negative_data = attach_region_fields_by_spatial_join(
        negative_data,
        region_shapefile_path=region_shapefile_path,
    )
    logger.info("正样本已新增字段: Code, Continent")
    logger.info("负样本已新增字段: Code, Continent")

    # === 步骤3: 空间连接补充生态区域字段 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤3: 空间连接补充生态区域字段")
    positive_data = attach_ecoregion_fields_by_spatial_join(positive_data)
    negative_data = attach_ecoregion_fields_by_spatial_join(negative_data)
    logger.info("正样本已新增字段: ECO_NAME, BIOME_NAME")
    logger.info("负样本已新增字段: ECO_NAME, BIOME_NAME")

    # === 步骤4: 数据清洗（正样本） ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤4: 正样本数据清洗")
    positive_data = filter_by_coordinate_uncertainty(
        positive_data, max_uncertainty
    )
    positive_data = remove_empty_records(positive_data)

    # === 步骤5: 数据清洗（负样本） ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤5: 负样本数据清洗")
    negative_data = filter_by_coordinate_uncertainty(
        negative_data, max_uncertainty
    )
    negative_data = remove_empty_records(negative_data)

    # === 步骤6: 剔除指定物种（正样本） ===
    if exclude_species:
        logger.info("\n%s", "=" * 60)
        logger.info("步骤6: 剔除指定致敏植物")
        positive_data = filter_species_by_list(positive_data, exclude_species)

    # === 步骤7: 描述性统计（清洗后） ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤7: 数据清洗后的描述性统计")
    # logger.info("\n正样本统计:")
    # describe_data(positive_data, show_crosstab=True)
    # logger.info("\n负样本统计:")
    # describe_data(negative_data, show_crosstab=True)

    # === 步骤8: 年份筛选 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤8: 年份筛选")
    positive_data = filter_by_year(
        positive_data, years=target_year
    )
    negative_data = filter_by_year(
        negative_data, years=target_year
    )

    # === 步骤9: 剔除记录数不足的物种（正样本） ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤9: 剔除年内记录数不足的物种")
    positive_data = filter_species_by_count_in_year(
        positive_data, min_records_per_species
    )

    # === 步骤10: 统计正样本genus分布 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤10: 统计正样本各属记录数")
    genus_counts = get_genus_counts(positive_data)
    logger.info("正样本包含 %s 个属:", len(genus_counts))
    for genus, count in sorted(genus_counts.items(), key=lambda x: -x[1]):
        logger.info("  %s: %s 条记录", genus, count)

    # === 步骤11: 负样本匹配 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤11: 按属匹配负样本")
    matched_negative = match_negative_samples_by_genus(
        negative_data, genus_counts
    )

    # === 步骤12: 修改负样本species列 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤12: 修改负样本species标签")
    matched_negative = matched_negative.copy()
    matched_negative['species'] = 'negative'
    logger.info(
        "已将 %s 条负样本的species设置为 'negative'",
        len(matched_negative),
    )

    # === 步骤13: 合并数据集 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤13: 合并正负样本")
    final_data = pd.concat(
        [positive_data, matched_negative], ignore_index=True
    )
    logger.info("合并后总记录数: %s", len(final_data))
    logger.info("  正样本: %s 条", len(positive_data))
    logger.info("  负样本: %s 条", len(matched_negative))

    # === 步骤14: 按国家/地区筛选样点 ===
    if filter_region_codes or filter_continents:
        logger.info("\n%s", "=" * 60)
        logger.info("步骤14: 按国家/地区筛选样点（Code + Continent）")
        final_data = filter_samples_by_region_codes(
            final_data,
            region_codes=filter_region_codes,
            continents=filter_continents,
        )

    # === 步骤15: 最终描述性统计 ===
    logger.info("\n%s", "=" * 60)
    logger.info("步骤15: 最终数据集描述性统计")
    describe_data(final_data, show_crosstab=True)

    return final_data


if __name__ == '__main__':
    # 定义需要排除的物种列表
    exclude_species_list = [
        "Parietaria judaica", "Plantago lanceolata", "Poa pratensis",
        "Phleum pratense", "Dactylis glomerata", "Lolium perenne",
        'Triticum aestivum',
        'Betula pendula'
    ]

    # 执行数据准备流程
    final_dataset = prepare_training_data(
        positive_path='data/GSE/data.csv',
        negative_path='data/GSE/negative_data.csv',
        region_shapefile_path='data/GISData/regions/ISO3166A2_4326.shp',
        # filter_region_codes: list[str] | None = None,
        filter_continents = ["Europe",],
        target_year=2017,
        max_uncertainty=15.0,
        min_records_per_species=200,
        exclude_species=exclude_species_list
    )

    logger.info("\n%s", "=" * 60)
    logger.info("数据准备完成！")
    logger.info("最终数据集形状: %s", final_dataset.shape)
