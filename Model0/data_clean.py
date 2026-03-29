"""用于加载与清洗训练前的原始观测数据。

数据清洗阶段依次执行以下操作：
1. 读取全量原始观测数据。
2. 按年份筛选记录。
3. 按坐标不确定性筛选记录。
4. 删除波段列和坐标列中存在空值的记录。
5. 通过空间连接补充生态区域字段。
6. 可选地补充国家/大洲字段并按大洲或国家筛选。
"""

from pathlib import Path

import logging
import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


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
    longitude_col: str = 'longitude',
    latitude_col: str = 'latitude',
) -> pd.DataFrame:
    """通过点面空间连接为点数据补充国家/大洲字段。"""
    logger.info("开始执行: 补充国家/大洲字段")
    result = _attach_fields_by_spatial_join(
        data=data,
        shapefile_path='data/GISData/regions/ISO3166A2_4326.shp',
        join_columns=('Code', 'Continent'),
        primary_join_column='Code',
        log_prefix='',
        longitude_col=longitude_col,
        latitude_col=latitude_col,
    )
    required_columns = {'Code', 'location'}
    if required_columns.issubset(result.columns):
        code_values = result['Code'].fillna('').astype(str).str.strip().str.upper()
        location_values = (
            result['location'].fillna('').astype(str).str.strip().str.upper()
        )
        consistent_mask = code_values == location_values
        inconsistent_count = int((~consistent_mask).sum())
        if inconsistent_count > 0:
            logger.info(
                "Code 与 location 不一致记录 %s 条，已删除",
                inconsistent_count,
            )
        result = result[consistent_mask].copy()
    else:
        missing_columns = sorted(required_columns - set(result.columns))
        logger.info(
            "未同时检测到 Code 和 location 字段，跳过一致性检查，缺少字段: %s",
            ", ".join(missing_columns),
        )
    return result


def attach_ecoregion_fields_by_spatial_join(
    data: pd.DataFrame,
    ecoregion_shapefile_path: str = 'data/GISData/Ecoregions2017.shp',
    longitude_col: str = 'longitude',
    latitude_col: str = 'latitude',
) -> pd.DataFrame:
    """通过点面空间连接为点数据补充生态区域字段。"""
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
    max_uncertainty: float = 10.0,
) -> pd.DataFrame:
    """按坐标不确定性筛选记录。"""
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
    years: int | tuple[int, ...] | list[int] = (2017, 2024),
) -> pd.DataFrame:
    """按年份筛选记录。"""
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
    result = result.drop(columns=['year'])

    after_count = len(result)
    removed_count = before_count - after_count
    display_years = ", ".join(map(str, sorted(set(year_values))))
    logger.info(
        f"筛选年份 [{display_years}]: 删除 {removed_count} 条，"
        f"剩余 {after_count} 条"
    )
    return result


def remove_empty_records(data: pd.DataFrame) -> pd.DataFrame:
    """删除波段列中有任何空值的记录。"""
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


def filter_samples_by_region_codes(
    data: pd.DataFrame,
    region_codes: list[str] | None = None,
    continents: list[str] | None = None,
) -> pd.DataFrame:
    """按国家/地区代码与大洲进行联合筛选样点。"""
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
    has_europe = any(
        isinstance(continent, str) and continent.strip().casefold() == 'europe'
        for continent in (continents or [])
    )
    if not normalized_codes and not normalized_continents:
        raise ValueError("region_codes 和 continents 不能同时为空")

    before_count = len(data)
    code_mask = pd.Series(True, index=data.index)
    continent_mask = pd.Series(True, index=data.index)
    longitude_mask = pd.Series(True, index=data.index)

    if normalized_codes:
        code_mask = data['Code'].astype(str).str.upper().isin(normalized_codes)
    if normalized_continents:
        continent_mask = data['Continent'].astype(str).str.upper().isin(
            normalized_continents
        )
    if has_europe:
        if 'longitude' not in data.columns:
            raise ValueError("当 continents 包含 Europe 时，数据必须包含 longitude 字段，仅保留欧洲大陆范围内的数据")
        longitude_values = pd.to_numeric(data['longitude'], errors='coerce')
        longitude_mask = longitude_values <= 65.0
        logger.info("检测到 Europe 筛选，追加经度约束: longitude <= 65.0")

    result = data[code_mask & continent_mask & longitude_mask].copy()
    after_count = len(result)
    removed_count = before_count - after_count

    logger.info(
        "按国家/地区联合筛选(Code in %s, Continent in %s, longitude_rule=%s): 删除 %s 条记录，剩余 %s 条记录",
        sorted(normalized_codes) if normalized_codes else "ALL",
        sorted(continent.strip() for continent in (continents or []) if isinstance(continent, str) and continent.strip())
        if normalized_continents
        else "ALL",
        "longitude <= 65.0 (Europe)" if has_europe else "ALL",
        removed_count,
        after_count,
    )
    return result


def filter_by_biome_names(
    data: pd.DataFrame,
    biome_names: str | list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """按 BIOME_NAME 字段筛选样点。"""
    logger.info("开始执行: 按 BIOME_NAME 筛选样点")
    if biome_names is None:
        return data

    if isinstance(biome_names, str):
        biome_name_set = {biome_names}
    elif isinstance(biome_names, (list, tuple)):
        biome_name_set = {
            biome_name
            for biome_name in biome_names
            if isinstance(biome_name, str) and biome_name.strip()
        }
    else:
        raise TypeError(
            "biome_names 必须为 str、list、tuple 或 None，"
            f"当前为 {type(biome_names).__name__}"
        )

    if not biome_name_set:
        raise ValueError("biome_names 不能为空")

    if 'BIOME_NAME' not in data.columns:
        logger.warning("数据中没有 BIOME_NAME 字段，跳过 biome 筛选")
        return data

    before_count = len(data)
    result = data[data['BIOME_NAME'].isin(biome_name_set)].copy()
    after_count = len(result)
    removed_count = before_count - after_count
    logger.info(
        "BIOME_NAME 筛选完成: biome=%s，删除 %s 条记录，剩余 %s 条记录",
        sorted(biome_name_set),
        removed_count,
        after_count,
    )
    return result


def clean(
    target_year: int | tuple[int, ...] | list[int] = 2017,
    max_uncertainty: float = 15.0,
    continents: list[str] | None = None,
    region_codes: list[str] | None = None,
    biome_names: str | list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """数据清洗阶段：加载并清洗全量观测数据。"""
    all_data = pd.read_csv('data/GSE.csv', encoding='utf-8')
    logger.info("全量样本加载完成: %s 条记录", len(all_data))

    all_data = filter_by_year(all_data, years=target_year)
    all_data = filter_by_coordinate_uncertainty(all_data, max_uncertainty)
    all_data = remove_empty_records(all_data)
    all_data = attach_ecoregion_fields_by_spatial_join(all_data)
    all_data = filter_by_biome_names(all_data, biome_names=biome_names)
    if continents or region_codes:
        all_data = attach_region_fields_by_spatial_join(all_data)
        all_data = filter_samples_by_region_codes(
            all_data,
            region_codes=region_codes,
            continents=continents,
        )

    return all_data


if __name__ == '__main__':
    data = clean(
        target_year=[2024],
        continents=['Europe'],
    )
    print(data.info())
    print(sorted(data['BIOME_NAME'].dropna().unique()))
