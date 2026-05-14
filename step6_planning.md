# step6 - GEE 异步导出流水线设计文档

最后修订: 2026-05-14

## 1. 目标

把存放在本地 parquet 中的点位数据(`id` + `year` + 经纬度)读入 pandas,
按 `(tile, year, source_names, batch_idx)` 切成 composite chunk, 投递到 Google Earth Engine,
对每个点在多源遥感影像上做点级特征采样, 并统一通过 `Export.table.toDrive`
异步导出为 CSV.

设计目标:

- 所有大规模结果导出都走 GEE batch task, 不依赖同步 `getInfo()`.
- 当前版本只定义一种导出方式: `Export.table.toDrive`.
- 本地输入处理统一使用 pandas; 当前只按经纬度算 tile, 不需要 GeoPandas. 如果后续处理本地矢量地理要素, 再使用 GeoPandas.
- source 构图逻辑集中在 `datapreparation/utils/gee/sources.py` 单文件内.
- 支持断点续传: 单进程、单循环、随时可中断, 重启后从本地进度表恢复.
- 默认并发保守, 允许用户在 `step6_fetch_GEE.py` 顶部常量中显式调整.

非目标(明确不做):

- 不实现其他导出方式.
- 不在本地自动下载 Drive 文件.
- 不在本地把多个 source 输出合并成统一 parquet.
- 不通过命令行参数传入配置; 所有可调常量都放在 `step6_fetch_GEE.py` 顶部.

## 2. 输入 / 输出 / 副作用

### 输入

- 本地 parquet: `data/GBIF_format/*.parquet`
  - 必含字段: `id`、`year`、`decimalLatitude`、`decimalLongitude`
- 主入口 `datapreparation/step6_fetch_GEE.py` 顶部常量
  - 包括输入路径、年份列表、列名、Drive folder、并发/重试、GEE project/proxy、source 名单
- `datapreparation/utils/gee/schema.py` 中注册的 source 输出列元数据
- `datapreparation/utils/gee/sources.py` 中注册的 source 影像构图逻辑

### 输出

- Google Drive: `DRIVE_FOLDER` 下若干 CSV 文件, 每个文件对应一个 chunk task
- 本地进度表: `data/.logs/step6_progress.csv`
  - append-only
  - 用于断点续传、失败重试、orphan task 对账

### 副作用

- 提交 GEE batch task(消耗用户 GEE batch task quota 和 EECU)
- 在指定 Drive folder 下产生 CSV(占用 Drive 空间, 由用户手动清理)
- 轮询 operations API(消耗 GEE request quota)

## 3. 关键概念

| 术语 | 含义 |
|---|---|
| `tile` | 全球固定划分的空间单元, 每个 tile 唯一对应一个 UTM EPSG |
| `chunk` | 最小工作单元 = `(tile, year, source_names, batch_idx)` |
| `source` | 一个字符串名称, 由 `sources.py` 映射到具体 `ee.Image` 构图逻辑 |
| `source_names` | 本次 composite 导出的 source 名称元组, 按配置顺序拼接 bands |
| `task` | 一个 GEE batch export job |
| `operation_name` | operations API 使用的长名称, 例如 `projects/.../operations/...` |
| `partition_version` | tile 划分配置指纹, 用于检测 progress 表是否兼容 |

## 4. 总体架构

```text
              ┌────────────────────────────────────┐
              │  本地: scheduler 主循环             │
              │  ┌──────────────────────────────┐  │
              │  │ 1. pandas 读取 parquet        │  │
              │  │ 2. 构造 tile / chunk          │  │
              │  │ 3. 提交: 补足并发槽            │  │
              │  │ 4. 轮询: 按 operation_name 查   │  │
              │  │ 5. 记录: append progress event │  │
              │  │ 6. 重试: 终态失败后重提         │  │
              │  └────────────┬─────────────────┘  │
              │               │ 状态读写            │
              │               ▼                    │
              │  data/.logs/step6_progress.csv     │
              └──────┬─────────────────────────────┘
                     │
        提交任务      │     查询状态
                     ▼
              ┌────────────────────────────┐
              │  GEE batch task queue       │
              │  - sources.py 构造 ee.Image │
              │  - reduceRegions            │
              │  - Export.table.toDrive     │
              └────────┬────────────────────┘
                       │  CSV table export
                       ▼
              ┌────────────────────────────┐
              │  Google Drive               │
              │  DRIVE_FOLDER/*.csv         │
              └────────────────────────────┘
                       ▲
                       │ 用户手动下载(不在本流水线职责内)
```

## 5. 瓦片划分(P3 tile 方案 / P4 fingerprint)

每个 tile 由三元组 `(utm_epsg, lat_floor, lon_floor)` 唯一标识:

- `utm_epsg`: 根据 tile 中心点经纬度按 UTM zone 推导(北半球 `326xx`, 南半球 `327xx`)
- `lat_floor`: 纬度向下取整(1 度步长)
- `lon_floor`: 经度向下取整(1 度步长)

`tile_id` 字符串:

```text
UTM{utm_epsg}_{lat_tag}_{lon_tag}
例: UTM32632_n031_e107
```

其中 `lat_tag = "n031"` / `"s015"`, `lon_tag = "e107"` / `"w073"`.

约束:

- 默认 tile 大小为 `1 x 1` 度.
- `partition_version = sha1("p4:utm_x:tile=...:utm_min=...:utm_max=...:batch=...:sources=...")`.
- 用户改变 tile 大小、UTM 纬度范围或 tile id 规则时, version 必须变化.
- 用户改变 `BATCH_SIZE` 或 `SOURCE_NAMES` 时, version 也必须变化, 因为 chunk 点集或输出契约会变化.
- 启动时发现已有 progress 使用不同 version, 直接退出.
- UTM 适用纬度范围 `[-80, 84]` 之外的点在输入读取阶段丢弃并写入日志摘要.

## 6. source image 设计

### 6.1 单模块公共 API

所有 source 影像构图逻辑都放在:

```text
datapreparation/utils/gee/sources.py
```

公开 API 保持简单:

```python
def build_source_image(
    source_name: str,
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    """按 source_name 返回已重命名 band 的 ee.Image。"""

def build_composite_image(
    source_names: Sequence[str],
    *,
    year: int,
    tile_geometry: ee.Geometry,
    projection: ee.Projection,
) -> ee.Image:
    """按 source_names 顺序拼接多个 source image。"""
```

约束:

- 不使用额外 package 分层, 不拆成一源一文件.
- `sources.py` 对外只暴露 `build_source_image()` 和 `build_composite_image()`.
- source 输出列元数据由 `schema.py` 管理, `sources.py` 内部构图必须与该元数据保持一致.
- 静态数据源可以忽略 `year`, 但函数签名保持一致.
- 缺数据区域保留 GEE mask / null, Drive CSV 中应表现为空 cell, 避免把真实 0 和缺失值混淆.
- 当影像集合完全为空且需要保留 band schema 时, 可使用全 mask fallback image, 但不能用常量 0 填充输出值.

### 6.2 默认 source 列表

| name | 数据集 | 输出列 | 时间逻辑 |
|---|---|---|---|
| `GSE` | `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` | `A00`-`A63` | 上一年 12-01 至本年 12-01 |
| `LandsatEVI` | `LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI` | `EVI` | 当年全年 95th percentile |
| `LandsatBAI` | `LANDSAT/COMPOSITES/C02/T1_L2_8DAY_BAI` | `BAI` | 当年全年 95th percentile |
| `DynamicWorld` | `GOOGLE/DYNAMICWORLD/V1` | `LAND` | 当年全年 mode |
| `DEM` | `USGS/SRTMGL1_003` | `DEM`, `SLOPE`, `ASPECT` | 静态 |

### 6.3 source 规则

- `source_name` 全局唯一, 参与 source 校验和 band schema; 进度表中的 `source_name` 可用 `Composite` 表示多源合并导出.
- `build_source_image()` 内部完成 `filterDate`、`filterBounds`、reduce、rename、dtype cast.
- source 名称和输出列校验集中在 `schema.py` 和 `config.py`, 不分散到调度层.

## 7. 任务粒度、命名与导出

### 7.1 `chunk_id`

```text
chunk_id = "{tile_id}_{year}_Composite_b{batch_idx:03d}"
例: UTM32632_n031_e107_2022_Composite_b000
```

### 7.2 batch 切分

每个 `(tile, year)` 内的点按 `id` 排序后切片:

- 点数不超过 `BATCH_SIZE`: 只产生 `b000`
- 点数超过 `BATCH_SIZE`: 产生 `b000`, `b001`, ...
- 同一个 chunk 按 `SOURCE_NAMES` 顺序一次性拼接多源 band, 输出一个 composite CSV

### 7.3 Drive 文件名

```text
{chunk_id}_r{retry_count}.csv
例: UTM32632_n031_e107_2022_Composite_b000_r0.csv
```

`fileNamePrefix` 不包含 `.csv` 后缀:

```text
{chunk_id}_r{retry_count}
```

### 7.4 task description

`description` 与不带扩展名的文件名一致:

```text
UTM32632_n031_e107_2022_Composite_b000_r0
```

### 7.5 导出 selectors

Drive CSV 的列顺序固定为:

```python
selectors = ["id", "year", *output_columns_for_sources(source_names)]
```

## 8. 提交流程

`exporter.py` 只定义 Drive 提交路径:

```python
def submit_drive_export(
    *,
    chunk: Chunk,
    config: RunConfig,
) -> SubmittedTask:
    """构造点集、采样影像、提交 Export.table.toDrive, 返回 task_id / operation_name。"""
```

采样伪代码:

```python
def build_sampled_feature_collection(*, chunk: Chunk, config: RunConfig) -> ee.FeatureCollection:
    points_fc = build_points_feature_collection(
        chunk.points_df,
        id_col="id",
        latitude_col="lat",
        longitude_col="lon",
        feature_year=chunk.year,
    )
    tile_geometry = build_tile_geometry(chunk.tile)
    projection = ee.Projection(f"EPSG:{chunk.tile.utm_epsg}").atScale(config.sample_scale)
    image = build_composite_image(
        chunk.source_names,
        year=chunk.year,
        tile_geometry=tile_geometry,
        projection=projection,
    )
    return image.reduceRegions(
        collection=points_fc,
        reducer=ee.Reducer.first(),
        scale=config.sample_scale,
        crs=f"EPSG:{chunk.tile.utm_epsg}",
        tileScale=config.tile_scale,
        maxPixelsPerRegion=config.max_pixels_per_region,
    )
```

Drive 提交伪代码:

```python
def submit_drive_export(*, chunk: Chunk, config: RunConfig) -> SubmittedTask:
    collection = build_sampled_feature_collection(chunk=chunk, config=config)
    task = ee.batch.Export.table.toDrive(
        collection=collection,
        description=chunk.task_description,
        folder=config.drive_folder,
        fileNamePrefix=chunk.file_name_prefix,
        fileFormat="CSV",
        selectors=["id", "year", *output_columns_for_sources(chunk.source_names)],
        priority=config.export_priority,
    )
    task.start()
    return extract_submitted_task(
        task=task,
        destination_uri=f"drive://{config.drive_folder}/{chunk.file_name_prefix}.csv",
    )
```

## 9. 任务生命周期 / 状态机

本地内部状态:

```text
NEW -> SUBMITTED -> RUNNING -> SUCCEEDED
                    ├-------> FAILED -> NEW 或 PERMANENT_FAILED
                    └-------> CANCELLED
```

说明:

- `SUBMITTED`: operation 已创建, 但尚未真正运行或仍处于排队状态
- `RUNNING`: operation 正在运行
- `SUCCEEDED`: 终态, 表示 GEE 任务完成, Drive 侧应出现目标 CSV
- `FAILED`: GEE 终态失败或提交阶段异常; 若 `retry_count < RETRY_BUDGET`, 客户端重提
- `CANCELLED`: 用户或系统取消后的终态, 默认不自动重提
- `PERMANENT_FAILED`: 客户端重试预算耗尽后的终态

轮询 / 对账时的网络、429、5xx、deadline、quota 等 transient 查询异常不代表服务端任务失败:

- 先在内存中记录每个 chunk 的连续 transient 次数, 不立即追加 `FAILED`.
- 达到 `POLL_TRANSIENT_RETRY_LIMIT` 后才升级为 `FAILED`, 并写明 `"poll exceeded transient retry budget: ..."`。
- `FAILED -> NEW` 会写入 `next_retry_at`, 调度器只在该时间到达后重新提交, 避免短时间重试风暴。

## 10. 进度表 schema

`data/.logs/step6_progress.csv` 是 append-only event log. 每次状态切换写一行;
查询当前状态时按 `chunk_id` 取最新一行.

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunk_id` | string | 见 §7.1 |
| `tile_id` | string | |
| `utm_epsg` | int32 | |
| `year` | int16 | |
| `source_name` | string | 单源名称或 `Composite` |
| `batch_idx` | int16 | |
| `num_points` | int32 | |
| `task_description` | string | GEE task description |
| `task_id` | string | GEE task id; NEW 状态下为空 |
| `operation_name` | string | `ee.data.getOperation()` 使用的名称 |
| `drive_folder` | string | 本次导出的 Drive folder |
| `drive_filename` | string | 含 `.csv` 后缀 |
| `destination_uri` | string | 例如 `drive://gee_step6/<file>.csv` |
| `status` | string | `NEW` / `SUBMITTED` / `RUNNING` / `SUCCEEDED` / `FAILED` / `CANCELLED` / `PERMANENT_FAILED` |
| `retry_count` | int8 | client-side 重提次数 |
| `next_retry_at` | string | UTC ISO; 为空表示可立即提交, 非空表示重试退避截止时间 |
| `submitted_at` | string | UTC ISO |
| `last_polled_at` | string | UTC ISO |
| `error_message` | string | 失败原因 |
| `partition_version` | string | 见 §5 |
| `event_timestamp` | string | UTC ISO, 本行 append 时刻 |

## 11. 调度主循环

```python
def run_scheduler(config: RunConfig) -> None:
    initialize_ee(config)

    progress = ProgressStore.load(config.progress_log_path)
    progress.assert_partition_version_consistent(config.partition_version)

    points_df = read_input_points(config)
    chunks = build_chunks(points_df=points_df, source_names=config.source_names, config=config)

    reconcile_in_flight_tasks(progress=progress, config=config)

    orphan_chunk_ids = progress.in_flight_chunk_ids() - {chunk.chunk_id for chunk in chunks}

    while True:
        latest = progress.latest_by_chunk_ids({chunk.chunk_id for chunk in chunks} | orphan_chunk_ids)
        if all_chunks_terminal(chunks=chunks, orphan_chunk_ids=orphan_chunk_ids, latest=latest):
            break

        poll_in_flight_chunks(progress=progress, latest=latest, config=config)
        # orphan chunk 只轮询到终态, 不重试、不重新提交
        current_latest = {
            chunk_id: event for chunk_id, event in latest.items()
            if chunk_id not in orphan_chunk_ids
        }
        reschedule_failed_chunks(progress=progress, latest=current_latest, config=config)
        submit_pending_chunks(
            progress=progress,
            chunks=chunks,
            latest=current_latest,
            config=config,
        )
        sleep(config.poll_interval_seconds)

    log_summary(progress=progress, chunks=chunks)
```

提交策略:

- 不开本地多线程.
- 每轮先轮询再提交, 减少对已结束任务的误判.
- `active_count = SUBMITTED + RUNNING`.
- `slots = max(0, config.max_concurrent_tasks - active_count)`.
- 默认 `MAX_CONCURRENT_TASKS = 2`, 用户确认项目 quota 更高后再调大.

## 12. 断点续传与 orphan task 对账

启动时步骤:

1. 读取 `progress.csv` 全表.
2. 校验 `partition_version`; 若和本次配置不同, 直接报错退出.
3. 对仍处于 `SUBMITTED` / `RUNNING` 的 chunk:
   - 优先使用已记录的 `operation_name` 调 `ee.data.getOperation(operation_name)`;
   - 若 operation 已结束, append 对应终态;
   - 若仍在等待或运行, append 或维持 `SUBMITTED` / `RUNNING`.
4. 对提交后崩溃、progress 缺少 `operation_name` 的记录:
   - 用 `ee.data.listOperations(limit=...)` 拉取近期 operations;
   - 按 `task_description` 匹配本地 chunk;
   - 找到后补齐 `task_id`、`operation_name`、`status`.
5. 如果找不到 operation, 或 description 匹配存在歧义:
   - 保持原 `SUBMITTED` / `RUNNING` 状态, 继续后续轮询, 不立即写 `FAILED`;
   - 日志写明 `operation_not_found_during_*` 或 `operation_description_ambiguous_during_*`;
   - 这样可以避免 bounded operations list 漏扫时重复提交仍在服务端运行的任务。
6. 如果 progress 中存在本次 `year_list` / `source_names` 不再生成的 in-flight chunk:
   - 作为 orphan chunk 继续按 `operation_name` 轮询到 `SUCCEEDED` / `FAILED` / `CANCELLED`;
   - 不执行 `FAILED -> NEW` 重试, 也不重新提交, 避免历史任务重复消耗 quota.

## 13. 配置参数与 RunConfig 校验

主入口 `datapreparation/step6_fetch_GEE.py` 顶部的 `STEP6_USER_CONSTANTS` 放用户可改参数. 遵循仓库规则:
不加命令行参数; 可配置常量不硬编码在函数体内.

| `STEP6_USER_CONSTANTS` key | 默认 | 含义 |
|---|---|---|
| `input_path` | `data/GBIF_format` | 输入目录 |
| `parquet_file_pattern` | `*.parquet` | pandas 读取文件 glob |
| `index_column` | `id` | 唯一键列 |
| `year_column` | `year` | 年份列 |
| `latitude_column` | `decimalLatitude` | 纬度列 |
| `longitude_column` | `decimalLongitude` | 经度列 |
| `year_list` | `[2023]` | 要处理的年份 |
| `source_names` | `["GSE", "LandsatEVI", "LandsatBAI", "DynamicWorld", "DEM"]` | 要运行的 source |
| `batch_size` | `5000` | 单 chunk 最大点数 |
| `max_concurrent_tasks` | `2` | 保守默认; 按项目 quota 调整 |
| `poll_interval_seconds` | `60` | 主循环间隔 |
| `submit_sleep_seconds` | `1` | 连续提交之间的短暂停顿 |
| `retry_budget` | `3` | terminal failure 后的 client-side 重提次数 |
| `poll_transient_retry_limit` | `10` | 单个 chunk 连续 transient 轮询错误升级为 FAILED 前的次数 |
| `poll_transient_backoff_seconds` | `5.0` | transient 轮询错误后的本地等待秒数 |
| `operations_list_limit` | `500` | `ee.data.listOperations` / cloud operations list 的单次上限 |
| `dedup_on_id` | `True` | 是否按 `id` 保留首条记录并丢弃重复点 |
| `tile_size_degrees` | `1.0` | tile 大小, 影响 `partition_version` |
| `utm_latitude_min` / `utm_latitude_max` | `-80.0` / `84.0` | UTM 适用纬度范围 |
| `sample_scale` | `10` | `reduceRegions` scale, 单位米 |
| `tile_scale` | `4` | `reduceRegions` `tileScale` |
| `max_pixels_per_region` | `None` | `reduceRegions` guardrail |
| `drive_folder` | `gee_step6` | `Export.table.toDrive` 目标 folder 名 |
| `export_priority` | `100` | GEE batch task priority |
| `gee_project` | `mygee-459107` | `ee.Initialize(project=...)` |
| `gee_proxy` | `http://localhost:7890` | 可选 HTTP 代理; 空字符串表示不设置 |
| `log_directory` | `data/.logs` | Step6 日志目录 |
| `step6_log_filename` | `step6.log` | 运行日志文件名 |
| `progress_log_filename` | `step6_progress.csv` | append-only 进度表文件名 |

所有参数通过 Pydantic `RunConfig` 校验, 并且要明确覆盖用户在 `step6_fetch_GEE.py`
顶部 `STEP6_USER_CONSTANTS` 中定义的常量:

- `input_path` 存在且至少匹配到一个 parquet 文件
- `year_list` 非空, 元素为整数, 且去重后仍非空
- `index_column`、`year_column`、`latitude_column`、`longitude_column` 非空且互不冲突
- `source_names` 非空, 且全部存在于 `schema.py` 的 source 定义中
- 每个 `source_names` 项都能在 `schema.py` 中找到输出列定义
- `drive_folder` 非空
- `batch_size`、`max_concurrent_tasks`、`poll_interval_seconds`、`submit_sleep_seconds`、
  `retry_budget` 为正数
- `operations_list_limit` 为正数; `poll_transient_retry_limit` 和 `poll_transient_backoff_seconds` 不小于 0
- `gee_project` 非空; `gee_proxy` 允许为空

## 14. `.py` 模块安排

```text
datapreparation/
├── __main__.py
├── step6_fetch_GEE.py
└── utils/
    └── gee/
        ├── __init__.py
        ├── _helpers.py
        ├── _logging.py
        ├── client.py
        ├── config.py
        ├── models.py
        ├── schema.py
        ├── input.py
        ├── partition.py
        ├── feature_collection.py
        ├── sources.py
        ├── exporter.py
        ├── task_api.py
        ├── operations.py  # 兼容旧导入路径
        ├── progress.py
        └── scheduler.py
```

约束:

- 子模块统一放到 `datapreparation/utils/gee/`.
- 目录保持浅层, 不再新增额外嵌套目录.
- 每个 `datapreparation/` 模块都要有顶部中文说明块, 修改后保持与实际功能一致.

### 14.1 `step6_fetch_GEE.py`

职责: 主入口, 只放 `STEP6_USER_CONSTANTS`、`build_config()`、日志配置和 `main()`.

推荐运行方式:

```bash
conda run -n mapping python datapreparation/step6_fetch_GEE.py
```

包入口 `python -m datapreparation` 也会转发到 Step6.

```python
def build_config() -> RunConfig: ...
def main() -> None: ...
```

### 14.2 `client.py`

职责: GEE 初始化、代理设置、认证入口.

```python
def configure_proxy(proxy_url: str | None) -> None: ...
def initialize_ee(config: RunConfig) -> None: ...
```

### 14.3 `config.py`

职责: Pydantic 配置模型和 `partition_version` 计算.

```python
class ColumnConfig(BaseModel):
    index: str
    year: str
    latitude: str
    longitude: str


class RunConfig(BaseModel):
    input_path: Path
    parquet_file_pattern: str
    columns: ColumnConfig
    year_list: tuple[int, ...]
    source_names: tuple[str, ...]
    batch_size: int
    max_concurrent_tasks: int
    poll_interval_seconds: int
    submit_sleep_seconds: int
    retry_budget: int
    tile_size_degrees: float
    utm_latitude_min: float
    utm_latitude_max: float
    sample_scale: int
    tile_scale: int
    max_pixels_per_region: int | None
    drive_folder: str
    export_priority: int
    gee_project: str
    gee_proxy: str | None
    progress_log_path: Path
    poll_transient_retry_limit: int
    poll_transient_backoff_seconds: float
    operations_list_limit: int
    dedup_on_id: bool
    partition_version: str
```

```python
def compute_partition_version(...) -> str: ...
```

### 14.4 `models.py`

职责: 跨模块共享的轻量数据结构.

```python
@dataclass(frozen=True)
class Tile: ...


@dataclass(frozen=True)
class Chunk: ...


@dataclass(frozen=True)
class SubmittedTask: ...


@dataclass(frozen=True)
class ProgressEvent: ...


TaskStatus = Literal[
    "NEW",
    "SUBMITTED",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "PERMANENT_FAILED",
]
```

### 14.5 `input.py`

职责: 用 pandas 读取 GBIF parquet, 做输入列、年份、纬度范围和基础类型清洗.

```python
def read_input_points(config: RunConfig) -> pd.DataFrame: ...
def validate_required_columns(df: pd.DataFrame, columns: ColumnConfig) -> None: ...
def normalize_point_columns(df: pd.DataFrame, columns: ColumnConfig) -> pd.DataFrame: ...
def filter_years_and_utm_latitudes(df: pd.DataFrame, config: RunConfig) -> pd.DataFrame: ...
```

### 14.6 `schema.py`

职责: 管理 source 名称、输出列和 CSV selectors, 不构造 GEE image.

```python
SOURCE_OUTPUT_COLUMNS: Mapping[str, tuple[str, ...]]


def list_supported_sources() -> tuple[str, ...]: ...
def output_columns_for_source(source_name: str) -> tuple[str, ...]: ...
def selectors_for_source(source_name: str) -> list[str]: ...
def selectors_for_sources(source_names: Sequence[str]) -> list[str]: ...
def validate_source_names(source_names: Sequence[str]) -> tuple[str, ...]: ...
```

### 14.7 `partition.py`

职责: UTM 推导、tile id 构造、chunk 构造.

```python
def utm_epsg_for_lonlat(lon: float, lat: float) -> int: ...
def tile_for_lonlat(lon: float, lat: float, tile_size_degrees: float) -> Tile: ...
def format_tile_id(utm_epsg: int, lat_floor: int, lon_floor: int) -> str: ...
def parse_tile_id(tile_id: str, *, tile_size_degrees: float) -> Tile: ...
def build_tile_geometry(tile: Tile) -> ee.Geometry: ...
def build_chunks(*, points_df: pd.DataFrame, source_names: Sequence[str], config: RunConfig) -> list[Chunk]: ...
```

### 14.8 `feature_collection.py`

职责: 把本地点表转换成 GEE `FeatureCollection`.

```python
def build_points_feature_collection(
    points_df: pd.DataFrame,
    *,
    id_col: str = "id",
    latitude_col: str = "lat",
    longitude_col: str = "lon",
    feature_year: int | None = None,
) -> ee.FeatureCollection: ...
```

### 14.9 `sources.py`

职责: 所有 source 影像构图逻辑集中在一个模块内.

```python
def build_source_image(source_name: str, *, year: int, tile_geometry: ee.Geometry, projection: ee.Projection) -> ee.Image: ...
def build_composite_image(source_names: Sequence[str], *, year: int, tile_geometry: ee.Geometry, projection: ee.Projection) -> ee.Image: ...
```

约束: source 专用构图函数都保持模块私有.

### 14.10 `exporter.py`

职责: 构造采样 `FeatureCollection` 并提交 Drive 导出任务.

```python
def build_sampled_feature_collection(*, chunk: Chunk, config: RunConfig) -> ee.FeatureCollection: ...
def submit_drive_export(*, chunk: Chunk, config: RunConfig) -> SubmittedTask: ...
```

### 14.11 `task_api.py`

职责: 封装 task / operations API 调用、状态翻译、transient 查询错误分类和提交结果提取.

```python
def get_operation(operation_name: str) -> dict[str, object]: ...
def list_operations(limit: int) -> list[dict[str, object]]: ...
def translate_operation_status(operation: Mapping[str, object]) -> tuple[TaskStatus, str]: ...
def extract_submitted_task(task: ee.batch.Task, destination_uri: str) -> SubmittedTask: ...
```

`operations.py` 仅保留为旧导入路径兼容层.

### 14.12 `progress.py`

职责: append-only progress 表读写、当前状态查询、状态机辅助.

```python
class ProgressStore:
    @classmethod
    def load(cls, path: Path) -> "ProgressStore": ...
    def append_event(...) -> None: ...
    def latest_by_chunk(self, chunks: Sequence[Chunk]) -> dict[str, ProgressEvent]: ...
    def latest_by_chunk_ids(self, chunk_ids: Collection[str]) -> dict[str, ProgressEvent]: ...
    def in_flight_chunk_ids(self) -> set[str]: ...
    def assert_partition_version_consistent(self, partition_version: str) -> None: ...


def is_terminal(status: TaskStatus) -> bool: ...
def should_retry(event: ProgressEvent, config: RunConfig) -> bool: ...
```

### 14.13 `scheduler.py`

职责: 调度主循环、提交、轮询、重试、摘要日志.

```python
def run_scheduler(config: RunConfig) -> None: ...
def reconcile_in_flight_tasks(*, progress: ProgressStore, config: RunConfig) -> None: ...
def poll_in_flight_chunks(*, progress: ProgressStore, latest: Mapping[str, ProgressEvent], config: RunConfig) -> None: ...
def reschedule_failed_chunks(*, progress: ProgressStore, latest: Mapping[str, ProgressEvent], config: RunConfig) -> None: ...
def submit_pending_chunks(*, progress: ProgressStore, chunks: Sequence[Chunk], latest: Mapping[str, ProgressEvent], config: RunConfig) -> None: ...
def all_chunks_terminal(*, chunks: Sequence[Chunk], orphan_chunk_ids: set[str], latest: Mapping[str, ProgressEvent]) -> bool: ...
def log_summary(*, progress: ProgressStore, chunks: Sequence[Chunk]) -> None: ...
```

## 15. 共享 API 边界

| API | 所在模块 | 被谁调用 | 稳定约束 |
|---|---|---|---|
| `RunConfig` | `config.py` | 全部模块 | 所有运行参数都从这里传递 |
| `read_input_points()` | `input.py` | `scheduler.py` | 本地 parquet 读取统一走 pandas |
| `build_chunks()` | `partition.py` | `scheduler.py` | 输入点到 chunk 的唯一入口 |
| `build_source_image()` | `sources.py` | `exporter.py` | 所有 source 构图都集中在一个模块 |
| `output_columns_for_source()` / `selectors_for_sources()` | `schema.py` | `exporter.py`, `config.py` | selectors 与 band 命名的唯一来源 |
| `validate_source_names()` | `schema.py` | `config.py` | Pydantic 校验用户配置的 source 名称 |
| `submit_drive_export()` | `exporter.py` | `scheduler.py` | scheduler 不直接拼装导出任务 |
| `ProgressStore` | `progress.py` | `scheduler.py` | 只追加, 不原地改写历史状态 |
| `translate_operation_status()` | `task_api.py` | `scheduler.py` | GEE 状态映射集中维护 |

禁止事项:

- `scheduler.py` 不直接调用 `ee.batch.Export.table.toDrive`.
- `sources.py` 不读本地 parquet、不写 progress、不提交 task.
- `sources.py` 不对外暴露 source 专用函数或元数据 helper; 公开 source API 只有 `build_source_image()` / `build_composite_image()`.
- `step6_fetch_GEE.py` 不承载业务逻辑.
- 不从其他模块读取可变文件级变量; 配置都通过 `RunConfig` 显式传入.

## 16. 验证 / 验收标准

### 16.1 本地静态检查

所有新 Python 文件完成后运行:

```bash
conda run -n mapping python -m ruff check datapreparation/step6_fetch_GEE.py datapreparation/utils/gee
conda run -n mapping python -m py_compile datapreparation/step6_fetch_GEE.py datapreparation/utils/gee/*.py
```

### 16.2 单元级验证

优先覆盖不依赖 GEE 网络的纯函数或轻量校验:

- `RunConfig` 对用户常量的校验
- `read_input_points()`
- `utm_epsg_for_lonlat()`
- `format_tile_id()` / `parse_tile_id()`
- `build_chunks()`
- `output_columns_for_source()` / `validate_source_names()`
- `ProgressStore.latest_by_chunk()`
- `should_retry()`
- `translate_operation_status()`

测试命令必须使用:

```bash
conda run -n mapping python -m pytest tests/<step6_test_file>.py
```

### 16.3 小规模 GEE 冒烟测试

1. 准备只含约 50 个点、只跑 1 年、只用 `DEM` source 的小输入.
2. 设置 `MAX_CONCURRENT_TASKS = 1`.
3. 启动 `step6_fetch_GEE.py`, 确认:
   - `progress.csv` 出现 `NEW -> SUBMITTED -> RUNNING -> SUCCEEDED` 或 `NEW -> SUBMITTED -> SUCCEEDED`
   - GEE 控制台能看到 task
   - Drive 上出现命名规范的 `.csv`
   - CSV 没有被转换成 XLSX
   - 行数等于输入点数
   - 列顺序为 `id`、`year` + `output_columns_for_sources(source_names)`
4. 中途 Ctrl-C 终止并重启, 确认:
   - 启动时按 `operation_name` 对齐 `SUBMITTED` / `RUNNING` 状态
   - 不重复提交已经 `SUCCEEDED` 的 chunk

### 16.4 错误处理验证

1. 故意传入未知 `source_name`:
   - 期望: `RunConfig` 或 `build_source_image()` 直接报错, 不提交任务.
2. 故意让某个 source 的构图逻辑抛异常:
   - 期望: 状态走 `NEW -> FAILED -> NEW`, 直到预算耗尽后 `PERMANENT_FAILED`.
3. 在 GEE 控制台手动取消一个运行中任务:
   - 期望: 本地记录 `CANCELLED`, 默认不自动重提.
4. 修改 tile 配置导致 `partition_version` 变化:
   - 期望: 启动直接报错退出, 旧 `progress.csv` 不被污染.

### 16.5 配额检查

- 默认只观察 `MAX_CONCURRENT_TASKS = 1` 或 `2`.
- 不把 `50` 写成默认并发或验收目标.
- 如 submit 或 poll 触发 429, 降低并发并增大 `POLL_INTERVAL_SECONDS` 或 `SUBMIT_SLEEP_SECONDS`.

### 16.6 真实长稳运行验收

本阶段不能只依赖 mock、单元测试或本地构图检查。验收通过必须同时满足:

1. 通过 `datapreparation/step6_fetch_GEE.py` 的配置构建和调度代码路径真实提交 GEE Drive export。
2. 如果用户当前要求正式运行, 必须以 `datapreparation/step6_fetch_GEE.py` 中的官方生产配置为准；除非仓库内有更强证据, 不得改用缩小后的 smoke 输入替代。
3. 对本次正式运行, 输入必须来自真实 `data/GBIF_format` parquet 数据, 且 `BATCH_SIZE=5000`。
4. 先前用于冒烟或 soak 的隔离样本、缩小 source、缩小 batch、复制点样本等运行, 只能作为预生产证据, 不能替代本节正式验收。
5. 不要求把 Drive CSV 下载到本地；以 progress CSV 中记录的 `SUCCEEDED` 和 Drive CSV destination 作为真实导出证据。
6. 调度或测试进程连续运行足够长时间；当前用户验收要求为超过 30 分钟，长期生产 soak 可延长到 1 小时以上。
7. 运行期间允许偶发的提交、轮询、配额或网络错误，但不能出现连续数十次失败、长时间没有新的 `SUCCEEDED` 记录，或进程崩溃。
8. 如果 live run 出现持续失败或长时间没有成功导出，必须先定位根因，再做最小修正并重新运行，直到满足以上条件。

## 17. 风险与备注

- Drive folder 不是路径语义; 正式运行前要确认名称唯一.
- 用户 Drive 设置可能把 CSV 转成 XLSX; 验收时必须检查实际文件格式.
- GEE quota 需要保守起步, 不要预设高并发.
- `operation_name` 的提取方式必须用真实 `ee.batch.Task` 行为验证.
- 极大输入量下, pandas 读 parquet 可能带来本地内存压力; 需要只选必需列并尽早筛年份.
- `User memory limit exceeded` / `Computation timed out` 可通过调低 `BATCH_SIZE`、调大 `TILE_SCALE`、缩小 tile 或拆 source 排查.
- step7 仍需单独设计 Drive CSV 下载后的整理与合并流程.

## 18. 实施顺序建议

1. `config.py` + `models.py`
   - 先固定共享类型和 Pydantic 校验边界.
2. `schema.py`
   - 固定 source 名称、输出列、selectors 和 source 名称校验.
3. `input.py` + `partition.py`
   - 完成 pandas 输入读取、tile 推导、chunk 构造.
4. `sources.py`
   - 先用 `DEM` 打通单模块 source builder.
5. `feature_collection.py` + `exporter.py`
   - 实现点集上传、采样、Drive 导出.
6. `task_api.py`
   - 封装 `task_id` / `operation_name` 提取和状态翻译.
7. `progress.py`
   - 实现 append-only progress、latest 状态、`partition_version` 校验.
8. `scheduler.py`
   - 实现主循环、轮询、重试、orphan 对账.
9. `step6_fetch_GEE.py`
   - 接入顶部常量、`build_config()`、`main()`.
10. 补齐其余 source 逻辑
   - `GSE`、`LandsatEVI`、`LandsatBAI`、`DynamicWorld`.
11. 冒烟测试与配额调参
   - 先 `DEM + 50 points + 1 year + MAX_CONCURRENT_TASKS=1`, 通过后再扩大.

每一步完成后运行对应的 `conda run -n mapping ...` 静态检查或测试, 不使用系统 Python.
