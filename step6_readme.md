# Step6 GEEcrawler 设计说明

## 1. 目标

Step6 使用 Google Earth Engine 对点位进行环境变量采样。通用爬取逻辑集中在
`datapreparation.gee.GEEcrawler` 中，项目级输入读取和 Earth Engine 影像构建由
`datapreparation/step6_fetch_GEE.py` 与 `datapreparation/step6_gee_sources.py`
负责。

核心边界：

- `GEEcrawler` 只接受已经加载到内存中的 `pandas.DataFrame`。
- `GEEcrawler` 只关心点位爬取必需的 3 个字段：index、latitude、longitude。
- 用户指定哪 3 列分别承担这 3 个角色。
- 传给 GEE 的点位属性只保留这 3 列，列名保留用户原始 DataFrame 列名。
- `image_builder` 返回的 `ee.Image` 有多少个 band，采样结果就包含多少个 band。
- `GEEcrawler` 不检查、不声明、不重命名、不排序 `ee.Image` 的 band 名。
- Drive CSV 导出不传 `selectors`，让 Earth Engine 导出全部属性。
- parquet 目录读取只属于 `step6_fetch_GEE.py` 的私有 helper，不属于 `datapreparation.gee`。
- 不使用命令行参数；用户可调项放在模块级常量或 `GEEcrawler` 参数中。

## 2. 包职责

### 2.1 `datapreparation.gee`

`datapreparation.gee` 是通用 GEE 点位采样包，负责：

- 校验 crawler 配置。
- 清洗和筛选用户传入的点位 DataFrame。
- 按 UTM tile 和 batch 切分点位。
- 构造 GEE `FeatureCollection`。
- 调用外部 `image_builder` 生成待采样 `ee.Image`。
- 对 image 执行 `reduceRegions()`。
- 提交 Google Drive CSV 导出任务。
- 维护 append-only progress CSV。
- 轮询任务状态、处理重试、输出运行摘要。

`datapreparation.gee` 不负责：

- 读取 parquet、CSV、数据库或其他本地输入文件。
- 发现 `data/GBIF_format` 目录。
- 选择 Earth Engine 数据集。
- 定义 source registry。
- 推断或校验 `ee.Image` band schema。
- 指定 Drive CSV 的 selectors。

### 2.2 `datapreparation/step6_fetch_GEE.py`

`step6_fetch_GEE.py` 是项目入口脚本，负责：

- 维护用户可改模块级常量。
- 从 `data/GBIF_format` 目录读取 parquet 点位输入。
- 只读取用户指定的 3 个点位列。
- 将项目级年份参数绑定到 `build_step6_image()`。
- 实例化 `GEEcrawler`。
- 调用 `crawler.run()`。

parquet 读取逻辑放在脚本私有 helper 中，例如：

```python
def _load_parquet_points_from_directory(
    *,
    input_dir: Path,
    parquet_file_pattern: str,
    columns: tuple[str, str, str],
) -> pd.DataFrame:
    ...
```

该 helper 只做输入来源适配：

- 只支持目录 + pattern。
- 按文件名排序读取匹配的 parquet 文件。
- 只读取 3 个指定列。
- 合并后返回保留原始列名的 `pandas.DataFrame`。
- 如果目录下没有匹配文件，直接报错。
- 不做年份过滤、坐标过滤、去重或列重命名。

### 2.3 `datapreparation/step6_gee_sources.py`

`step6_gee_sources.py` 是项目级 Earth Engine source 模块，负责：

- 定义符合 `ImageBuilder` 协议的影像构建函数。
- 选择 Earth Engine 数据集。
- 设置筛选规则、band 选择、band 命名和类型转换。
- 返回一个 `ee.Image`。

`datapreparation.gee` 不导入此模块；只有项目脚本导入它。

## 3. Public API

### 3.1 `GEEcrawler`

`GEEcrawler` 从包级 API 暴露：

```python
from datapreparation.gee import GEEcrawler
```

推荐构造器：

```python
class GEEcrawler:
    def __init__(
        self,
        *,
        image_builder: ImageBuilder,
        crawl_name: str,
        input_df: pd.DataFrame,
        gee_project: str,
        index_column: str = "id",
        latitude_column: str = "decimalLatitude",
        longitude_column: str = "decimalLongitude",
        batch_size: int = 5000,
        tile_size_degrees: float = 1.0,
        utm_latitude_min: float = -80.0,
        utm_latitude_max: float = 84.0,
        sample_scale: int = 10,
        max_pixels_per_region: int | None = None,
        drive_folder: str = "gee_step6",
        progress_log_path: Path | str = Path("data/.logs/step6_progress.csv"),
        log_path: Path | str = Path("data/.logs/step6.log"),
        gee_proxy: str | None = None,
        dedup_on_index: bool = True,
    ) -> None:
        ...

    def run(
        self,
        *,
        max_concurrent_tasks: int,
        tile_scale: int = 4,
    ) -> None:
        ...
```

构造器固定 crawler 契约和输出位置；`run()` 只暴露运行期控制项。

构造器参数分工：

- `image_builder`：外部影像构建函数。
- `crawl_name`：爬取配方和 chunk 命名标识。
- `input_df`：用户已经加载好的 pandas DataFrame。
- `index_column`、`latitude_column`、`longitude_column`：3 个点位角色列名。
- `batch_size`、`tile_size_degrees`、`utm_latitude_min`、`utm_latitude_max`：切块参数。
- `sample_scale`、`max_pixels_per_region`、`drive_folder`：GEE 采样和导出参数。
- `gee_project`、`gee_proxy`：Earth Engine 环境参数。
- `progress_log_path`、`log_path`：本地进度和日志路径。
- `dedup_on_index`：是否按 `index_column` 去重，默认 `True`。

`run()` 参数分工：

- `max_concurrent_tasks`：同时保持的最大 GEE task 数量。
- `tile_scale`：传给 `reduceRegions()` 的 `tileScale`。

内部运行默认值放在 `datapreparation/gee/main.py` 的私有模块级常量中：

- `poll_interval_seconds`
- `submit_sleep_seconds`
- `retry_budget`
- `export_priority`
- `poll_transient_retry_limit`
- `poll_transient_backoff_seconds`
- `operations_list_limit`

### 3.2 `ImageBuilder`

`image_builder` 必须符合以下协议：

```python
class ImageBuilder(Protocol):
    def __call__(
        self,
        *,
        region: ee.Geometry,
        projection: ee.Projection,
    ) -> ee.Image:
        ...
```

规则：

- `GEEcrawler` 每个 chunk 调用一次 `image_builder`。
- `region` 是当前 tile 的 GEE geometry。
- `projection` 是当前 tile 的 UTM projection，并已按 `sample_scale` 设置 scale。
- 函数返回一个 `ee.Image`。
- 函数拥有全部 source 选择、collection 过滤、band 选择和 band 命名逻辑。
- `GEEcrawler` 不读取 image 的 bandNames，也不校验返回 image 的 band schema。

如果用户需要年份或额外 source 参数，可以使用闭包或 `functools.partial()` 在项目层绑定。

## 4. 输入 DataFrame 契约

`input_df` 必须是 `pandas.DataFrame`。`GEEcrawler` 构造时立即检查并复制用户指定的
3 个列，后续用户修改原始 DataFrame 不影响已构造的 crawler。

构造时校验：

- `input_df` 必须是 pandas DataFrame。
- 3 个列名必须是非空字符串。
- 3 个列名必须互不重复。
- `input_df` 必须包含这 3 个列。

运行前清洗：

- `index_column` 转成 pandas string，去首尾空格。
- 空 index 或缺失 index 的行被丢弃。
- `latitude_column` 和 `longitude_column` 转成 `float64`。
- 经纬度缺失的行被丢弃。
- 纬度必须在 `[-90, 90]`。
- 经度必须在 `[-180, 180]`。
- 只保留纬度处于 UTM 适用范围的行，默认 `[-80, 84]`。
- `dedup_on_index=True` 时，按清洗后的 `index_column` 去重，保留第一条。

清洗后的点位表仍保留用户原始列名。内部可以使用辅助视图或辅助列完成 tile/chunk
计算，但传给 GEE 和写入 Drive CSV 的点位属性名必须保留用户指定列名。

如果 parquet helper 没有发现输入文件，helper 报错。如果 `input_df` 存在，但经过清洗和筛选后没有可爬取点位，crawler 记录 warning 后正常结束，不提交任何 GEE task。

## 5. 传给 GEE 的 FeatureCollection

每个点位转换为一个 GEE Feature：

- geometry 使用清洗后的 longitude 和 latitude 构造 `ee.Geometry.Point`。
- properties 只包含清洗后的 3 个点位字段。
- properties 的字段名保留用户原始列名。

示例：

```python
{
    index_column: cleaned_index,
    latitude_column: cleaned_latitude,
    longitude_column: cleaned_longitude,
}
```

除了这 3 个字段，crawler 不把原始 DataFrame 中的其他字段传给 GEE。

## 6. GEE 采样和 Drive 导出

每个 chunk 的采样流程：

1. 构造点位 `FeatureCollection`。
2. 构造 tile geometry。
3. 构造 `ee.Projection(f"EPSG:{utm_epsg}").atScale(sample_scale)`。
4. 调用外部 `image_builder(region=..., projection=...)`。
5. 对返回的 `ee.Image` 执行 `reduceRegions()`。
6. 通过 `ee.batch.Export.table.toDrive()` 提交 CSV 导出。

`reduceRegions()` 参数：

```python
sampled = source_image.reduceRegions(
    collection=points_feature_collection,
    reducer=ee.Reducer.first(),
    scale=config.sample_scale,
    crs=f"EPSG:{chunk.tile.utm_epsg}",
    tileScale=config.tile_scale,
    ...
)
```

仅当 `max_pixels_per_region is not None` 时传入 `maxPixelsPerRegion`。

Drive 导出参数：

```python
ee.batch.Export.table.toDrive(
    collection=sampled,
    description=chunk.task_description,
    folder=config.drive_folder,
    fileNamePrefix=chunk.file_name_prefix,
    fileFormat="CSV",
    priority=config.export_priority,
)
```

不传 `selectors`。

最终 Drive CSV 应包含：

- 清洗后的 3 个点位属性。
- `image_builder` 返回的 `ee.Image` 经 `reduceRegions()` 采样得到的全部 band 属性。

列顺序不保证，由 Earth Engine 决定。crawler 不检查 band 名是否与 3 个点位列名冲突。

## 7. Chunk 与命名

输入点位按 tile 和 batch 切分。tile id 根据 UTM EPSG、纬度下界和经度下界生成。

chunk id 格式：

```text
{tile_id}_{crawl_name}_b{batch_idx:03d}
```

重试导出文件前缀：

```text
{chunk_id}_r{retry_count}
```

规则：

- `tile_size_degrees` 必须大于 0。
- tile id 规则只支持整数度 tile 下界。
- 如果 `tile_size_degrees` 会产生非整数度下界，抛出明确 `ValueError`。
- 每个 tile 分组内按清洗后的 `index_column` 稳定排序，再按 `batch_size` 切分。

## 8. 调度、轮询与重试设计

`GEEcrawler.run()` 的目标不是只提交一批任务，而是完成一个可恢复、可对账、可重试的
单进程调度流程。一次运行应初始化 Earth Engine，清洗输入点位，构造 chunk，恢复已有
progress，提交新任务，轮询 in-flight 任务，并在所有当前 chunk 和需要继续追踪的历史
in-flight task 都进入终态后结束。

### 8.1 Progress 事件日志

progress CSV 是 append-only 事件日志。crawler 每次启动时读取已有 progress，并校验
`partition_version`。不要重写旧 progress 行；任何状态变化都追加新行。

progress 记录字段：

```text
chunk_id,tile_id,utm_epsg,crawl_name,batch_idx,num_points,
task_description,task_id,operation_name,drive_folder,drive_filename,
destination_uri,status,retry_count,next_retry_at,submitted_at,
last_polled_at,error_message,partition_version,event_timestamp
```

状态集合：

- `NEW`
- `SUBMITTED`
- `RUNNING`
- `SUCCEEDED`
- `FAILED`
- `CANCELLED`
- `PERMANENT_FAILED`

终态：

- `SUCCEEDED`
- `CANCELLED`
- `PERMANENT_FAILED`

`partition_version` 只依赖切块身份和切块参数：

- `crawl_name`
- `batch_size`
- `tile_size_degrees`
- `utm_latitude_min`
- `utm_latitude_max`

`partition_version` 不包含 DataFrame 内容，也不包含 image band schema。用户需要通过
`crawl_name` 和 `progress_log_path` 管理不同爬取配方或不同运行记录。

### 8.2 调度主循环

调度器保持单进程、单线程。主循环的设计目标：

1. 初始化 Earth Engine。
2. 加载 progress CSV，并校验 `partition_version`。
3. 从构造器保存的 DataFrame 生成清洗后的点位表。
4. 根据点位表构造当前运行需要的 chunks。
5. 启动时对账 progress 中记录的 in-flight tasks。
6. 每轮先刷新当前 chunk 和 orphan chunk 的最新状态。
7. 轮询已有 in-flight tasks。
8. 对可重试的失败 chunk 追加新的 `NEW` 事件。
9. 按并发上限提交待处理 chunk。
10. 如果仍有非终态任务，按 `poll_interval_seconds` 休眠。
11. 所有相关 chunk 进入终态后输出摘要日志并结束。

调度规则：

- 单进程、单线程调度。
- 不重复提交 in-flight chunk。
- 当前输入中不存在但 progress 中仍 in-flight 的 orphan chunk 只轮询到终态，不重新提交。
- `FAILED` chunk 在 retry budget 内重新排队；超过预算后标记 `PERMANENT_FAILED`。
- 缺失 `operation_name` 时，可通过 task id 或 task description 查询近期 operation 补齐。

### 8.3 并发提交

调度器每轮根据 `max_concurrent_tasks` 计算可用槽位，只提交当前没有最新事件、最新事件为
`NEW`、或已被重试重新排队的 chunk。提交任务时：

- 使用 `submit_drive_export(chunk=..., config=...)`。
- 成功提交后追加 `SUBMITTED` progress 事件。
- 记录 task id、operation name、Drive folder、Drive filename 和 destination URI。
- 每次提交后按 `submit_sleep_seconds` 做短暂停顿，避免瞬时提交过快。
- 已经处于 `SUBMITTED` 或 `RUNNING` 的 chunk 不再提交。

### 8.4 启动对账和 orphan task

启动时，progress 中可能存在上次运行留下的 in-flight task。调度器需要先对账这些任务：

- 如果 progress 行已经有 `operation_name`，直接查询该 operation。
- 如果缺少 `operation_name`，通过近期 operation 列表，用 task id 或 task description
  匹配。
- 如果 task 状态已经变化，追加对应的新 progress 事件。
- 如果 task 无法解析但仍可能存在，不盲目重提当前 chunk。

如果某个 in-flight chunk 不属于当前输入重新构造出的 chunk 列表，它是 orphan chunk。
orphan chunk 只继续轮询到终态，不参与新的提交或重试。这样可以避免历史 task 被调度器遗忘，
也避免因为当前输入变化而重复提交不属于本轮的任务。

### 8.5 轮询与状态翻译

轮询层通过 Earth Engine operation API 获取 task 状态，并翻译为 crawler 内部状态：

- Earth Engine pending/submitted 状态映射为 `SUBMITTED`。
- running 状态映射为 `RUNNING`。
- succeeded 或已完成且无错误映射为 `SUCCEEDED`。
- failed 状态映射为 `FAILED`，并记录错误信息。
- cancelled 状态映射为 `CANCELLED`。

轮询时只在状态或错误信息发生变化时追加 progress 事件，避免制造无意义重复行。

### 8.6 临时轮询错误

operation 查询可能因为网络、服务端或认证边界出现临时错误。调度器需要区分临时轮询错误和
确定失败：

- 临时错误不应立即把 chunk 标记为 `FAILED`。
- 每个 chunk 记录独立的 transient poll failure 次数。
- 次数未超过 `poll_transient_retry_limit` 时，按
  `poll_transient_backoff_seconds` 短暂等待后继续调度。
- 超过 transient retry limit 后，追加 `FAILED` 事件，并保留错误信息。
- 一旦后续轮询成功，应清除该 chunk 的 transient error 计数。

### 8.7 失败重试

`FAILED` chunk 是否重试由 retry budget 决定：

- `retry_count < retry_budget` 时，追加新的 `NEW` 事件，并将 `retry_count` 加 1。
- 新的重试任务使用新的 file prefix：`{chunk_id}_r{retry_count}`。
- `retry_count >= retry_budget` 时，追加 `PERMANENT_FAILED`。
- `CANCELLED` 和 `PERMANENT_FAILED` 是终态，不自动重试。

### 8.8 完成条件与摘要

调度器结束条件：

- 当前运行构造出的所有 chunks 都进入终态。
- progress 中需要继续追踪的 orphan in-flight chunks 也进入终态。

结束时输出摘要日志，至少应覆盖：

- 当前运行 chunk 总数。
- 各终态数量。
- 成功、取消、永久失败数量。
- 是否存在需要用户检查的失败信息。

### 8.9 空输入行为

如果 parquet helper 没有发现输入文件，helper 直接报错。如果 helper 成功返回 DataFrame，
但 crawler 清洗和筛选后没有可爬取点位，调度器记录 warning，构造 0 个 chunk，并正常结束。
这种情况不提交 GEE task，也不写入虚假的 chunk progress。

## 9. 模块职责清单

### 9.1 `datapreparation/gee/main.py`

- 定义 `GEEcrawler`。
- 保存构造器固定配置。
- 构造内部 `RunConfig`。
- 配置日志。
- 调用 `scheduler.run_scheduler(config)`。
- 提供包级 `main()` 提示用户运行项目脚本或直接实例化 `GEEcrawler`。

### 9.2 `datapreparation/gee/config.py`

- 定义 `ImageBuilder` 协议。
- 定义 `ColumnConfig`。
- 定义 `RunConfig`。
- 校验 crawler 固定配置和运行配置。
- 计算 `partition_version`。

### 9.3 `datapreparation/gee/input.py`

- 校验并清洗构造器传入的 DataFrame。
- 保留用户原始 3 个列名。
- 执行坐标、UTM 纬度和 index 去重过滤。
- 返回供切块和 GEE FeatureCollection 使用的内存点位表。

本模块不读取 parquet，不发现目录，不匹配文件 pattern。

### 9.4 `datapreparation/gee/partition.py`

- 计算 UTM EPSG。
- 生成和解析 tile id。
- 构造 tile geometry。
- 根据清洗后的点位表构造 chunk。

### 9.5 `datapreparation/gee/feature_collection.py`

- 将 chunk 点位表转换为 GEE `FeatureCollection`。
- geometry 使用经纬度列。
- properties 只保留用户指定的 3 个点位列。

### 9.6 `datapreparation/gee/exporter.py`

- 构造采样 FeatureCollection。
- 调用外部 `image_builder`。
- 执行 `reduceRegions()`。
- 提交 Drive CSV 导出。
- 不传 `selectors`。

### 9.7 `datapreparation/gee/task_api.py`

- 获取单个 operation。
- 列出近期 operations。
- 将 Earth Engine operation state 转成 crawler 内部状态。
- 从 submitted task 中提取 task id、operation name 和 retry 信息。
- 识别临时轮询错误。
- 限制 operation list 数量，避免无界扫描。
- 在 description 重复时避免错误匹配。

### 9.8 `datapreparation/gee/progress.py`

- 维护 append-only progress CSV。
- 加载已有事件。
- 写入新事件。
- 返回每个 chunk 的最新状态。
- 校验 `partition_version`。
- 判断是否可重试。

### 9.9 `datapreparation/gee/scheduler.py`

- 初始化 Earth Engine。
- 清洗输入 DataFrame。
- 构造 chunks。
- 读取并校验 progress。
- 启动时对账 in-flight task。
- 维护 orphan in-flight chunk 的轮询。
- 按 `max_concurrent_tasks` 控制提交窗口。
- 轮询、重试和提交任务。
- 处理临时轮询错误和失败重试预算。
- 输出摘要日志。

### 9.10 `datapreparation/gee/client.py`

- 设置或清理代理环境变量。
- 初始化 Earth Engine project。
- 避免同一进程重复切换 project。

### 9.11 `datapreparation/gee/models.py`

- 定义 `Tile`、`Chunk`、`SubmittedTask`、`ProgressEvent` 等轻量数据结构。

### 9.12 `datapreparation/step6_fetch_GEE.py`

- 维护项目级用户配置。
- 定义私有 parquet 目录读取 helper。
- 调用 helper 生成 `input_df`。
- 实例化并运行 `GEEcrawler`。

### 9.13 `datapreparation/step6_gee_sources.py`

- 定义项目级 `build_step6_image()`。
- 拥有所有 Earth Engine source 和 band 命名逻辑。
- 与 `datapreparation.gee` 保持单向依赖边界。

## 10. Step6 脚本形态

`step6_fetch_GEE.py` 顶部维护用户可改常量：

```python
from functools import partial

INPUT_DIR = PROJECT_ROOT / "data" / "GBIF_format"
PARQUET_FILE_PATTERN = "*.parquet"
INDEX_COLUMN = "id"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"

IMAGE_YEAR = 2023
CRAWL_NAME = "step6_default_v1"
BATCH_SIZE = 5000
MAX_CONCURRENT_TASKS = 2
TILE_SIZE_DEGREES = 1.0

SAMPLE_SCALE = 10
TILE_SCALE = 4
MAX_PIXELS_PER_REGION = None
DRIVE_FOLDER = "gee_step6"
GEE_PROJECT = "mygee-459107"
GEE_PROXY = "http://localhost:7890"
DEDUP_ON_INDEX = True

LOG_PATH = PROJECT_ROOT / "data" / ".logs" / "step6.log"
PROGRESS_PATH = PROJECT_ROOT / "data" / ".logs" / "step6_progress.csv"
```

`main()` 的结构：

```python
def main() -> None:
    input_df = _load_parquet_points_from_directory(
        input_dir=INPUT_DIR,
        parquet_file_pattern=PARQUET_FILE_PATTERN,
        columns=(
            INDEX_COLUMN,
            LATITUDE_COLUMN,
            LONGITUDE_COLUMN,
        ),
    )
    image_builder = partial(build_step6_image, year=IMAGE_YEAR)

    GEEcrawler(
        image_builder=image_builder,
        crawl_name=CRAWL_NAME,
        input_df=input_df,
        index_column=INDEX_COLUMN,
        latitude_column=LATITUDE_COLUMN,
        longitude_column=LONGITUDE_COLUMN,
        gee_project=GEE_PROJECT,
        batch_size=BATCH_SIZE,
        tile_size_degrees=TILE_SIZE_DEGREES,
        sample_scale=SAMPLE_SCALE,
        max_pixels_per_region=MAX_PIXELS_PER_REGION,
        drive_folder=DRIVE_FOLDER,
        progress_log_path=PROGRESS_PATH,
        log_path=LOG_PATH,
        gee_proxy=GEE_PROXY or None,
        dedup_on_index=DEDUP_ON_INDEX,
    ).run(
        max_concurrent_tasks=MAX_CONCURRENT_TASKS,
        tile_scale=TILE_SCALE,
    )
```

## 11. 测试要求

重点测试：

- `GEEcrawler` 拒绝非 pandas DataFrame。
- 构造器立即复制 3 个输入列。
- 原始 DataFrame 在 crawler 构造后被修改时，不影响 crawler 保存的输入。
- 缺列、空列名、重复列名会报错。
- 清洗后保留用户原始列名。
- Feature properties 包含清洗后的 3 个点位列。
- geometry 使用清洗后的经纬度。
- helper 只读取目录中匹配 parquet 的 3 列。
- helper 在无匹配 parquet 时直接报错。
- 多个 parquet 按文件名排序后合并。
- `exporter` 不传 `selectors`。
- `image_builder` 的 band 名不被 crawler 读取或校验。
- 输入清洗后为空时 scheduler 正常结束，不提交任务。
- `datapreparation.gee` 不包含 parquet 目录发现和文件读取逻辑。
- 调度器遵守 `max_concurrent_tasks` 并发上限。
- 成功提交后追加 `SUBMITTED` progress 事件。
- 启动时能对账已有 in-flight task。
- 缺失 `operation_name` 时能通过 task id 或 task description 匹配 operation。
- description 重复时不做不可靠匹配。
- orphan in-flight chunk 只轮询到终态，不重新提交。
- 轮询状态变化时追加新 progress 事件。
- 临时轮询错误在预算内不立即标记失败。
- 临时轮询错误超过预算后标记 `FAILED`。
- `FAILED` chunk 在 retry budget 内重新排队，超过预算后标记 `PERMANENT_FAILED`。
- 运行结束时输出摘要日志。

验证命令必须使用本项目 Conda 环境：

```bash
conda run -n mapping python -m mypy datapreparation/gee datapreparation/step6_fetch_GEE.py datapreparation/step6_gee_sources.py
conda run -n mapping python -m ruff check datapreparation/gee datapreparation/step6_fetch_GEE.py datapreparation/step6_gee_sources.py tests
conda run -n mapping python -m py_compile datapreparation/gee/__init__.py datapreparation/gee/__main__.py datapreparation/gee/main.py datapreparation/gee/config.py datapreparation/gee/input.py datapreparation/gee/partition.py datapreparation/gee/exporter.py datapreparation/gee/scheduler.py datapreparation/gee/progress.py datapreparation/gee/task_api.py datapreparation/gee/client.py datapreparation/gee/feature_collection.py datapreparation/gee/models.py datapreparation/gee/_logging.py datapreparation/gee/_helpers.py datapreparation/step6_fetch_GEE.py datapreparation/step6_gee_sources.py
conda run -n mapping python -m pytest tests/test_step6_config_schema.py tests/test_step6_input_partition.py tests/test_step6_export_operations.py tests/test_step6_progress_scheduler.py tests/test_step6_logging.py tests/test_step6_fetch_GEE.py -v
```

## 12. 接受标准

实现完成时应满足：

- `from datapreparation.gee import GEEcrawler` 可用。
- `GEEcrawler` 构造器接收 `input_df`，不接收 `input_path` 或 `parquet_file_pattern`。
- `datapreparation.gee` 不读取 parquet 文件或目录。
- `step6_fetch_GEE.py` 的私有 helper 负责读取 `data/GBIF_format/*.parquet`。
- `GEEcrawler` 只把用户指定的 3 个清洗后点位字段传给 GEE。
- 传给 GEE 的 3 个点位字段保留用户原始列名。
- Drive CSV 导出不传 `selectors`。
- Drive CSV 包含 3 个点位属性和 `ee.Image` 采样得到的全部 band 属性。
- `GEEcrawler` 不校验、不重命名、不排序 image band。
- `dedup_on_index=True` 时按用户指定 index 列去重。
- 清洗后无可爬取点位时正常结束，不提交 task。
- progress CSV 保持 append-only。
- 调度器支持启动对账、轮询、失败重试、orphan in-flight task 追踪和完成摘要。
- 调度器不会重复提交已经 in-flight 的 chunk。
- 不使用命令行参数。
- 所有 Python 检查和测试通过 `conda run -n mapping` 执行。

# 2026.5.20 17:52 改动

## 目的

本次改动要把年份从通用 `datapreparation.gee` crawler 契约中移除。`GEEcrawler`
不再关心用户处理哪一年的数据，也不再从点位表读取、清洗、筛选或分组 `year` 列。
通用 crawler 的职责只保留为：接收已经加载到内存中的点位、按空间 tile 和 batch
切分、调用调用方提供的 `image_builder` 构造 `ee.Image`，并提交 GEE 采样导出。

年份筛选和年份影像选择属于 Step6 项目层职责。`build_step6_image()` 继续接收
`year` 参数，并由 `step6_fetch_GEE.py` 在实例化 `GEEcrawler` 前把用户配置的年份绑定
到 image builder 中。

## API 变化

- `GEEcrawler.__init__()` 删除 `year_column` 参数，只接收
  `index_column`、`latitude_column`、`longitude_column` 三个点位字段角色。
- `GEEcrawler.run()` 删除 `year_list` 参数，只保留运行调度相关参数，例如
  `max_concurrent_tasks` 和 `tile_scale`。
- `ImageBuilder` 协议从 `image_builder(year=..., region=..., projection=...)`
  改为 `image_builder(region=..., projection=...)`。
- `build_step6_image(year=..., region=..., projection=...)` 保持项目层 API 不变；
  `step6_fetch_GEE.py` 使用模块级年份常量绑定 `year`，再把绑定后的 callable 传入
  `GEEcrawler`。
- `ColumnConfig`、输入清洗、FeatureCollection 构建和 parquet helper 都从四列契约改为
  三列契约，不再把 `year` 作为点位属性传给 Earth Engine。
- chunk 身份从 tile-year-batch 改为 tile-batch。chunk id 和 Drive 文件前缀不再包含
  `year`。
- progress CSV 不再包含 `year` 字段。由于进度 schema 和 chunk id 会变化，旧 progress
  文件不与新实现兼容；用户应使用新的 `progress_log_path` 或清理旧进度文件。

## 测试变化

需要更新或新增测试覆盖：

- `GEEcrawler` 构造器只复制三列点位字段，并拒绝缺少三列中任意一列的输入。
- 输入清洗不再校验整数年份，不再按 `year_list` 过滤。
- Feature properties 只包含 index、latitude、longitude 三个点位属性。
- chunk 构建只按 tile 和 batch 分组，chunk id 不包含年份。
- exporter 调用 `image_builder` 时只传 `region` 和 `projection`。
- Step6 脚本通过模块级年份常量绑定 `build_step6_image()`，且 `crawler.run()` 不接收
  `year_list`。
- progress 读写、调度日志和重试事件不再依赖 `year` 字段。

## 与旧设计的区别

旧设计把 `year` 同时作为输入点位字段、清洗过滤条件、chunk 分组维度、progress 字段和
`image_builder` 参数。新设计明确拆分边界：通用 `datapreparation.gee` 包只处理点位空间
采样和任务调度；年份只存在于 Step6 source 构建层。这样同一个 crawler 可以采样任意已经
由调用方定义好的 `ee.Image`，不会把项目级年份语义固化到通用 GEEcrawler 模块中。
