# Step6 GEEcrawler 设计说明

# 2026.7.7 改动

## 目的

下游模型不再需要 GSE（64-band 卫星嵌入）、LandsatBAI（火烧迹地指数）、DEM（高程/坡度/坡向）
这三类特征。本次改动从 `step6_gee_sources.py` 中硬删除这三个数据源的全部代码，只保留
`LandsatEVI` 和 `DynamicWorld`。Step7 的列读取在独立任务中同步修改。现有 progress 文件
将由用户手动清空，重新跑全量采样。

## 需要变更的 API

- `DEFAULT_SOURCE_NAMES`：改为 `("LandsatEVI", "DynamicWorld")`。
- `SOURCE_OUTPUT_COLUMNS`：删除 `"GSE"`、`"LandsatBAI"`、`"DEM"` 三个键。
- 删除常量：`GSE_COLLECTION_ID`、`LANDSAT_BAI_COLLECTION_ID`、`DEM_IMAGE_ID`、
  `GSE_START_MONTH_DAY`、`GSE_END_MONTH_DAY`、`_GSE_NATIVE_BANDS`、`_gse_band_count_checked`。
- 删除函数：`_build_gse_image`、`_build_dem_image`、`_assert_gse_native_band_count`、
  `_gse_year_window`。
- `_build_source_image`：删除 GSE、LandsatBAI、DEM 三个 if 分支。
- `_build_percentile_image` 保留（LandsatEVI 仍调用它）。
- 顶部中文注释块更新，去掉已删除 source 的描述。

## 需要变更的测试

- 删除针对 GSE、BAI、DEM source 构建的测试用例。
- 更新 `DEFAULT_SOURCE_NAMES` 和 `SOURCE_OUTPUT_COLUMNS` 的断言。
- 保留 EVI 和 DynamicWorld 的 source 构建测试及 `_validate_source_names` 边界测试。

## 与旧设计的差异

旧设计包含五个 source：GSE、LandsatEVI、LandsatBAI、DynamicWorld、DEM。本次改动是纯删除：
不新增 source，不改变通用 GEEcrawler 契约，不影响 `step6_fetch_GEE.py` 的公共入口逻辑。

# 2026.6.24 19:05 改动

## 目的

本次改动配合 Step4/Step5 合并：Step5 的格式化、国家/地区边界过滤和稳定 `id` 生成将改写为
R 模块，并作为 Step4 的最后阶段运行。最终点位 parquet 不再输出到 `sync/step5_format`，而是直接
输出到 `sync/step4_clean/global_<year>.parquet`。因此 Step6 的项目入口需要从新的 Step4 最终输出
读取点位。

## API 与路径契约变化

- `datapreparation/step6_fetch_GEE.py` 的 `INPUT_DIR` 需要从
  `PROJECT_ROOT / "sync" / "step5_format"` 改为
  `PROJECT_ROOT / "sync" / "step4_clean"`。
- Step6 仍只读取 `id`、`decimalLatitude`、`decimalLongitude` 三列，并继续把 `id` 设为
  `DataFrame` 的命名 index。
- `datapreparation.gee.GEEcrawler` 的 public API 不变；通用 GEE 包仍不读取本地 parquet，也不关心
  Step4/Step5 的目录命名。
- `LOG_PATH`、`PROGRESS_PATH`、`DRIVE_FOLDER`、GEE source 构建和 Drive 导出契约不变。

## 测试变化

- 更新 Step6 入口测试，断言默认输入目录为 `sync/step4_clean`。
- 保留 parquet helper 的三列读取、空目录报错和 index 设置相关测试语义。
- 相关验证至少运行：
  - `conda run -n mapping2 pytest tests/test_step6_fetch_GEE.py -q`
  - `conda run -n mapping2 python -m ruff check datapreparation/step6_fetch_GEE.py`
- 本次路径变更不要求运行长时间真实 GEE execution；真实执行前应确认 Step4 新输出已经生成，并按
  输入点位变化情况清理或更换旧 Step6 progress。

## 与旧设计的差异

旧设计把 Step6 项目入口输入固定为 `sync/step5_format/*.parquet`，因为当时 Step5 是独立格式化步骤。
新设计中 Step5 被合并到 Step4，`sync/step4_clean/*.parquet` 成为已经完成清洗、空间边界过滤、schema
固定和 `id` 生成的最终点位输入。Step6 的内部采样、调度、progress 和 GEE 导出逻辑不因此改变。

# 2026.6.20 15:10 改动

本次改动整理 Step6 本地输入、日志和下游结果目录，让 `sync/step6/` 成为 Step6 在本地
pipeline 中的统一工作区。Google Drive 导出目录保持 `gee_step6` 不变，仍由
`GEEcrawler` 提交 CSV task；本地 parquet 结果目录只表示 Drive 导出经过外部同步或转换后
供 Step7 使用的结果区。

## 目的

- Step6 点位输入从旧的 `data/GBIF_format/*.parquet` 改为
  `sync/step5_format/*.parquet`，与当前 Step5 输出位置一致。
- Step6 本地日志和断点进度从 `sync/.logs/step6.log`、
  `sync/.logs/step6_progress.csv` 迁移到 `sync/step6/step6.log`、
  `sync/step6/step6_progress.csv`。
- 现有 `sync/GEE/*.parquet` 迁移到 `sync/step6/results/*.parquet`，并让 Step7 从新目录
  读取 GEE 特征。
- 不修改 Google Drive 中的 `DRIVE_FOLDER = "gee_step6"`，避免影响已有 GEE 导出任务和
  Drive 端人工操作习惯。

## API 与路径契约变化

- `datapreparation/step6_fetch_GEE.py` 的项目级常量需要更新：
  - `INPUT_DIR = PROJECT_ROOT / "sync" / "step5_format"`
  - `LOG_PATH = PROJECT_ROOT / "sync" / "step6" / "step6.log"`
  - `PROGRESS_PATH = PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"`
  - `DRIVE_FOLDER` 保持 `"gee_step6"`。
- `datapreparation.gee.GEEcrawler` 的公共构造器和 `run()` API 不变；通用包仍不读取本地
  parquet，也不直接写本地 GEE 结果 parquet。
- `datapreparation/step7_after_GEE.py` 的 `GEE_INPUT_DIR` 需要改为
  `PROJECT_ROOT / "sync" / "step6" / "results"`。
- 现有本地数据需要按新路径移动：
  - `sync/GEE/` -> `sync/step6/results/`
  - `sync/.logs/step6.log` -> `sync/step6/step6.log`
  - `sync/.logs/step6_progress.csv` -> `sync/step6/step6_progress.csv`
  - 迁移后若 `sync/.logs/` 为空，可删除空目录；若仍有其他文件则保留。

## 测试与验证

- 需要更新或补充 Step6 入口测试，确认默认输入路径、日志路径和 progress 路径指向新的
  `sync` 结构。
- 需要更新 Step7 相关测试或断言，确认 GEE parquet 输入目录使用 `sync/step6/results`。
- 相关验证至少运行：
  - `conda run -n mapping2 python -m pytest tests/test_step6_fetch_GEE.py tests/test_step6_config_schema.py tests/test_step7_after_GEE.py`
  - `conda run -n mapping2 python -m ruff check datapreparation/step6_fetch_GEE.py datapreparation/step7_after_GEE.py`
- 本次路径整理不要求长时间真实 GEE execution；只有用户另行确认时才运行
  `conda run -n mapping2 python datapreparation/step6_fetch_GEE.py`。

## 与旧设计的差异

- 旧设计把 Step6 项目入口输入描述为 `data/GBIF_format/*.parquet`，但当前数据已经迁移到
  `sync/step5_format/*.parquet`；新设计以 Step5 的同步输出作为 Step6 输入。
- 旧的本地 Step6 日志和 progress 放在 `data/.logs/` 或历史实际使用的 `sync/.logs/`；
  新设计将 Step6 专属运行文件收敛到 `sync/step6/`。
- 旧的下游 GEE parquet 结果目录为 `sync/GEE/`；新设计改为 `sync/step6/results/`，让
  Step6 相关本地结果不再散落在 `sync` 根目录。
- Drive 导出目录和 `GEEcrawler` 公共 API 不变，因此本次改动主要是项目层默认路径、
  Step7 输入路径、文档和现有本地文件布局的调整。

## 1. 目标

Step6 使用 Google Earth Engine 对点位进行环境变量采样。通用爬取逻辑集中在
`datapreparation.gee.GEEcrawler` 中，项目级输入读取和 Earth Engine 影像构建由
`datapreparation/step6_fetch_GEE.py` 与 `datapreparation/step6_gee_sources.py`
负责。

核心边界：

- `GEEcrawler` 只接受已经加载到内存中的 `pandas.DataFrame`。
- `GEEcrawler` 使用 `input_df` 的命名 index 作为点位 ID 字段。
- 用户只指定 latitude 和 longitude 两个坐标列名。
- 传给 GEE 的点位属性只保留命名 index 物化出的 ID 字段、latitude、longitude。
- 传给 GEE 的点位属性名保留 `input_df.index.name` 和用户原始 DataFrame 坐标列名。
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
- 发现 `sync/step4_clean` 目录。
- 选择 Earth Engine 数据集。
- 定义 source registry。
- 推断或校验 `ee.Image` band schema。
- 指定 Drive CSV 的 selectors。

### 2.2 `datapreparation/step6_fetch_GEE.py`

`step6_fetch_GEE.py` 是项目入口脚本，负责：

- 维护用户可改模块级常量。
- 从 `sync/step4_clean` 目录读取 parquet 点位输入。
- 只读取用户指定的 3 个点位列。
- 将 `id` 列设为 `input_df` 的命名 index。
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
        input_df: pd.DataFrame,
        gee_project: str,
        latitude_column: str = "decimalLatitude",
        longitude_column: str = "decimalLongitude",
        batch_size: int = 5000,
        tile_size_degrees: float = 1.0,
        utm_latitude_min: float = -80.0,
        utm_latitude_max: float = 84.0,
        sample_scale: int = 10,
        max_pixels_per_region: int | None = None,
        drive_folder: str = "gee_step6",
        progress_log_path: Path | str = Path("sync/step6/step6_progress.csv"),
        log_path: Path | str = Path("sync/step6/step6.log"),
        gee_proxy: str | None = None,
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
- `input_df`：用户已经加载好的 pandas DataFrame，必须使用命名 index 作为点位 ID。
- `latitude_column`、`longitude_column`：2 个点位坐标列名。
- `batch_size`、`tile_size_degrees`、`utm_latitude_min`、`utm_latitude_max`：切块参数。
- `sample_scale`、`max_pixels_per_region`、`drive_folder`：GEE 采样和导出参数。
- `gee_project`、`gee_proxy`：Earth Engine 环境参数。
- `progress_log_path`、`log_path`：本地进度和日志路径。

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

`input_df` 必须是 `pandas.DataFrame`。`GEEcrawler` 构造时立即检查并复制命名 index
和用户指定的 2 个坐标列，后续用户修改原始 DataFrame 不影响已构造的 crawler。

构造时校验：

- `input_df` 必须是 pandas DataFrame。
- `input_df.index.name` 必须是非空字符串。
- `latitude_column` 和 `longitude_column` 必须是非空字符串且互不重复。
- `input_df` 必须包含 `latitude_column` 和 `longitude_column`。
- `input_df.index.name` 不能与被复制的坐标列名冲突。

运行前清洗：

- 命名 index 被物化为普通点位属性列，列名使用 `input_df.index.name`。
- index 属性列转成 pandas string，去首尾空格。
- 空 index 或缺失 index 的行被丢弃。
- `latitude_column` 和 `longitude_column` 转成 `float64`。
- 经纬度缺失的行被丢弃。
- 纬度必须在 `[-90, 90]`。
- 经度必须在 `[-180, 180]`。
- 只保留纬度处于 UTM 适用范围的行，默认 `[-80, 84]`。
- 清洗和过滤后的 index 属性值必须唯一；如有重复，crawler 直接报错。

清洗后的点位表仍保留 `input_df.index.name` 和用户原始坐标列名。内部可以使用辅助视图
或辅助列完成 tile/chunk 计算，但传给 GEE 和写入 Drive CSV 的点位属性名必须保留这些名称。

如果 parquet helper 没有发现输入文件，helper 报错。如果 `input_df` 存在，但经过清洗和筛选后没有可爬取点位，crawler 记录 warning 后正常结束，不提交任何 GEE task。

## 5. 传给 GEE 的 FeatureCollection

每个点位转换为一个 GEE Feature：

- geometry 使用清洗后的 longitude 和 latitude 构造 `ee.Geometry.Point`。
- properties 只包含清洗后的 3 个点位字段。
- properties 的字段名保留用户原始列名。

示例：

```python
{
    input_df.index.name: cleaned_index,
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
{tile_id}_{chunk_hash}
```

Drive CSV 文件名：

```text
{chunk_id}.csv
```

内部 task description 仍保留 retry 次数，供轮询和对账使用：

```text
{chunk_id}_r{retry_count}
```

规则：

- `tile_size_degrees` 必须大于 0。
- tile id 规则只支持整数度 tile 下界。
- 如果 `tile_size_degrees` 会产生非整数度下界，抛出明确 `ValueError`。
- 每个 tile 分组内按清洗后由命名 index 物化出的 ID 字段稳定排序，再按 `batch_size` 切分。
- `chunk_hash` 只由当前 chunk 内清洗后的点位三列列名和值计算。
- `chunk_hash` 不包含年份、影像 source、band schema、采样参数或 `batch_idx`。
- 复用同一 progress 文件前，用户必须确保影像配方没有变化；否则可能误跳过旧任务。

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
chunk_id,tile_id,utm_epsg,batch_idx,num_points,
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

- `batch_size`
- `tile_size_degrees`
- `utm_latitude_min`
- `utm_latitude_max`

`partition_version` 不包含 DataFrame 内容，也不包含 image band schema。chunk id 由 tile id
和当前 chunk 的清洗后点位三列 hash 组成；脚本重启后，同一批点位会生成相同 `chunk_id`。
如果同一批点位复用旧 progress 但更换了年份、影像 source、band schema 或采样参数，crawler
可能误判旧任务已经覆盖当前任务并跳过。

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
- 新的重试任务使用新的 task description：`{chunk_id}_r{retry_count}`；Drive file prefix
  仍为 `{chunk_id}`。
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
- 将 `input_df` 的命名 index 物化为点位 ID 属性列。
- 保留命名 index 字段名和用户原始坐标列名。
- 执行坐标、UTM 纬度过滤，并校验清洗后的 index ID 唯一。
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
- 调用 helper 生成 `input_df`，并把 `id` 列设为命名 index。
- 实例化并运行 `GEEcrawler`。

### 9.13 `datapreparation/step6_gee_sources.py`

- 定义项目级 `build_step6_image()`。
- 拥有所有 Earth Engine source 和 band 命名逻辑。
- 与 `datapreparation.gee` 保持单向依赖边界。

## 10. Step6 脚本形态

`step6_fetch_GEE.py` 顶部维护用户可改常量：

```python
from functools import partial

INPUT_DIR = PROJECT_ROOT / "sync" / "step4_clean"
PARQUET_FILE_PATTERN = "*.parquet"
INDEX_COLUMN = "id"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"

IMAGE_YEAR = 2023
BATCH_SIZE = 5000
MAX_CONCURRENT_TASKS = 2
TILE_SIZE_DEGREES = 1.0

SAMPLE_SCALE = 10
TILE_SCALE = 4
MAX_PIXELS_PER_REGION = None
DRIVE_FOLDER = "gee_step6"
GEE_PROJECT = "mygee-459107"
GEE_PROXY = "http://localhost:7890"

LOG_PATH = PROJECT_ROOT / "sync" / "step6" / "step6.log"
PROGRESS_PATH = PROJECT_ROOT / "sync" / "step6" / "step6_progress.csv"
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
    ).set_index(INDEX_COLUMN, drop=True)
    image_builder = partial(build_step6_image, year=IMAGE_YEAR)

    GEEcrawler(
        image_builder=image_builder,
        input_df=input_df,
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
    ).run(
        max_concurrent_tasks=MAX_CONCURRENT_TASKS,
        tile_scale=TILE_SCALE,
    )
```

## 11. 测试要求

重点测试：

- `GEEcrawler` 拒绝非 pandas DataFrame。
- 构造器立即复制命名 index 和 2 个输入坐标列。
- 原始 DataFrame 在 crawler 构造后被修改时，不影响 crawler 保存的输入。
- 未命名 index、缺坐标列、空列名、重复坐标列名会报错。
- 清洗后保留 `input_df.index.name` 和用户原始坐标列名。
- 清洗后 index ID 重复会报错。
- Feature properties 包含清洗后的命名 index ID 字段和 2 个坐标字段。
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
- `step6_fetch_GEE.py` 的私有 helper 负责读取 `sync/step4_clean/*.parquet`。
- `sync/step6/results/*.parquet` 是外部同步或转换后的本地 GEE 结果目录，供 Step7
  读取；它不是 `GEEcrawler` 直接写出的 parquet 目录。
- `GEEcrawler` 只把命名 index ID 字段和用户指定的 2 个清洗后坐标字段传给 GEE。
- 传给 GEE 的 3 个点位字段保留 `input_df.index.name` 和用户原始坐标列名。
- Drive CSV 导出不传 `selectors`。
- Drive CSV 包含 3 个点位属性和 `ee.Image` 采样得到的全部 band 属性。
- `GEEcrawler` 不校验、不重命名、不排序 image band。
- 清洗后命名 index ID 字段必须唯一；重复时直接报错。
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

# 2026.5.20 18:51 改动

## 目的

本次改动要简化 Step6 chunk 和导出文件命名，并完全移除 `crawl_name` / `CRAWL_NAME`
这一用户配置项。新的设计不再尝试通过爬取配方名称识别跨运行的同一批数据；用户接受脚本
重启后同一批点位可能被重复下载。

命名目标：

- `chunk_id` 不再包含 `crawl_name`。
- `chunk_id` 不再明文包含 `batch_idx`。
- Drive 输出 CSV 文件名不再包含 retry 次数。
- retry 次数只作为内部 task description 和 progress 状态的一部分，用于轮询、对账和重试。

## API 变化

- `step6_fetch_GEE.py` 删除模块级 `CRAWL_NAME` 常量。
- `GEEcrawler.__init__()` 删除必填参数 `crawl_name`。
- `RunConfig`、`Chunk`、`ProgressEvent` 和 progress CSV schema 删除 `crawl_name` 字段。
- `compute_partition_version()` 删除 `crawl_name` 输入，并更新分区算法版本，使旧 progress
  文件不会被新命名逻辑误用。
- 调度启动时生成一次运行级时间盐值，例如 UTC ISO 时间字符串，并保存到本次 `RunConfig`。
- `build_chunks()` 使用运行级时间盐值、`tile_id`、`batch_idx` 和当前 chunk 的清洗后点位数据
  计算稳定 hash。

新的命名规则：

```text
chunk_id = {tile_id}_{chunk_hash}
drive_filename = {chunk_id}.csv
task_description = {chunk_id}_r{retry_count}
```

其中 `chunk_hash` 建议使用 `sha256` 截短后的十六进制字符串。hash payload 至少包含：

- 运行级时间盐值。
- `tile_id`。
- `batch_idx`。
- index、latitude、longitude 三个点位列名。
- 当前 chunk 内已经清洗、排序和切片后的三列点位数据。

同一次运行内，同一个 chunk 的 `chunk_id` 保持稳定，失败重试复用同一个 `chunk_id`；脚本
重启后运行级时间盐值变化，同一批点位会生成新的 `chunk_id`，因此可能重新提交并重复下载。

## 测试变化

需要更新或新增测试覆盖：

- `GEEcrawler` 构造器不再接收 `crawl_name`。
- `step6_fetch_GEE.py` 不再定义或传递 `CRAWL_NAME`。
- `RunConfig`、`Chunk`、`ProgressEvent` 和 progress CSV 不再包含 `crawl_name`。
- `build_chunks()` 生成 `{tile_id}_{chunk_hash}` 格式的 `chunk_id`。
- 相同运行级时间盐值和相同 chunk 数据生成相同 `chunk_id`。
- 不同运行级时间盐值会让相同 chunk 数据生成不同 `chunk_id`。
- 同一个 tile 内不同 batch 生成不同 `chunk_id`。
- Drive 导出 `fileNamePrefix` 使用 `{chunk_id}`，不包含 `_r0`、`_r1`。
- task description 仍使用 `{chunk_id}_r{retry_count}`，确保缺失 `operation_name` 时仍能通过
  description 对账 Earth Engine operation。
- progress schema 或 partition version 改变后，旧 progress 文件不与新实现兼容。

## 与旧设计的区别

旧设计使用 `crawl_name` 同时承担用户可读命名、chunk 身份、partition version 输入和日志字段。
新设计删除这个人工配方名称，把 chunk 身份改为“tile + 本次运行时间盐值 + chunk 点位内容”的
hash。这样用户无需维护额外爬取名称，Drive 输出文件名也更短。

新设计不保证跨脚本重启复用旧 progress。恢复和重试只保证在同一次运行生成的 chunk 身份内稳定；
如果脚本重启，同一批数据可能生成新的 chunk 并重复下载。这是为删除 `crawl_name`、避免把年份或
影像 source 语义引入通用 `GEEcrawler` 而接受的行为变化。

# 2026.5.20 20:03 改动

## 目的

本次改动要去掉通用 `GEEcrawler` 对 `index_column` 参数的依赖。调用方不再通过构造器指定
哪一列承担点位 ID 角色，而是直接把点位 ID 放在传入 `input_df` 的 pandas index 上。
`GEEcrawler` 使用 `input_df.index.name` 作为点位 ID 的输出字段名。

这次变化的目标是让通用 crawler 更贴近 pandas 的索引语义：点位身份由 DataFrame index 表达，
经纬度仍由显式列名表达。Step6 项目入口负责从 parquet 读取 `id`、经纬度三列，并在传入
`GEEcrawler` 前把 `id` 列设为 DataFrame index。

## API 变化

- `GEEcrawler.__init__()` 删除 `index_column` 参数，只保留
  `latitude_column` 和 `longitude_column` 两个点位坐标字段参数。
- `ColumnConfig` 删除 `index` 字段，只保存纬度列名和经度列名。
- `input_df.index.name` 成为通用 crawler 的点位 ID 字段名来源。
- 如果 `input_df.index.name` 不是非空字符串，`GEEcrawler` 在构造或输入复制阶段直接报错，
  要求调用方先给 index 命名。
- 输入复制和清洗时，crawler 把命名 index 转换为普通点位属性列参与后续流程；该列名保持
  `input_df.index.name`。
- 清洗后继续校验点位 index 唯一性。如果清洗、坐标过滤和 UTM 纬度过滤后的 index 出现重复，
  crawler 直接报错，不静默选择第一条。
- `dedup_on_index` 不再适合作为公开去重参数；唯一性是输入契约，不是可选去重行为。
- FeatureCollection properties 继续包含 3 个点位字段：命名 index 字段、纬度字段、经度字段。
  因此 Drive CSV 导出仍会包含点位 ID 列，列名来自 `input_df.index.name`。
- `step6_fetch_GEE.py` 的 parquet helper 继续读取 `id`、`decimalLatitude`、
  `decimalLongitude` 三列，但 `main()` 在实例化 `GEEcrawler` 前执行等价于
  `input_df = input_df.set_index("id", drop=True)` 的处理。
- `step6_fetch_GEE.py` 不再向 `GEEcrawler` 传递 `index_column=INDEX_COLUMN`。

## 测试变化

需要更新或新增测试覆盖：

- `GEEcrawler` 构造器不再接收 `index_column`。
- `ColumnConfig` 只校验纬度列名和经度列名。
- 输入 DataFrame 没有命名 index 时直接报错。
- 命名 index 会被复制为普通点位属性列，且列名来自 `input_df.index.name`。
- 原始 DataFrame 在 crawler 构造后被修改时，不影响 crawler 保存的输入副本。
- 清洗后 index 为空、缺失或空字符串的行会被丢弃。
- 清洗和过滤后若命名 index 不唯一，则报错。
- Feature properties 包含命名 index 字段、纬度字段和经度字段。
- chunk 构建仍按命名 index 字段稳定排序，并把该字段纳入 chunk hash。
- `step6_fetch_GEE.py` 从 parquet 读取 `id` 列后把它设为 index，再把输入传给
  `GEEcrawler`。
- Step6 入口传给调度器的 `RunConfig.input_df` 应包含从 index 转换出来的 `id` 点位属性列，
  保证最终 Drive CSV 可以导出该 ID 字段。

## 与旧设计的区别

旧设计把点位 ID 当作普通列，由 `index_column` 参数指定，并可通过 `dedup_on_index=True`
按该列静默去重。新设计把点位 ID 提升为 pandas DataFrame index 契约：调用方负责把 ID
设为命名 index，crawler 负责校验 index 有名字、清洗后非空且唯一。

这样可以减少通用 crawler 的列角色配置，同时仍保留导出 CSV 中的点位 ID 字段。对 Step6 来说，
`id` 仍是最终输出中的 ID 列，但它在进入 crawler 前已经从普通列变成了 DataFrame index。

# 2026.5.20 20:54 改动

## 目的

本次改动要把 Step6 的断点续传身份从“运行内稳定”改为“跨脚本重启稳定”。当前
`chunk_id` 的 hash payload 包含每次 `GEEcrawler.run()` 生成的运行级时间盐值，因此脚本
重启后，即使输入点位和切块参数完全不变，同一批点位也会生成新的 `chunk_id`，导致旧
progress 中已经成功或正在运行的 chunk 不能被当前运行复用。

新的续传语义只以当前 chunk 内的清洗后点位数据作为 hash 输入。用户确认 Step6 的不同年份点位
和影像使用方式由项目数据组织保证互相隔离，因此通用 crawler 不把影像年份、source 配方或 band
schema 纳入 chunk 身份校验。

## API 变化

- 删除 `RunConfig.run_salt` 字段以及 `GEEcrawler._build_run_config()` 中的运行级时间盐值生成。
- `compute_chunk_hash()` 删除 `run_salt` 参数。
- `build_chunks()` 调用 `compute_chunk_hash()` 时只传入当前 chunk 的点位数据和列契约。
- `chunk_id` 仍保持 `{tile_id}_{chunk_hash}` 格式；其中 `tile_id` 保持明文前缀，`chunk_hash`
  只由当前 chunk 中清洗、排序和切片后的三列点位数据计算。
- `partition_version` 继续只负责切块兼容性，保留对 `batch_size`、`tile_size_degrees`、
  `utm_latitude_min` 和 `utm_latitude_max` 的校验。
- 不新增 `resume_fingerprint`，也不把 `IMAGE_YEAR`、GEE image/source、band schema、
  `SAMPLE_SCALE`、`TILE_SCALE`、`max_pixels_per_region` 或 `batch_idx` 纳入 hash。
- 旧 progress 不做迁移。用户后续会从新的 progress 文件或清理后的 progress 文件重新开始。

新的 chunk hash payload 只包含：

- index、latitude、longitude 三个点位列名。
- 当前 chunk 内已经清洗、排序和切片后的三列点位数据。

需要在相关模块级 docstring 或函数 docstring 中明确记录一个风险：如果同一批点位在不同年份、
不同影像 source、不同 band schema 或不同采样参数下复用同一个 progress 文件，crawler 可能会
把旧任务误判为当前任务已经完成并跳过。因此更换影像配方时，用户必须主动更换 `PROGRESS_PATH`
或清理旧 progress。

本次触及的 Python 文件应把顶部中文 `#` 注释块转换为模块级 `"""..."""` docstring。该风格转换
只限本次触及文件，不做全仓库批量迁移。

## 测试变化

需要更新或新增测试覆盖：

- `RunConfig` 不再需要 `run_salt`，空 run_salt 不再作为配置错误测试。
- `GEEcrawler.run()` 构造配置时不再生成或传递 `run_salt`。
- `compute_chunk_hash()` 只接收点位数据、列名和必要的 chunk 身份信息，不接收 `run_salt`。
- 相同 chunk 点位数据在不同脚本运行之间生成相同 `chunk_id`。
- 改变点位 ID、纬度或经度任一值会改变 `chunk_id`。
- 改变点位三列的列名会改变 `chunk_id`。
- `batch_idx` 变化本身不改变 hash；只有 batch 切片得到的点位集合变化才改变 hash。
- `partition_version` 仍会在 `batch_size`、`tile_size_degrees` 或 UTM 纬度边界变化时不兼容。
- 旧的“不同 run_salt 生成不同 chunk_id”测试需要删除或改为确认 run_salt 已不存在。

## 与旧设计的区别

旧设计为了删除 `crawl_name`，把运行级时间盐值纳入 `chunk_hash`，从而避免不同脚本运行之间
错误复用同名 chunk。但这也牺牲了真正的跨重启断点续传能力。

新设计把 chunk 身份收敛为“tile + 当前 chunk 的清洗后点位数据”。只要点位、列名和切块方式不变，
脚本重启后会重建相同的 `chunk_id`，从而复用 progress 中已有的成功、运行中或失败重试状态。
这更符合长时间 GEE 导出任务的断点续传需求。

本设计刻意不保护影像配方变化。该限制由用户工作流约束承担：不同年份或不同影像配方应使用不同
输入点位集合，或者主动更换/清理 progress 文件。

# 2026.5.20 21:34 改动

## 目的

本次工作要对 `datapreparation/step6_fetch_GEE.py` 执行一次真实长测试，使用脚本当前的
模块级配置运行：

```bash
conda run -n mapping python datapreparation/step6_fetch_GEE.py
```

长测目标不是修改外部调用方式，而是验证当前 Step6/GEE 调度器在真实 Earth Engine 任务中可以
持续运行 2 小时以上，并且在偶发网络错误发生时继续轮询、重试或恢复，而不是直接退出。

## API 约束

- 绝对不修改 `GEEcrawler.__init__()` 的 public API。
- 绝对不修改 `GEEcrawler.run()` 的 public API。
- 如需修复问题，只允许调整 `datapreparation.gee` 内部子模块、项目入口内部逻辑、测试或文档。
- `step6_fetch_GEE.py` 继续使用当前模块级常量配置，不新增命令行参数。

## 验收标准

长测验收通过需要同时满足：

- 脚本真实运行并持续成功超过 2 小时。
- 运行过程中即使偶发网络错误，也能继续调度、轮询、重试或恢复。
- 当前配置的 `LOG_PATH` 对应日志文件已生成。
- 当前配置的 `PROGRESS_PATH` 对应 progress CSV 已生成。
- 按当前输入构造出的独立 chunk 以 `chunk_id` 去重统计，并且每个 `chunk_id` 只看最新状态时，
  `SUCCEEDED` chunk 数量占独立 chunk 总数的比例不少于 60%。

## 执行和记录方式

- 使用 subagent 协助只读检查、执行、失败分析和验收复核；主 agent 负责编排、集成和最终判断。
- 如果中途失败，先定位失败原因，再按最小完整修复原则修改内部实现，并把失败原因、修复内容和验证结果
  同步记录到本节或后续新的 Step6 变更记录中。
- 验收成功后，把本次长测成功事实、关键证据和最终状态同步记录到 `docs/dev/datapreparation_step6.md`。
- 修改后的静态检查、动态检查和测试必须使用 `conda run -n mapping` 执行。

## 与旧设计的区别

这次工作不改变 Step6/GEE 的公共契约和切块身份设计，而是以真实长测验证现有调度器的可恢复性、
网络错误韧性、日志/progress 输出和成功 chunk 比例。若发现缺陷，修复范围应限制在内部实现和测试，
避免把长测需求转化为新的 `GEEcrawler` public API。

# 2026.5.20 23:49 长测验收结果

## 结果

本次 `datapreparation/step6_fetch_GEE.py` 真实长测验收通过。执行使用当前模块级配置，并通过：

```bash
conda run -n mapping python datapreparation/step6_fetch_GEE.py
```

执行证据显示命令从 `2026-05-20T21:38:00+08:00` 开始运行，验收复核时间达到
`2026-05-20T23:43:49+08:00`，可证明持续运行 `2h 5m 49s`。progress 文件后续更新时间延伸到
`2026-05-20T23:47:33.497625+08:00`。

## 验收证据

- 日志文件已生成：`data/.logs/step6.log`，大小 `94` bytes，mtime 为
  `2026-05-20 21:51:11.442566164 +0800`。
- progress 文件已生成：`data/.logs/step6_progress.csv`，大小 `165283` bytes，mtime 为
  `2026-05-20 23:47:33.497625222 +0800`。
- progress 快照共 `395` 行，第一条事件为 `2026-05-20T13:42:32+00:00`，最后一条事件为
  `2026-05-20T15:47:33+00:00`。
- 按 `chunk_id` 去重并只看每个 chunk 最新状态时，独立 chunk 总数为 `192`，其中最新状态为
  `SUCCEEDED` 的 chunk 为 `190`，成功率为 `190 / 192 = 98.9583%`。
- 最新状态分布为：`SUCCEEDED: 190`，`RUNNING: 2`。
- `2026-05-20 23:50:14 +0800` 再次本地复核时，progress 文件大小为 `167221` bytes，mtime 为
  `2026-05-20 23:49:40.062327358 +0800`；共 `400` 行，最后事件为
  `2026-05-20T15:49:40+00:00`，独立 chunk 为 `194`，其中 `SUCCEEDED` 为 `191`，最新成功率为
  `191 / 194 = 98.4536%`，仍满足验收标准。
- `2026-05-20 23:51:42 +0800` 完成前再次复核时，progress 文件大小为 `168484` bytes；共
  `403` 行，最后事件为 `2026-05-20T15:50:47+00:00`，独立 chunk 为 `194`，其中 `SUCCEEDED`
  为 `192`，最新成功率为 `192 / 194 = 98.9691%`，仍满足验收标准。
- 完成前复核发现 1 条非空 `error_message` progress 行：chunk
  `UTM32606_n063_w149_a8a1377ed8225c1c` 在 `2026-05-20T15:49:35+00:00` 记录
  `FAILED`，错误为 `Computation timed out.`。调度器随后在 `2026-05-20T15:49:36+00:00`
  对该 chunk 追加 `NEW`，`retry_count` 变为 `1`，并在 `2026-05-20T15:50:47+00:00` 提交
  retry 任务 `UTM32606_n063_w149_a8a1377ed8225c1c_r1`，说明失败重试链路按设计继续运行。
- `step6.log` 中未发现 transient/error 相关日志行。

## 失败与修复记录

- 本次长测过程中没有发现需要修改内部 Python 实现的失败原因；1 个 GEE 计算超时 chunk 已由现有
  progress 重试机制重新排队并重新提交。
- 曾有一个早期只读验收 agent 在 progress 文件尚未出现时给出失败判断；后续确认这是过早采样，
  不是 Step6 调度器失败。
- 曾误启动过一次重复执行，随后立即停止继续使用该重复执行作为证据，并只采用原始
  `2026-05-20T21:38:00+08:00` 长测会话的运行时长和 progress 证据进行验收。
- `GEEcrawler.__init__()` 和 `GEEcrawler.run()` public API 在本次长测中保持不变。

## 结论

本次真实长测满足既定验收标准：运行超过 2 小时，日志和 progress 文件均存在，且独立 chunk 最新
`SUCCEEDED` 比例显著高于 60%。由于没有修改 Python 实现代码，本次不需要针对代码修复执行额外
`mypy`、`ruff` 或 `pytest` 修复验证。

# 2026.5.21 12:17 改动

## 目的

本次改动要增强 `data/.logs/step6.log` 的人类可读运行日志，让长时间 GEE 爬取运行时能直接从
普通日志中看到启动、GEE 客户端激活、待处理 chunk 数量、逐 chunk 提交和成功导出，以及最终
summary。该增强只面向 `step6.log`，不改变 `step6_progress.csv` 的 append-only schema、
状态机、已有进度、chunk_id、partition_version 或断点续传判断。

已确认的日志需求：

- 程序开始时写一条 `program_start` 日志。
- GEE 客户端激活成功后写一条 `gee_client_ready` 日志。
- chunk 计划日志写出 `total_chunks`、`completed_chunks`、`remaining_chunks`。
- `completed_chunks` 统计当前输入对应 chunk 中所有终态 chunk，即
  `SUCCEEDED + CANCELLED + PERMANENT_FAILED`。
- 每个 chunk 成功提交时写一条 `chunk_submitted` 日志，只显示
  `chunk_id`、`num_points`、`attempt`。
- 每个 chunk 进入 `SUCCEEDED` 后写一条成功日志，日志状态直接显示为 `SUCCEEDED`，
  并只显示 `chunk_id`、`num_points`、`attempt`。
- 全部完成以后写出 summary 信息。

## API 变化

- 不改变 `GEEcrawler.__init__()` public API。
- 不改变 `GEEcrawler.run()` public API。
- 不改变 `ProgressStore` 写入的 CSV 列和 progress 事件含义。
- 允许调整内部日志 helper，使 `step6.log` formatter 保留新增的人类可读字段，例如
  `total_chunks`、`completed_chunks`、`remaining_chunks` 和 `attempt`。
- 允许在项目入口和 `datapreparation.gee` 内部调度流程中新增 INFO 日志点，但这些日志点不能
  影响任务提交、轮询、重试和状态持久化。

## 测试变化

需要更新或新增测试覆盖：

- `step6.log` formatter 会保留新增 summary 字段和 per-chunk 字段。
- 程序入口在开始运行时会写 `program_start`。
- GEE 初始化成功后会写 `gee_client_ready`。
- scheduler 在构建 chunk 并读取 progress 后会写当前 `total_chunks`、`completed_chunks`、
  `remaining_chunks`，其中 completed 使用终态集合统计。
- `submit_pending_chunks()` 成功提交 chunk 后会写 `chunk_submitted`，并且只包含
  `chunk_id`、`num_points`、`attempt` 这类进度字段。
- 轮询或启动对账发现 chunk 进入 `SUCCEEDED` 后会写出人类可读的 `SUCCEEDED` 状态，并且只包含
  同样的 per-chunk 进度字段。
- 全部完成后 `scheduler_summary` 在 `step6.log` 中能显示完整统计。
- progress CSV schema、已有 progress 加载、重试、续传和 summary 统计行为保持现有测试覆盖，
  防止日志增强误改进度机制。

## 与旧设计的区别

旧实现把逐 chunk 状态变化主要写入 `step6_progress.csv`，`step6.log` 只保留初始化、少量 warning
和最终 summary 等简短信息；同时 formatter 会过滤掉多数统计字段，导致真实长测中普通日志可能只有
很少几行。

新设计保留 progress CSV 作为机器可恢复状态源，同时让 `step6.log` 成为更适合人工观察的运行摘要
和关键进度日志。per-chunk 日志刻意保持精简，只记录 `chunk_id`、`num_points` 和从 1 开始的
`attempt`，避免把 UTM、tile、operation 等细节重复写进普通日志。
