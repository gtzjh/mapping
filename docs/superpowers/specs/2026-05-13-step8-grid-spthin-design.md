# Step8 固定网格 spThin 设计

## 背景

`datapreparation/step8_spThin.R` 当前按年度 parquet 文件处理数据：
读取整个文件，按原始 `species` 统计记录数，只对排名前
`TOP_SPECIES_FRACTION` 的物种逐物种调用 `spThin`。实际运行中，
高记录数物种仍可能让 `spThin` 占用过高内存。

本次调整把稀疏化范围改为固定经纬度网格。输入文件仍一次性读入
内存，但每次只把一个网格的数据送入重复坐标折叠和 `spThin`，
以降低单次计算压力。Step8 默认从 `data/GBIF_after_GEE` 读取
step7 输出的 parquet 文件。

## 目标

- 每个输入 parquet 文件仍输出一个同名 parquet 文件。
- 按固定 `10° x 10°` 经纬度网格分块处理。
- 不做网格缓冲区。
- 不做跨网格冲突协调；相邻网格边界附近可能保留距离较近的点。
- 不再做物种选择；删除 `TOP_SPECIES_FRACTION` 和
  `select_top_species()` 流程。
- 每个网格内把所有记录临时视为同一个物种参与稀疏化。
- 原始 `species` 列保留在输出中，但不参与分组、筛选或
  `spThin` 的物种定义。
- 同一网格内完全相同经纬度的记录先折叠，只保留原始顺序最靠前
  的一条，即使这些记录来自不同原始物种。

## 非目标

- 不实现 out-of-core parquet 分批读取。
- 不引入新的 R 包依赖。
- 不并行处理网格或文件。
- 不保证跨网格边界的全局最小距离。
- 不改变输出目录、日志路径、parquet 文件命名方式。
- Step8 输入目录按流水线文档对齐为 `data/GBIF_after_GEE`。

## 配置

在 `datapreparation/step8_spThin.R` 顶部配置区新增：

```r
GRID_CELL_SIZE_DEGREES <- 10
```

注释说明：固定网格边长，单位为经纬度度数，必须为正数。按用户要求，
不新增独立的 `validate_grid_cell_size()` 函数。

保留：

- `THIN_DISTANCE_KM`
- `THIN_REPS`
- `MAX_DELETION_RATIO`
- `RANDOM_SEED`
- 输入、输出、日志路径配置，其中 `INPUT_DIR` 默认值为
  `data/GBIF_after_GEE`
- 经纬度列名配置

删除：

- `TOP_SPECIES_FRACTION`
- 与物种排名选择直接相关的文件级配置和日志字段

## 数据流

1. `process_input_file()` 从 `data/GBIF_after_GEE` 默认输入目录一次性
   读取输入 parquet 到 data frame。
2. 校验经纬度列存在。若存在原始 `species` 列，输出中保持原样；
   该列不再作为处理必需列。
3. 添加内部列：
   - `.step8_row_id`：记录原始行号，用于恢复输出顺序。
   - `.step8_grid_id`：固定网格编号。
   - `.step8_thin_species`：统一填入一个固定值，供 `spThin` 作为
     `spec.col`。
4. 用 `floor(longitude / GRID_CELL_SIZE_DEGREES)` 和
   `floor(latitude / GRID_CELL_SIZE_DEGREES)` 生成网格索引，再组合成
   稳定的网格编号。
5. 按网格编号稳定排序后串行迭代。
6. 每个网格内执行：
   - 折叠完全重复的经纬度，只保留 `.step8_row_id` 最小的代表记录。
   - 若代表记录少于 2 条，直接保留代表记录。
   - 否则调用 `spThin::thin()`，其中 `spec.col` 使用
     `.step8_thin_species`。
   - 从代表记录中回连 `spThin` 保留的经纬度，得到当前网格保留行。
7. 文件级处理收集所有网格保留的 `.step8_row_id`。
8. 全部网格处理完成后，用保留行号从全量数据筛出输出，按
   `.step8_row_id` 恢复原始顺序，删除内部列。
9. 通过现有原子写 parquet 流程写入输出文件。

## 函数边界

保留并小幅调整现有通用函数：

- `validate_required_columns()`
- `collapse_duplicate_coordinates()`
- `run_spthin()`
- `pick_thinned_representatives()`
- `write_parquet_atomic()`
- `list_input_files()`

移除原物种选择函数和流程：

- 删除 `select_top_species()`。
- 删除按原始物种逐个调用 `process_species_data()` 的文件级流程。

新增或改造的函数：

- `assign_grid_cells(data, lon_col, lat_col, grid_cell_size_degrees)`  
  返回带 `.step8_grid_id` 的数据。该函数不做网格大小校验，只按传入
  参数分配网格。

- `process_grid_data(grid_data, lat_col, lon_col, thin_distance_km, reps,
  thin_runner, max_deletion_ratio)`  
  处理一个网格内的全部记录，返回保留数据和删除统计。它使用内部
  `.step8_thin_species` 列，而不是原始 `species` 列。

- `process_file_data_by_grid(data, lat_col, lon_col, grid_cell_size_degrees,
  thin_distance_km, reps, thin_runner, max_deletion_ratio)`  
  文件内处理入口：添加内部列，分配网格，逐网格处理，合并保留行号，
  恢复顺序并删除内部列。

## 日志

文件级日志记录：

- 输入文件路径
- 输入行数
- 网格大小
- 网格数量
- 输出行数
- 删除行数
- 删除比例
- 输出路径

网格级日志记录：

- `grid_id`
- 网格输入行数
- 折叠重复坐标删除行数
- `spThin` 删除行数
- 网格总删除行数
- 网格删除比例

若文件级或网格级删除比例超过 `MAX_DELETION_RATIO`，沿用现有
warning 日志行为。

## 错误处理

- 输入文件缺失经纬度列时停止处理并给出明确错误。
- 输入数据已有保留内部列时停止处理，避免覆盖用户数据。
- `spThin` 在某个网格内报错时，日志记录 `grid_id` 和错误信息后停止
  当前文件处理。
- 写出仍使用临时 parquet 文件和同目录 rename，保持现有原子写语义。

## 测试

更新 `tests/test_step8_spThin.R`：

- 验证固定网格编号稳定生成，包括负经纬度。
- 验证同一输入文件会按网格分别调用稀疏化。
- 验证输出按原始行号顺序恢复。
- 验证不同原始物种但同一网格内同坐标的记录会折叠为最早一条。
- 验证相邻网格内距离很近的记录可以同时保留，明确无跨网格协调契约。
- 验证原始 `species` 列保留在输出中，但不参与 `spThin` 分组。

测试运行命令必须使用仓库指定 Conda 环境：

```bash
conda run -n mapping Rscript tests/test_step8_spThin.R
```

## 文档更新

更新 `README.md` 的 Step8 说明：

- 移除“仅对前 1% 物种串行执行 `spThin`”。
- 说明当前流程按固定 `10° x 10°` 网格处理。
- 说明每个网格内所有记录被视为同一稀疏化对象。
- 说明跨网格边界不做距离协调。
