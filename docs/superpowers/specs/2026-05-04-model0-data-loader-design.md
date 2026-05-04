# model0 data_loader 设计规格

日期：2026-05-04

## 背景

`model0/data_loader.py` 负责为 `model0` 的 AutoGluon 多分类实验组装训练数据。输入数据来自 `data/GBIF_after_GEE/` 下按年份输出的 parquet 文件，致敏物种清单来自 `data/allergen_data_speciesKey.csv`。本轮设计只覆盖 `model0/data_loader.py`，不修改 `model0/main.py` 或训练入口。

## 目标

实现 `load_dataset()`，返回一个 pandas DataFrame，用于多分类训练：

- 每个选中的致敏物种保留原始 `species` 名称，作为独立类别。
- 所有未选中的记录统一标记为 `negative`，包括非致敏物种和未被选择的其他致敏物种。
- 不对 `negative` 做抽样，保留全部记录。
- 只返回模型需要的列：`decimalLatitude`、`decimalLongitude`、`A00` 到 `A63`、`species`。
- 使用 DuckDB 直接读取目录下 parquet，先过滤再转 pandas，避免全量读入内存。

## 非目标

- 不修改 `model0/main.py`。
- 不新增命令行参数。
- 不支持国家筛选、经纬度 bbox 筛选或负样本抽样。
- 不保存类别统计文件，只通过 logger 打印。
- 不把 `countryCode`、`continent`、`year`、`family`、`genus` 等字段作为模型特征。

## 公开接口

保留当前函数签名：

```python
def load_dataset(
    dataset_path: Path | str,
    year: int | tuple[int, int] | None = None,
    continent: str | list[str] | None = None,
    selected_species_list: set[str] | list[str] | None = None,
) -> pd.DataFrame:
    raise NotImplementedError
```

参数语义：

- `dataset_path`：目录路径，读取其中所有 `*.parquet`。
- `year`：`None` 表示不过滤；`int` 表示单一年份；`tuple[int, int]` 表示闭区间。
- `continent`：`None` 表示不过滤；`str` 或 `list[str]` 表示按 `continent` 精确匹配。
- `selected_species_list`：`None` 表示全部致敏物种作为正类；传入列表或集合时，只把这些致敏物种作为正类，其他物种转为 `negative`。

## 内部结构

采用 helper 函数拆分方案，`load_dataset()` 作为唯一公开入口：

- `_get_allergenic_species()`：读取致敏物种清单，使用 `keep_default_na=False`，避免把 `"NA"` 误读为缺失。
- `_LoadDatasetConfig`：Pydantic 模型，统一规范化和校验 `dataset_path`、`year`、`continent`、`selected_species_list`。
- `_resolve_positive_species()`：根据致敏清单和 `selected_species_list` 生成最终正类集合，并校验用户输入的物种必须在致敏清单内。
- `_quote_duckdb_identifier()` 和 `_quote_duckdb_string_literal()`：集中处理 DuckDB SQL 转义。
- `_build_dataset_query()`：生成读取 parquet、过滤和重标记 `species` 的 SQL。
- `_validate_required_columns()`：在查询前检查输入 parquet 是否包含必需列。
- `_log_species_counts()`：按最终 `species` 标签统计并打印记录数。

## Pydantic 校验

`_LoadDatasetConfig` 负责输入形状和基本约束：

- `dataset_path` 转为 `Path`，必须存在且是目录，目录下必须有 parquet 文件。
- `year` 必须为 `None`、整数或二元整数 tuple；tuple 使用闭区间且 `start <= end`。
- `continent` 统一转为 tuple，去除前后空格并去重；空字符串报错。
- `selected_species_list` 统一转为 tuple，去除前后空格并去重；空集合或空字符串报错。
- 固定输出列和 parquet 匹配模式作为模型字段默认值暴露，避免在函数体内散落可配置常量。

致敏清单成员关系不放进 Pydantic 模型内，而由 `_resolve_positive_species()` 校验，因为它依赖从文件读取的领域数据。

## 数据流

1. `load_dataset()` 创建 `_LoadDatasetConfig`。
2. `_get_allergenic_species()` 读取全部致敏物种。
3. `_resolve_positive_species()` 得到最终正类集合。
4. 使用 DuckDB `DESCRIBE` 或等价 schema 查询检查必需列。
5. `_build_dataset_query()` 生成 SQL：
   - 从 `dataset_path/*.parquet` 读取数据。
   - 根据 `year` 和 `continent` 追加过滤条件。
   - 使用 `CASE WHEN species IN (<positive species literals>) THEN species ELSE 'negative' END AS species` 生成标签。
   - 选择 `decimalLatitude`、`decimalLongitude`、`A00` 到 `A63`、`species`。
6. DuckDB 执行查询并转成 pandas DataFrame。
7. 如果结果为空，抛出 `ValueError`。
8. `_log_species_counts()` 打印最终类别计数。
9. 如果某个正类在过滤后没有记录，记录 warning，不抛错。
10. 返回 DataFrame。

## 错误处理

- `dataset_path` 不存在：`FileNotFoundError`。
- `dataset_path` 不是目录：`NotADirectoryError`。
- 目录中没有 parquet：`FileNotFoundError`。
- 参数类型、空字符串、年份区间错误：Pydantic `ValidationError`。
- `selected_species_list` 含有不在致敏清单里的物种：`ValueError`。
- 输入 parquet 缺少必需列：`ValueError`，错误信息列出缺失列。
- 查询结果为空：`ValueError`，错误信息说明筛选条件可能过窄。

## 测试和验证

本项目 Python data-science 模式默认不强制新增测试。实现后建议做轻量验证：

- 在 `mapping` conda 环境中导入 `model0.data_loader`。
- 用 `data/GBIF_after_GEE` 和单一年份加载小范围数据，确认返回列和标签。
- 用非法 `selected_species_list` 确认会报错。
- 用不存在目录、错误年份区间、空 continent 确认 Pydantic 校验生效。
- 运行 Ruff 检查和格式化目标文件。

## 已确认决策

- 任务类型是多分类，不是二分类。
- `negative` 保留全部记录，不抽样。
- 第一版只支持 `year` 和 `continent` 过滤。
- `year` tuple 表示闭区间。
- 类别统计只通过 logger 打印，`load_dataset()` 只返回 DataFrame。
- `selected_species_list=None` 时使用全部致敏物种作为正类。
- `selected_species_list` 中不在致敏清单内的物种直接报错。
- 本轮只处理 `model0/data_loader.py`。
