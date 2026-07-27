## Scope

These rules apply to all repository changes. The sections below add requirements for
country and region code data, `datapreparation/`, and the model0 evaluator.

## Country And Region Code Policy

- In country or region code columns, `"NA"` is the valid ISO 3166-1 alpha-2 code for Namibia, not a missing value.
- Use an explicit NA policy when reading country or region code data: for example, `keep_default_na=False` in pandas and explicit `na.strings` in R.
- Before filtering missing values from these columns, confirm that valid `"NA"` values are preserved.

## `datapreparation/` Rules

These rules apply to directly runnable preprocessing entry scripts. They do not apply to
`__init__.py`, `utils/`, internal helper modules, or `.archive/`.

1. Treat entry scripts as independent by default; do not rely on file-local variables from other scripts.
2. User-adjustable file-level configuration must:
   - use uppercase naming;
   - be grouped after the module description and imports, before the main logic; and
   - include a short comment stating its purpose, default value, format, or unit.
3. Keep a Chinese comment block at the top of each entry script, within 50 lines where practical. When applicable, it must cover:
   - the purpose of the module;
   - the core processing flow;
   - reference documentation;
   - input directories and input file naming;
   - output directories and output file naming;
   - parameters that users need to configure;
   - other important notes.
4. After modifying an entry script, update its comment block when needed so it remains consistent with the script's behavior, inputs, outputs, and configuration.

## Model0 Evaluator Development Workflow

These rules apply only when a change touches `model0/evaluator.py`, its public use in
`model0/main_binary.py`, or evaluator-specific tests and documentation.

For evaluator changes:

1. Keep evaluator logic separate from AutoGluon training and predictor cleanup; training stays in `model0/models.py`, and orchestration stays in `model0/main_binary.py`.
2. Run focused `pytest` and `ruff` checks for changed Python files.

## Environment Enforcement

- Run Python scripts, linters, type checkers, and tests with `conda run -n mapping2 <command>` (or an equivalent explicit activation).
- Run R scripts and tests from the repository root with `Rscript <file>`; no Conda activation is required.


# 运行前检查

用户会在推送到云服务器前安排agent先检查，要注意：
- 云服务器是100C300G的配置，不用担心内存压力问题
- 云服务器的环境与本地一致，并且安装好了autogluon，因此不用担心环境问题
- 云服务器上的duckdb已经下载好了spatial模块，因此不用担心这个问题
- 在云服务器上是从项目根目录运行 `python model0/main_binary.py` 或 `python model0/main_multiclass.py`，因此不用担心包的导入问题
- 无论成功还是失败都调用 `.run.sh 80` 是为了防止云服务器长期空转而被服务商关闭，因此不用关心这个问题
- `sync` 将会由用户手动同步，所以不用担心这个问题
- 不要在本地运行空间切分测试

# Ruff校验
本项目要求模块顶部全局变量的注释的井号全部对齐，不需要管ruff对这一点的校验要求
