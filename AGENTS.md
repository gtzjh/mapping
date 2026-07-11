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
`model0/main.py`, or evaluator-specific tests and documentation.

For evaluator changes:

1. Keep evaluator logic separate from AutoGluon training and predictor cleanup; training stays in `model0/models.py`, and orchestration stays in `model0/main.py`.
2. Run focused `pytest` and `ruff` checks for changed Python files.

## Environment Enforcement

- Run Python scripts, linters, type checkers, and tests with `conda run -n mapping2 <command>` (or an equivalent explicit activation).
- Run R scripts and tests from the repository root with `Rscript <file>`; no Conda activation is required.
