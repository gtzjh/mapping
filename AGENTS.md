## Scope

- These rules apply to the entire repository.
- These rules apply to all new code, refactors, and documentation updates unless the user explicitly asks otherwise.
- `datapreparation/` is the data preprocessing directory and follows stricter module-organization rules.
- The `step6*` modules may collaborate across files through explicit interfaces or shared configuration when needed.

## Country And Region Code Policy

- Some datasets contain country or region code columns where the string `"NA"` is a valid ISO 3166-1 alpha-2 code for Namibia, not a missing value.
- When using R, Python, shell tools, spreadsheets, databases, or any other software to read, write, convert, or filter country/region codes, preserve `"NA"` as a literal string unless the data source explicitly marks the cell as missing.
- In Python/pandas, avoid default NA parsing for country code lookup tables; use options such as `keep_default_na=False` or an equivalent explicit NA policy.
- In R, avoid default CSV NA parsing that treats `"NA"` as missing for country code lookup tables; set `na.strings` explicitly so only true blanks or documented sentinels become missing.
- Do not use generic `dropna()`, `na.omit()`, `complete.cases()`, or similar operations on country/region code columns without first confirming they will not remove valid `"NA"` country code values.

## `datapreparation/` Rules

1. Modules in `datapreparation/` should be treated as independent preprocessing scripts by default. Except for the `step6*` series, do not rely on file-local variables from other modules.
2. In each module, any variable that needs user configuration and is used only within that file must:
   - use uppercase naming;
   - be placed together at the top of the module;
   - appear after the module description and imports, and before the main logic;
   - include a short comment describing its purpose, default value, format, or unit.
3. The `step6*` series may be split into collaborating modules, but shared parameters must still be managed through explicit interfaces, shared configuration, or module-level constants.
4. Every module under `datapreparation/` must begin with a short Chinese comment block at the top of the file, and it should be kept within 50 lines whenever possible.
5. The Chinese comment block must cover:
   - the purpose of the module;
   - the core processing flow;
   - reference documentation;
   - input directories and input file naming;
   - output directories and output file naming;
   - parameters that users need to configure;
   - other important notes.
6. The top comment block should help a new maintainer understand and run the module quickly, and should avoid long background explanations.
7. After modifying any module under `datapreparation/`, always re-check the top Chinese comment block and update it if needed so that it remains consistent with the module's actual functionality, processing flow, inputs, outputs, configurable parameters, and important notes.

## Step6 / GEE Development Workflow

These rules apply only when a change touches one or more of the following targets:

- `datapreparation/gee/`
- `datapreparation/step6_fetch_GEE.py`
- `datapreparation/step6_gee_sources.py`

They do not apply to unrelated modules, including later pipeline steps.

For Step6 / GEE changes, follow this required sequence:

1. Before proposing or editing code, read `docs/dev/datapreparation_step6.md`. Treat it as the development and usage guide for Step6 / GEE, including the current architecture, public contracts, goals, and historical change notes.
2. Discuss the change with the user first. Use the `brainstorming` skill to analyze the request, and ask clarifying questions one at a time until the requirement, constraints, and success criteria are clear. Expect that the initial request may omit important details.
3. After the requirement is clear, restate it as a concise requirement summary and ask the user to review it. If the user does not approve, keep iterating through clarification and summary until the user accepts the direction.
4. After the user approves the requirement summary, distill the change plan into a Step6 / GEE change note and write it into `docs/dev/datapreparation_step6.md` under a new level-1 heading with the current date and time, for example:

   ```markdown
   # 2026.5.20 17:00 改动
   ```

5. The `docs/dev/datapreparation_step6.md` change note should focus on:
   - the purpose of the change;
   - the APIs that need to change and why;
   - the tests that need to change or be added and why;
   - how the accepted change differs from the previous plan, architecture, or documented behavior.

   The change note does not need to include the exact code patch.
6. After updating `docs/dev/datapreparation_step6.md`, ask the user to review that document update. If the user does not approve it, revise `docs/dev/datapreparation_step6.md` until the user approves.
7. After the user approves the `docs/dev/datapreparation_step6.md` update, use the Superpowers planning workflow to write the detailed implementation plan. This plan should include concrete code-level changes, but it does not need another user review before execution.
8. Use subagents to execute the approved implementation plan when the environment supports subagents. If subagents are unavailable, state that clearly and have the main agent execute the same plan.
9. After the implementation is complete, run verification until it passes. At minimum, Step6 / GEE Python verification must include relevant `pytest`, `mypy`, and `ruff` checks, all run with `conda run -n mapping`.
10. After writing the `docs/dev/datapreparation_step6.md` change note, ask the user whether to run a long real execution test of at least 30 minutes. If the user agrees, run:

    ```bash
    conda run -n mapping python datapreparation/step6_fetch_GEE.py
    ```

    If the user declines the long execution test, run only the required `pytest`, `mypy`, and `ruff` verification for the change.

## Model0 Evaluator Development Workflow

These rules apply only when a change touches `model0/evaluator.py`, its public use in
`model0/main.py`, or evaluator-specific tests and documentation.

For evaluator changes:

1. Before editing code, read `docs/dev/model0_evaluator.md` and treat it as the current usage guide for evaluator goals, public APIs, outputs, tests, and notes.
2. If the change affects evaluator public APIs, output files, logging behavior, or test expectations, update `docs/dev/model0_evaluator.md` in the same change.
3. Keep evaluator logic separate from AutoGluon training and predictor cleanup; training stays in `model0/models.py`, and orchestration stays in `model0/main.py`.
4. Run relevant evaluator verification with `conda run -n mapping`, including focused `pytest`, `mypy`, `ruff`, and `py_compile` checks for changed Python files.

## Execution Preferences

- When adding or modifying a `datapreparation/` module, organize the top Chinese module comment and module-level parameter section before implementing the main logic.

## Environment Enforcement

- For this repository, all static checks, dynamic checks, and any test execution must use the local Conda environment named `mapping`.
- Do not run checks or tests in any default/system environment.
- When using python, use `conda run -n mapping <command>` (or an equivalent explicit activation of the `mapping` environment) for tools such as linters, type checkers, scripts, and test runners.
- When excuting R command, just run `Rscript xxxx.R` in the root of the project dir，DO NOT need to execute `conda run -n mapping <command>` for conda activation.
