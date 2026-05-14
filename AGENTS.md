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

## Execution Preferences

- When adding or modifying a `datapreparation/` module, organize the top Chinese module comment and module-level parameter section before implementing the main logic.

## Environment Enforcement

- For this repository, all static checks, dynamic checks, and any test execution must use the local Conda environment named `mapping`.
- Do not run checks or tests in any default/system environment.
- When using python, use `conda run -n mapping <command>` (or an equivalent explicit activation of the `mapping` environment) for tools such as linters, type checkers, scripts, and test runners.
- When excuting R command, just run `Rscript xxxx.R` in the root of the project dir，DO NOT need to execute `conda run -n mapping <command>` for conda activation.