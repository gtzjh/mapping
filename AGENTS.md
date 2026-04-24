# Project-Specific Agent Rules

This file defines repository-specific rules for `/home/junhong/mapping`.

If this file conflicts with higher-priority system or runtime instructions, the higher-priority instructions win.

## Scope

- These rules apply to the entire repository.
- These rules apply to all new code, refactors, and documentation updates unless the user explicitly asks otherwise.
- `DataPreparation/` is the data preprocessing directory and follows stricter module-organization rules.
- The `step6*` modules may collaborate across files, but they must still follow the rule of not hardcoding configurable constants inside function bodies.

## Command-Line Argument Policy

- Unless the user explicitly requests command-line arguments, do not add, expose, or rely on command-line parameter input.
- When designing or refactoring modules, do not provide command-line argument parsing by default.
- Do not introduce new uses of `argparse`, `sys.argv`, `commandArgs()`, `click`, or similar command-line parsing mechanisms unless the user explicitly asks for them.
- Prefer direct function parameters, configuration files, or in-module constants that match existing repository practice.
- If the user explicitly requests command-line support, keep it minimal, document it clearly, and avoid changing unrelated module interfaces.

## General Function Rules

1. Do not place hardcoded configurable constants inside function bodies.
2. Any constant that may need adjustment must be exposed in the function signature and passed explicitly by the caller.
3. If a constant is used only inside one function, it must still be defined in the function signature as a default parameter instead of being declared inside the function body.
4. If multiple functions share the same parameters, define them at a higher-level entry point and pass them down explicitly through function arguments.
5. Built-in sentinel values such as `None`, `True`, and `False` are not considered business constants under this rule.

## `DataPreparation/` Rules

1. Modules in `DataPreparation/` should be treated as independent preprocessing scripts by default. Except for the `step6*` series, do not rely on file-local variables from other modules.
2. In each module, any variable that needs user configuration and is used only within that file must:
   - use uppercase naming;
   - be placed together at the top of the module;
   - appear after the module description and imports, and before the main logic;
   - include a short comment describing its purpose, default value, format, or unit.
3. The `step6*` series may be split into collaborating modules, but shared parameters must still be managed through explicit interfaces, shared configuration, or module-level constants. Do not scatter them inside function bodies.
4. Every module under `DataPreparation/` must begin with a short Chinese comment block at the top of the file, and it should be kept within 50 lines whenever possible.
5. The Chinese comment block must cover:
   - the purpose of the module;
   - the core processing flow;
   - reference documentation;
   - input directories and input file naming;
   - output directories and output file naming;
   - parameters that users need to configure;
   - other important notes.
6. The top comment block should help a new maintainer understand and run the module quickly, and should avoid long background explanations.
7. After modifying any module under `DataPreparation/`, always re-check the top Chinese comment block and update it if needed so that it remains consistent with the module's actual functionality, processing flow, inputs, outputs, configurable parameters, and important notes.

## Execution Preferences

- When adding or modifying a `DataPreparation/` module, organize the top Chinese module comment and module-level parameter section before implementing the main logic.
- If you find configurable constants inside a function body, move them to the function signature or module top by default instead of leaving them in place.
