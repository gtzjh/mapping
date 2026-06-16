# Model0 Data Module Decoupling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `model0/data_clean.py` and `model0/data_loader.py` production-decoupled while allowing each to import only the shared `utils` layer from project-local modules.

**Architecture:** Keep both modules independent by duplicating the small stable dataframe contract constants inside each file. Protect that boundary with static import tests and protect the duplicated contract with equality tests. Do not introduce a shared schema module or move constants into `utils`.

**Tech Stack:** Python, pandas, pytest, Ruff, AST import parsing, `conda run -n mapping` for all checks.

---

### Task 1: Protect the Module Boundary in Tests

**Files:**
- Modify: `tests/test_data_loader_api.py`

- [ ] **Step 1: Add test helpers for project-local import roots**

Ensure the top of `tests/test_data_loader_api.py` includes `ast` and a helper
that reads a Python module and returns import roots:

```python
import ast
```

```python
def _project_import_roots(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))

    import_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            import_roots.update(
                alias.name.split(".", maxsplit=1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            import_roots.add(node.module.split(".", maxsplit=1)[0])

    return import_roots
```

- [ ] **Step 2: Add the static import boundary test**

Add this test to `tests/test_data_loader_api.py`:

```python
def test_data_clean_and_data_loader_only_import_utils_from_project_modules() -> None:
    project_modules = {path.stem for path in MODEL0_DIR.glob("*.py")}
    allowed_project_imports = {"utils"}

    for module_name in ("data_clean", "data_loader"):
        module_path = MODEL0_DIR / f"{module_name}.py"
        forbidden_imports = (
            _project_import_roots(module_path)
            .intersection(project_modules)
            .difference(allowed_project_imports)
        )

        assert forbidden_imports == set()
```

- [ ] **Step 3: Add a contract consistency test**

Add `import data_clean  # noqa: E402` beside the existing `data_loader` import,
then add this test:

```python
def test_data_clean_and_data_loader_share_equal_dataframe_contract_values() -> None:
    assert data_clean.SPECIES_COLUMN == data_loader.SPECIES_COLUMN
    assert data_clean.GENUS_COLUMN == data_loader.GENUS_COLUMN
    assert data_clean.FAMILY_COLUMN == data_loader.FAMILY_COLUMN
    assert data_clean.LABEL_COLUMN == data_loader.LABEL_COLUMN
    assert data_clean.LATITUDE_COLUMN == data_loader.LATITUDE_COLUMN
    assert data_clean.LONGITUDE_COLUMN == data_loader.LONGITUDE_COLUMN
    assert data_clean.FEATURE_COLUMNS == data_loader.FEATURE_COLUMNS
    assert data_clean.BACKGROUND_LABEL == data_loader.BACKGROUND_LABEL
```

- [ ] **Step 4: Run the new boundary test and confirm it fails**

Run:

```bash
conda run -n mapping pytest tests/test_data_loader_api.py::test_data_clean_and_data_loader_only_import_utils_from_project_modules -q
```

Expected: FAIL because `model0/data_loader.py` imports `data_clean`.

### Task 2: Make `data_loader.py` Own Its Contract Locally

**Files:**
- Modify: `model0/data_loader.py`

- [ ] **Step 1: Replace the `data_clean` import with local typing support**

In `model0/data_loader.py`, remove:

```python
from data_clean import (
    BACKGROUND_LABEL,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    SPECIES_COLUMN,
    TargetLevel,
)
```

Add this standard-library import near the existing imports:

```python
from typing import Literal
```

- [ ] **Step 2: Add local dataframe contract constants**

After `logger` setup and before `GRID_ID_COLUMN`, add:

```python
TargetLevel = Literal["species", "genus", "family"]

# 输入列
SPECIES_COLUMN = "species"
GENUS_COLUMN = "genus"
FAMILY_COLUMN = "family"
LABEL_COLUMN = "label"
LATITUDE_COLUMN = "decimalLatitude"
LONGITUDE_COLUMN = "decimalLongitude"
FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))

# 负样本统一标签
BACKGROUND_LABEL = "background"
```

Keep the existing `TARGET_LEVEL_SPECIES`, `TARGET_LEVEL_GENUS`, and
`TARGET_LEVEL_FAMILY` definitions based on those local constants.

- [ ] **Step 3: Run focused API tests**

Run:

```bash
conda run -n mapping pytest tests/test_data_loader_api.py -q
```

Expected: PASS.

### Task 3: Verify Focused Behavior and Lint

**Files:**
- Verify: `model0/data_clean.py`
- Verify: `model0/data_loader.py`
- Verify: `tests/test_data_clean.py`
- Verify: `tests/test_data_loader.py`
- Verify: `tests/test_data_loader_api.py`

- [ ] **Step 1: Run focused model0 data tests**

Run:

```bash
conda run -n mapping pytest tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py -q
```

Expected: PASS.

- [ ] **Step 2: Run Ruff on changed and related files**

Run:

```bash
conda run -n mapping ruff check model0/data_clean.py model0/data_loader.py tests/test_data_clean.py tests/test_data_loader.py tests/test_data_loader_api.py
```

Expected: PASS.

- [ ] **Step 3: Review the final diff**

Run:

```bash
git diff -- model0/data_loader.py tests/test_data_loader_api.py docs/superpowers/specs/2026-06-16-model0-data-module-decoupling-design.md docs/superpowers/plans/2026-06-16-model0-data-module-decoupling.md
```

Confirm:

- `data_loader.py` has no `data_clean` import.
- `data_clean.py` has no `data_loader` import.
- The static boundary test checks both modules.
- The contract consistency test checks duplicated constants.
- No shared schema module was created.
