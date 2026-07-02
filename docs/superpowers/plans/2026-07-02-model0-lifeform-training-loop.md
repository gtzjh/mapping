# Model0 Lifeform Training Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Update `model0/main.py` to iterate over YAML species lifeform groups (`tree`, `shrub`, `herb`) instead of `BIOME_NAME`, while still training one binary model per species inside each group.

**Architecture:** `taxon_config.py` owns YAML parsing and validation. `data_clean.py` owns lifeform filtering before label creation and negative downsampling. `main.py` owns orchestration: one cleaned dataset per lifeform group, then one train/evaluate loop per species.

**Tech Stack:** Python, pandas, PyYAML, pytest, ruff, local Conda environment `mapping2`.

---

## File Structure

- Modify `model0/taxon_config.py`
  - Keep `load_target_taxon()` for flat `family` and `genus` lists.
  - Add `load_target_species_by_lifeform()` for grouped `target_species`.
- Modify `model0/data_clean.py`
  - Add optional `lifeform` parameter to `data_clean()`.
  - Join candidate species `lifeform` before label creation and sampling when `lifeform` is provided.
- Modify `model0/main.py`
  - Import `load_target_species_by_lifeform`.
  - Remove `BIOME_NAME` iteration.
  - Iterate YAML lifeform groups, then species inside each group.
  - Include lifeform in species result directories.
- Modify `tests/test_data_clean.py`
  - Add focused test that proves lifeform filtering happens before downsampling.
- Modify `tests/test_model0_main.py`
  - Update fake `taxon_config` module and existing assertions for grouped species.
  - Add/adjust tests that prove `main.pipeline()` cleans once per non-empty lifeform group and no longer uses biome iteration.
- Create `tests/test_taxon_config.py`
  - Add focused tests for grouped species YAML parsing and validation.

---

### Task 1: Add Grouped Species YAML Reader

**Files:**
- Modify: `model0/taxon_config.py`
- Create: `tests/test_taxon_config.py`

- [ ] **Step 1: Write tests for grouped species config**

Create `tests/test_taxon_config.py` with:

```python
from __future__ import annotations

import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

from taxon_config import load_target_species_by_lifeform, load_target_taxon  # noqa: E402


def test_load_target_species_by_lifeform_reads_grouped_species(tmp_path: Path) -> None:
    config_path = tmp_path / "target_taxon.yaml"
    config_path.write_text(
        "\n".join(
            (
                "target_family:",
                "  - Poaceae",
                "target_genus:",
                "  - Plantago",
                "target_species:",
                "  tree:",
                "    - Juniperus oxycedrus",
                "    - Olea europaea",
                "  shrub: []",
                "  herb:",
                "    - Parietaria judaica",
            )
        ),
        encoding="utf-8",
    )

    species_by_lifeform = load_target_species_by_lifeform(config_path)

    assert species_by_lifeform == {
        "tree": ("Juniperus oxycedrus", "Olea europaea"),
        "shrub": (),
        "herb": ("Parietaria judaica",),
    }
    assert load_target_taxon("family", config_path) == ("Poaceae",)
    assert load_target_taxon("genus", config_path) == ("Plantago",)


def test_load_target_taxon_species_rejects_grouped_species_yaml(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "target_taxon.yaml"
    config_path.write_text(
        "\n".join(
            (
                "target_species:",
                "  tree:",
                "    - Juniperus oxycedrus",
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="target_species .* list of strings"):
        load_target_taxon("species", config_path)


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    (
        ("[]\n", "must be a mapping"),
        ("target_species:\n  - Juniperus oxycedrus\n", "must be a mapping"),
        ("target_species:\n  tree: Juniperus oxycedrus\n", "must be a list"),
        ("target_species:\n  tree:\n    - 123\n", "must be a list of strings"),
    ),
)
def test_load_target_species_by_lifeform_rejects_invalid_yaml(
    tmp_path: Path,
    yaml_text: str,
    message: str,
) -> None:
    config_path = tmp_path / "target_taxon.yaml"
    config_path.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_target_species_by_lifeform(config_path)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
conda run -n mapping2 pytest tests/test_taxon_config.py -q
```

Expected: FAIL because `load_target_species_by_lifeform` is not defined.

- [ ] **Step 3: Implement the grouped species helper**

Edit `model0/taxon_config.py` to add this helper while keeping the existing
`load_target_taxon()` behavior:

```python
def load_target_species_by_lifeform(
    config_path: Path = _DEFAULT_CONFIG_PATH,
) -> dict[str, tuple[str, ...]]:
    """从 YAML 读取按 lifeform 分组的目标 species 清单。"""

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Target taxon config must be a mapping: {config_path}")

    value = config.get("target_species")
    if not isinstance(value, dict):
        raise ValueError(
            f"target_species in {config_path} must be a mapping from lifeform "
            "to a list of strings."
        )

    species_by_lifeform: dict[str, tuple[str, ...]] = {}
    for lifeform, species_names in value.items():
        if not isinstance(lifeform, str):
            raise ValueError(
                f"target_species lifeform keys in {config_path} must be strings."
            )
        if not isinstance(species_names, list):
            raise ValueError(
                f"target_species[{lifeform!r}] in {config_path} must be a list."
            )
        if not all(isinstance(item, str) for item in species_names):
            raise ValueError(
                f"target_species[{lifeform!r}] in {config_path} must be a list "
                "of strings."
            )
        species_by_lifeform[lifeform] = tuple(species_names)

    return species_by_lifeform
```

- [ ] **Step 4: Run focused taxon config tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_taxon_config.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add model0/taxon_config.py tests/test_taxon_config.py
git commit -m "feat: read grouped target species config"
```

---

### Task 2: Filter Data Cleaning By Lifeform Before Downsampling

**Files:**
- Modify: `model0/data_clean.py`
- Modify: `tests/test_data_clean.py`

- [ ] **Step 1: Write a failing test for pre-sampling lifeform filtering**

Append this test near the existing `data_clean()` integration tests in
`tests/test_data_clean.py`:

```python
def test_data_clean_filters_lifeform_before_negative_sampling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "input.parquet"
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    candidate_path = tmp_path / "candidate_species.parquet"
    raw = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            YEAR_COLUMN: [2024, 2024, 2024, 2024],
            CONTINENT_COLUMN: ["Europe", "Europe", "Europe", "Europe"],
            LATITUDE_COLUMN: [45.0, 46.0, 47.0, 48.0],
            LONGITUDE_COLUMN: [10.0, 11.0, 12.0, 13.0],
            FAMILY_COLUMN: ["F"] * 4,
            GENUS_COLUMN: ["G1", "G2", "G3", "G4"],
            SPECIES_COLUMN: [
                "Target tree",
                "Other tree",
                "Other herb",
                "Unlisted species",
            ],
            URBAN_COLUMN: [False, False, False, False],
            **{feature_column: [0.0, 0.0, 0.0, 0.0] for feature_column in FEATURE_COLUMNS},
        }
    )
    raw.to_parquet(dataset_path, index=False)
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (1, 2, 3, 4)
        ],
    )
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target tree", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other tree", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other herb", LIFEFORM_COLUMN: "herb"},
        ],
    )
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path=dataset_path,
        year=(2024,),
        continent=("Europe",),
        target_level="species",
        target_taxon=("Target tree",),
        negative_sample_ratio=10,
        lifeform="tree",
    )

    assert cleaned[SPECIES_COLUMN].tolist() == ["Target tree", "Other tree"]
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "tree"]
```

- [ ] **Step 2: Run the new test to verify it fails**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py::test_data_clean_filters_lifeform_before_negative_sampling -q
```

Expected: FAIL with `TypeError` because `data_clean()` does not accept
`lifeform`.

- [ ] **Step 3: Implement optional lifeform filtering**

Edit `model0/data_clean.py`:

1. Add this type alias near `TargetLevel`:

```python
LifeformFilter = str | None
```

2. Add this helper after `join_lifeform_columns()`:

```python
def filter_lifeform(dataset: pd.DataFrame, lifeform: str) -> pd.DataFrame:
    """Keep rows matching one candidate species lifeform."""

    return dataset.loc[dataset[LIFEFORM_COLUMN] == lifeform].copy()
```

3. Add `lifeform: LifeformFilter = None` to the `data_clean()` keyword-only
   parameters.

4. In `data_clean()`, join and filter lifeform before creating labels when
   `lifeform` is provided:

```python
    dataset = read_parquet_files(dataset_path, year=year)
    dataset = filters(
        dataset,
        year=None,
        continent=continent,
        bounding_box=bounding_box,
    )
    if lifeform is not None:
        dataset = join_lifeform_columns(
            dataset,
            candidate_species_path=CANDIDATE_SPECIES_PATH,
        )
        dataset = filter_lifeform(dataset, lifeform)
    dataset = create_y_label(
        dataset,
        target_level,
        target_taxon,
    )
```

This intentionally applies the candidate species inner join before sampling
only for the `lifeform is not None` path. When `lifeform` is `None`, preserve
the current behavior: create labels, downsample, join ecoregion columns, then
join `lifeform` for output metadata.

5. Keep the existing post-sampling `join_lifeform_columns()` only for the
   `lifeform is None` path:

```python
    sampled_dataset = join_ecoregion_columns(
        sampled_dataset,
        ecoregion_dir=ECOREGION_DIR,
        year=year,
    )
    if lifeform is None:
        sampled_dataset = join_lifeform_columns(
            sampled_dataset,
            candidate_species_path=CANDIDATE_SPECIES_PATH,
        )

    return sampled_dataset.drop(columns=[LABEL_COLUMN])
```

- [ ] **Step 4: Run focused data cleaning tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_data_clean.py -k "join_lifeform_columns or data_clean_filters_lifeform_before_negative_sampling or data_clean_filters_year_continent_and_bounding_box or data_clean_downsamples_using_all_target_taxa_as_positive_pool or data_clean_honors_explicit_random_state" -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add model0/data_clean.py tests/test_data_clean.py
git commit -m "feat: filter model0 cleaning by lifeform"
```

---

### Task 3: Update Main Pipeline Lifeform Loop

**Files:**
- Modify: `model0/main.py`
- Modify: `tests/test_model0_main.py`

- [ ] **Step 1: Update test fake imports for grouped species helper**

In `_load_main_module()` in `tests/test_model0_main.py`, add the fake helper to
`taxon_config_module`:

```python
    setattr(
        taxon_config_module,
        "load_target_species_by_lifeform",
        lambda: {
            "tree": ("Target species", "Second species"),
            "shrub": (),
            "herb": ("Herb species",),
        },
    )
```

- [ ] **Step 2: Replace the reuse test with a lifeform-grouped assertion**

Replace `test_pipeline_cleans_once_and_reuses_dataframe_for_all_taxa_and_seeds`
with:

```python
def test_pipeline_cleans_once_per_non_empty_lifeform_and_reuses_group_dataframe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main_module(monkeypatch)
    main_module.RANDOM_STATES = (1, 2)

    main_module.pipeline()

    clean_calls = cast(list[dict[str, Any]], main_module._test_clean_calls)
    cleaned_dataset = cast(pd.DataFrame, main_module._test_cleaned_dataset)
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)

    assert [call["lifeform"] for call in clean_calls] == ["tree", "herb"]
    assert [call["target_taxon"] for call in clean_calls] == [
        ("Target species", "Second species"),
        ("Herb species",),
    ]
    assert [call["target_taxon"] for call in load_calls] == [
        "Target species",
        "Target species",
        "Second species",
        "Second species",
        "Herb species",
        "Herb species",
    ]
    assert [call["random_state"] for call in load_calls] == [1, 2, 1, 2, 1, 2]
    assert all(call["dataset"] is cleaned_dataset for call in load_calls)
```

- [ ] **Step 3: Update single-species pipeline assertions**

In tests that monkeypatch `load_target_taxon`, switch to
`load_target_species_by_lifeform` for species runs:

```python
setattr(
    main_module,
    "load_target_species_by_lifeform",
    lambda: {"tree": ("Target species",)},
)
```

Update expected clean calls to include `"lifeform": "tree"`.

Update expected result paths from:

```python
tmp_path / "results" / "Target_species" / "seed_42"
```

to:

```python
tmp_path / "results" / "tree" / "Target_species" / "seed_42"
```

Update summary paths from:

```python
tmp_path / "results" / "Target_species" / "metrics_summary.csv"
```

to:

```python
tmp_path / "results" / "tree" / "Target_species" / "metrics_summary.csv"
```

- [ ] **Step 4: Run main tests to verify they fail before implementation**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py -q
```

Expected: FAIL because `main.py` does not import or call
`load_target_species_by_lifeform`, still uses flat target taxa, and still uses
old result paths.

- [ ] **Step 5: Implement grouped lifeform orchestration**

Edit imports in `model0/main.py`:

```python
from taxon_config import load_target_species_by_lifeform, load_target_taxon
```

Add this helper above `pipeline()`:

```python
def iter_target_groups() -> tuple[tuple[str | None, tuple[str, ...]], ...]:
    """Return lifeform groups for species or a single flat group otherwise."""

    if TARGET_LEVEL != "species":
        return ((None, load_target_taxon(TARGET_LEVEL)),)

    return tuple(load_target_species_by_lifeform().items())
```

Replace the beginning of `pipeline()` through the old biome loop with:

```python
def pipeline() -> None:
    target_groups = iter_target_groups()

    for lifeform, target_taxa in target_groups:
        if not target_taxa:
            logger.info(f"Skipping empty target group: {lifeform}")
            continue

        cleaned_dataset = data_clean(
            dataset_path=DATASET_PATH,
            year=YEAR,
            continent=CONTINENT,
            bounding_box=BOUNDING_BOX,
            target_level=TARGET_LEVEL,
            target_taxon=target_taxa,
            negative_sample_ratio=NEGATIVE_SAMPLE_RATIO,
            lifeform=lifeform,
        )

        for i in target_taxa:
            taxon_results_dir = (
                ROOT_DIR / str(lifeform) / str(i.replace(" ", "_"))
                if lifeform is not None
                else ROOT_DIR / str(i.replace(" ", "_"))
            )
```

Remove:

```python
    biome_names = cleaned_dataset["BIOME_NAME"].dropna().unique().tolist()
    print(biome_names)

    for bio in biome_names:
        biome_dataset = cleaned_dataset.loc[cleaned_dataset["BIOME_NAME"] == bio].copy()
```

Pass `cleaned_dataset` directly to `load_dataset()`:

```python
                    dataset_bundle = load_dataset(
                        dataset=cleaned_dataset,
                        target_level=TARGET_LEVEL,
                        target_taxon=i,
```

Update warning and logging text so it no longer references `biome {bio}`:

```python
                            f"Skipping {TARGET_LEVEL}: {i}, lifeform {lifeform}, "
                            f"seed {seed}; test positive counts below 50: "
                            f"{low_positive_splits}"
```

Add `Lifeform:` to the training config log:

```python
                                f"  Lifeform:         {lifeform}",
```

- [ ] **Step 6: Run focused main tests**

Run:

```bash
conda run -n mapping2 pytest tests/test_model0_main.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```bash
git add model0/main.py tests/test_model0_main.py
git commit -m "feat: iterate model0 training by lifeform"
```

---

### Task 4: Final Verification And Cleanup

**Files:**
- Verify: `model0/taxon_config.py`
- Verify: `model0/data_clean.py`
- Verify: `model0/main.py`
- Verify: `tests/test_taxon_config.py`
- Verify: `tests/test_data_clean.py`
- Verify: `tests/test_model0_main.py`

- [ ] **Step 1: Run focused pytest suite**

Run:

```bash
conda run -n mapping2 pytest tests/test_taxon_config.py tests/test_data_clean.py tests/test_model0_main.py -q
```

Expected: PASS, except any pre-existing failures must be documented with exact
test names and error summaries.

- [ ] **Step 2: Run ruff on changed Python files**

Run:

```bash
conda run -n mapping2 python -m ruff check model0/taxon_config.py model0/data_clean.py model0/main.py tests/test_taxon_config.py tests/test_data_clean.py tests/test_model0_main.py
```

Expected: `All checks passed!`

- [ ] **Step 3: Check git status**

Run:

```bash
git status --short
```

Expected: only user-owned unrelated changes may remain, especially the user's
existing `model0/target_taxon.yaml` edit.

- [ ] **Step 4: Report result**

Summarize:

- New grouped YAML helper.
- Lifeform filtering before downsampling.
- Main pipeline now iterates lifeform groups and species, without biome loop.
- Verification commands and results.
- Any remaining unrelated working-tree changes.
