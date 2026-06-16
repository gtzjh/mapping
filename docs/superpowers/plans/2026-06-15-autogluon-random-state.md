# AutoGluon Random State Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an explicit `random_state` training path to Model0 AutoGluon runs while reusing the experiment-level `RANDOM_STATE`.

**Architecture:** `model0.models.run_autogluon()` remains the training boundary and accepts the seed as a keyword-only argument. `model0.main` passes its existing `RANDOM_STATE` into training. Tests assert seed forwarding into AutoGluon's learner and bagging ensemble configuration.

**Tech Stack:** Python 3.12, pandas, AutoGluon Tabular 1.5.0, pytest, ruff, Conda environment `mapping`.

---

## File Structure

- Modify `tests/test_autogluon_models.py`: change the previous random-state rejection test into acceptance/forwarding coverage and extend existing fit assertions.
- Modify `tests/test_model0_main.py`: assert `run_autogluon()` receives `random_state=RANDOM_STATE`.
- Modify `model0/models.py`: import `random` and `numpy`, add `random_state`, seed global random sources, pass `learner_kwargs` and ensemble seed options.
- Modify `model0/main.py`: pass `random_state=RANDOM_STATE` into `run_autogluon()` and keep existing user changes to `TIME_LIMIT` and `NUM_CPUS`.
- Modify `docs/dev/model0_evaluator.md`: document that Model0 training forwards the experiment random seed into AutoGluon.

## Task 1: Test Random State API

**Files:**
- Modify: `tests/test_autogluon_models.py`
- Modify: `tests/test_model0_main.py`

- [ ] **Step 1: Update the AutoGluon model tests first**

In `tests/test_autogluon_models.py`, replace `test_run_autogluon_rejects_random_state_argument` with:

```python
def test_run_autogluon_forwards_random_state_to_autogluon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    models.run_autogluon(
        train_data=dataset,
        val_data=dataset,
        results_dir=tmp_path,
        random_state=123,
    )

    assert FakeTabularPredictor.init_kwargs[-1]["learner_kwargs"] == {
        "random_state": 123,
    }
    assert FakeTabularPredictor.fit_kwargs[-1]["ag_args_ensemble"] == {
        "fold_fitting_strategy": "sequential_local",
        "model_random_seed": 123,
        "vary_seed_across_folds": True,
    }
```

In `test_run_autogluon_trains_only_and_keeps_validation_as_tuning_data`, update the ensemble assertion to include the default seed:

```python
    assert FakeTabularPredictor.init_kwargs[-1]["learner_kwargs"] == {
        "random_state": 42,
    }
    assert FakeTabularPredictor.fit_kwargs[-1]["ag_args_ensemble"] == {
        "fold_fitting_strategy": "sequential_local",
        "model_random_seed": 42,
        "vary_seed_across_folds": True,
    }
```

- [ ] **Step 2: Update the main orchestration test first**

In `tests/test_model0_main.py`, replace:

```python
    assert "random_state" not in run_kwargs
```

with:

```python
    assert run_kwargs["random_state"] == main_module.RANDOM_STATE
```

- [ ] **Step 3: Run focused tests and verify they fail for missing implementation**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py
```

Expected: FAIL. The failure should show that `run_autogluon()` does not yet accept or forward `random_state`, or that `model0.main` has not yet passed it.

## Task 2: Implement Training Seed Forwarding

**Files:**
- Modify: `model0/models.py`
- Modify: `model0/main.py`

- [ ] **Step 1: Update imports in `model0/models.py`**

Add imports near the top:

```python
import random

import numpy as np
```

Keep the existing `pandas` and `TabularPredictor` imports.

- [ ] **Step 2: Add `random_state` to `run_autogluon()`**

Update the signature in `model0/models.py`:

```python
def run_autogluon(
    *,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    results_dir: Path,
    y_name: str = "label",
    positive_class: Hashable | None = None,
    problem_type: str = "binary",
    eval_metric: str = "average_precision",
    presets: str = "medium_quality",
    time_limit: int = 3600 * 10,
    num_cpus: int = 100,
    random_state: int = 42,
) -> TabularPredictor:
```

Update the docstring `Args:` block with:

```python
        random_state: Seed used for Python, NumPy, and AutoGluon training
            randomness that is exposed through the lightweight training API.
```

- [ ] **Step 3: Seed Python and NumPy before training setup**

Inside `run_autogluon()`, before calculating `x_list`, add:

```python
    random.seed(random_state)
    np.random.seed(random_state)
```

- [ ] **Step 4: Forward seed into AutoGluon**

In the `TabularPredictor(...)` call, add:

```python
            learner_kwargs={"random_state": random_state},
```

In the `.fit(...)` call, replace the current `ag_args_ensemble` value with:

```python
            ag_args_ensemble={
                "fold_fitting_strategy": "sequential_local",
                "model_random_seed": random_state,
                "vary_seed_across_folds": True,
            },
```

Do not change `presets`, `time_limit`, `num_cpus`, `excluded_model_types`, or other training behavior.

- [ ] **Step 5: Pass the existing experiment seed from `model0/main.py`**

In the `run_autogluon(...)` call in `model0/main.py`, add:

```python
                random_state=RANDOM_STATE,
```

Do not revert existing local changes to `TIME_LIMIT` or `NUM_CPUS`.

- [ ] **Step 6: Run focused tests and verify they pass**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py
```

Expected: PASS for all tests in those files.

## Task 3: Update Documentation And Final Verification

**Files:**
- Modify: `docs/dev/model0_evaluator.md`
- Possibly modify: `tests/test_autogluon_models.py`, `tests/test_model0_main.py`, `model0/models.py`, `model0/main.py` only if verification reveals a mismatch.

- [ ] **Step 1: Update Model0 evaluator development documentation**

In `docs/dev/model0_evaluator.md`, update the Model0 main flow description so step 3 says:

```markdown
3. 调用 `run_autogluon()` 训练 predictor；主流程当前传入的 `TIME_LIMIT` 为 86400 秒，
   并将实验级 `RANDOM_STATE` 传给 AutoGluon 训练入口。
```

In the training API example, add:

```python
    random_state=RANDOM_STATE,
```

In the test coverage section for `tests/test_autogluon_models.py`, add:

```markdown
- `run_autogluon()` 接收 `random_state`，并转发到 AutoGluon learner 和 bagging ensemble 配置。
```

In the test coverage section for `tests/test_model0_main.py`, add:

```markdown
- 主流程把实验级 `RANDOM_STATE` 同时传给数据加载和 AutoGluon 训练。
```

In the notes section, add:

```markdown
- AutoGluon 训练随机种子通过 `run_autogluon(random_state=RANDOM_STATE)` 显式传入；
  当前仅做轻量控制，不展开 preset 内部各 base model 的 hyperparameters。
```

- [ ] **Step 2: Run required focused verification**

Run:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m ruff check model0/models.py model0/main.py tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/models.py model0/main.py
```

Expected: all commands exit 0.

- [ ] **Step 3: Inspect the final diff**

Run:

```bash
git diff -- model0/models.py model0/main.py tests/test_autogluon_models.py tests/test_model0_main.py docs/dev/model0_evaluator.md docs/superpowers/specs/2026-06-15-autogluon-random-state-design.md docs/superpowers/plans/2026-06-15-autogluon-random-state.md
```

Expected: the diff only contains random-state training control, tests, and documentation. Existing unrelated local changes such as `TIME_LIMIT` and `NUM_CPUS` are preserved.

## Self-Review

- Spec coverage: The plan covers the public API, main call site, Python/NumPy seed setup, AutoGluon learner seed, bagging seed, tests, docs, and verification.
- Placeholder scan: No `TBD`, `TODO`, or unspecified implementation steps remain.
- Type consistency: The plan consistently uses `random_state: int = 42`, `learner_kwargs`, `model_random_seed`, and `vary_seed_across_folds`.
