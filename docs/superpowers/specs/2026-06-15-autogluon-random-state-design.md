# AutoGluon Random State Design

## Goal

Add a lightweight, explicit random seed path to `model0.models.run_autogluon()`
so the Model0 training workflow can reuse the experiment-level `RANDOM_STATE`
already used for data splitting and negative sampling.

The change should improve reproducibility without expanding or replacing
AutoGluon's preset-defined model configuration.

## Scope

In scope:

- Add `random_state: int = 42` to the keyword-only `run_autogluon()` signature.
- Pass `model0.main.RANDOM_STATE` into `run_autogluon()` at the call site.
- Seed Python's `random` module and NumPy before constructing and fitting the
  AutoGluon predictor.
- Pass `learner_kwargs={"random_state": random_state}` to `TabularPredictor`.
- Pass `model_random_seed=random_state` through `ag_args_ensemble`.
- Keep `vary_seed_across_folds=True` explicit so bagged folds use deterministic
  but distinct fold seeds derived from the configured seed.
- Update tests and evaluator documentation that describe the training API.

Out of scope:

- Do not expand AutoGluon presets into explicit per-model hyperparameters.
- Do not inject model-specific seed keys for LightGBM, CatBoost, XGBoost, RF,
  XT, neural network, or other base model families.
- Do not reduce `NUM_CPUS`, disable parallelism globally, or change training
  quality presets for stronger determinism.

## Design

`run_autogluon()` remains the only training API. The new `random_state` argument
is explicit and keyword-only, matching the existing configuration style. Its
default is `42` for consistency with the rest of Model0.

At the top of the training body, before creating `data_train`, `data_val`, or
`TabularPredictor`, the function sets:

- `random.seed(random_state)`
- `numpy.random.seed(random_state)`

This controls code paths that depend on process-level Python or NumPy random
state during predictor construction and fit.

The predictor receives:

```python
learner_kwargs={"random_state": random_state}
```

AutoGluon 1.5.0 forwards `learner_kwargs` into the tabular learner, where
`random_state` controls trainer-level splitting and related internal training
state.

The fit call keeps the existing ensemble settings and expands them to:

```python
ag_args_ensemble={
    "fold_fitting_strategy": "sequential_local",
    "model_random_seed": random_state,
    "vary_seed_across_folds": True,
}
```

`model_random_seed` becomes the deterministic seed offset for bagged child
models. With `vary_seed_across_folds=True`, folds remain reproducible while
preserving fold-to-fold diversity.

## Data Flow

`model0.main.RANDOM_STATE` continues to configure dataset loading. The same
constant is also passed into training:

```python
predictor = run_autogluon(
    ...,
    random_state=RANDOM_STATE,
)
```

`run_autogluon()` does not import or read from `model0.main`; all seed control
is provided through its public signature.

## Limitations

This is a best-effort lightweight reproducibility change, not a guarantee of
bit-for-bit identical artifacts across machines, dependency versions, CPU
thread scheduling, or AutoGluon model backends. Preset-defined base models may
still have backend-specific non-determinism that is not controlled unless their
hyperparameters are expanded explicitly.

## Tests

Update `tests/test_autogluon_models.py` to cover:

- `run_autogluon()` accepts `random_state`.
- The default `random_state` is `42`.
- `TabularPredictor` receives `learner_kwargs={"random_state": seed}`.
- `.fit()` receives `ag_args_ensemble` with `fold_fitting_strategy`,
  `model_random_seed`, and `vary_seed_across_folds`.

Update `tests/test_model0_main.py` to assert:

- `load_dataset()` still receives `RANDOM_STATE`.
- `run_autogluon()` also receives `random_state=RANDOM_STATE`.

Update `docs/dev/model0_evaluator.md` so the documented training API and test
coverage reflect the new training seed behavior.

## Verification

Run focused checks in the repository Conda environment:

```bash
conda run -n mapping python -m pytest tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m ruff check model0/models.py model0/main.py tests/test_autogluon_models.py tests/test_model0_main.py
conda run -n mapping python -m py_compile model0/models.py model0/main.py
```

If documentation changes touch only Markdown text, no extra documentation build
is required.
