import importlib
import tempfile
import unittest
from pathlib import Path

ENV_YML_PATH = Path(__file__).resolve().parents[1] / "env.yml"

CONDA_IMPORT_NAME_MAP = {
    "beautifulsoup4": "bs4",
    "fake-useragent": "fake_useragent",
    "imbalanced-learn": "imblearn",
    "ipython": "IPython",
    "pytorch": "torch",
    "scikit-learn": "sklearn",
}

PROJECT_EXTRA_PACKAGES = {
    "earthengine-api": "ee",
    "geopandas": "geopandas",
    "pandas": "pandas",
    "PyYAML": "yaml",
    "requests": "requests",
    "tqdm": "tqdm",
}


def load_env_dependencies() -> list[str]:
    dependencies: list[str] = []
    in_dependencies = False

    for raw_line in ENV_YML_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        if not in_dependencies:
            if stripped == "dependencies:":
                in_dependencies = True
            continue

        if not line.startswith("  - "):
            break

        dependencies.append(line.split("- ", 1)[1].strip())

    if not dependencies:
        raise AssertionError(f"Could not parse dependencies from {ENV_YML_PATH}")

    return dependencies


def dependency_to_import_name(spec: str) -> str | None:
    normalized = spec.split("::", 1)[-1]
    package_name = normalized

    for operator in ("<=", ">=", "==", "!=", "~=", "=", "<", ">"):
        if operator in package_name:
            package_name = package_name.split(operator, 1)[0]
            break

    package_name = package_name.strip()

    if package_name == "python":
        return None

    return CONDA_IMPORT_NAME_MAP.get(package_name, package_name)


class TestContainerPythonEnv(unittest.TestCase):
    def test_env_yml_dependencies_and_project_extras_are_importable(self) -> None:
        dependencies_to_imports: dict[str, str] = {}

        for dependency in load_env_dependencies():
            import_name = dependency_to_import_name(dependency)
            if import_name is None:
                continue

            dependencies_to_imports[dependency] = import_name

        for package_name, import_name in PROJECT_EXTRA_PACKAGES.items():
            dependencies_to_imports[package_name] = import_name

        for dependency, import_name in sorted(dependencies_to_imports.items()):
            with self.subTest(dependency=dependency, import_name=import_name):
                importlib.import_module(import_name)

    def test_autogluon_tabular_smoke_training(self) -> None:
        import pandas as pd
        from autogluon.tabular import TabularPredictor

        train_data = pd.DataFrame(
            {
                "temperature": [18, 19, 20, 21, 22, 23, 24, 25, 26, 27] * 4,
                "rainfall": [90, 80, 70, 60, 55, 45, 40, 30, 20, 10] * 4,
                "continent": (["asia", "asia", "europe", "europe", "africa"] * 8),
                "label": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1] * 4,
            }
        )

        with tempfile.TemporaryDirectory() as model_dir:
            predictor = TabularPredictor(
                label="label",
                problem_type="binary",
                path=model_dir,
                verbosity=0,
            ).fit(
                train_data=train_data,
                hyperparameters={"RF": {"n_estimators": 20, "max_depth": 6}},
                num_bag_folds=0,
                num_stack_levels=0,
                time_limit=30,
            )

            predictions = predictor.predict(train_data.drop(columns=["label"]))
            accuracy = (predictions.astype(int) == train_data["label"]).mean()

            self.assertEqual(len(predictions), len(train_data))
            self.assertGreaterEqual(accuracy, 0.8)


if __name__ == "__main__":
    unittest.main()
