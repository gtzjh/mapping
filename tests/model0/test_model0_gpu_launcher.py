"""Check the shell launcher argument and environment contract."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

from __future__ import annotations

import os
from pathlib import Path
import shutil
from subprocess import run  # ruff: ignore[suspicious-subprocess-import]
from unittest import TestCase

import pytest

CHECK = TestCase()

LAUNCHER_PATH = Path(__file__).resolve().parents[2] / "train.sh"
TASK_ARGUMENTS = [
    "--random-state",
    "42",
    "--target-level",
    "genus",
    "--year",
    "[[2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]]",
    "--model-groups",
    '["tree"]',
    "--bounding-box",
    '{"lon_min":-10.0,"lon_max":40.0,"lat_min":35.0,"lat_max":70.0}',
    "--max-coordinate-uncertainty-in-meters",
    "10",
    "--minimum-class-records",
    "0",
    "--strict-lifeform-filter",
    "true",
    "--spatial-grid-size",
    "10000",
    "--spatial-crs",
    "3035",
    "--spatial-buffer-distance",
    "500",
    "--test-size",
    "0.2",
    "--train-fold-count",
    "9",
    "--num-cpus",
    "-1",
    "--num-gpus",
    "-1",
    "--memory-limit",
    "-1",
    "--time-limit",
    "null",
    "--eval-metric",
    "f1_macro",
    "--model-root",
    "sync/predictors",
]
EXCLUDE_TAXA = {
    "genus": ["Excluded genus", "NA", "Excluded genus"],
    "species": [],
}
TARGET_TAXA = {
    "genus": ["Beech", "Grass genus", "Beech"],
    "species": ["Fagus sylvatica", "Quercus robur", "Fagus sylvatica"],
}
TAXON_SHELL: dict[str, str | None] = {
    "taxon_exclude.sh": """EXCLUDE_GENUS=(
    # tree
    "Excluded genus"
    "NA"  # Keep the literal name.
    # "Disabled genus"
    "Excluded genus"
)
EXCLUDE_SPECIES=()
""",
    "taxon_target.sh": """TARGET_GENUS=(
    # tree
    "Beech"
    # herb
    "Grass genus"  # Keep the full name in one argument.
    # "Disabled genus"
    "Beech"
)
TARGET_SPECIES=(
    "Fagus sylvatica"
    "Quercus robur"
    # "Disabled species"
    "Fagus sylvatica"
)
""",
}


def _task_arguments(
    level: str = "genus",
    *,
    empty: bool = False,
    extra_arguments: list[str] | None = None,
) -> list[str]:
    return [
        *TASK_ARGUMENTS[:2],
        "--target-level",
        level,
        "--exclude-taxon",
        *(EXCLUDE_TAXA[level] if not empty else []),
        "--target-taxon",
        *(TARGET_TAXA[level] if not empty else []),
        *TASK_ARGUMENTS[4:],
        *(extra_arguments or []),
    ]


def _captured_arguments(
    path: Path, extra_arguments: list[str] | None = None
) -> list[str]:
    """Read arguments and omit the configurable default keep ratio."""
    arguments = path.read_bytes().decode().split("\0")[:-1]
    default_end = len(arguments) - len(extra_arguments or [])
    defaults = arguments[:default_end]
    if "--keep-ratio" in defaults:
        position = defaults.index("--keep-ratio")
        del defaults[position : position + 2]
    return [*defaults, *arguments[default_end:]]


def _bash_executable() -> str:
    """Find a working Bash, preferring Git Bash on Windows."""
    if os.name == "nt":
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        if git_bash.is_file():
            return str(git_bash)
        pytest.skip("Git Bash is not available")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is not available")
    return bash


def _write_shell(path: Path, source: str) -> None:
    path.write_text(source, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _launch_fake_python(
    tmp_path: Path,
    python_exit_code: int,
    extra_arguments: list[str],
    *,
    shell_sources: dict[str, str | None] | None = None,
    source_failure: bool = False,
    target_level: str = "genus",
) -> dict[str, Path]:
    """Capture launcher calls without executing the training script."""
    repo = tmp_path / "project with spaces"
    repo.mkdir()
    launcher = repo / LAUNCHER_PATH.name
    _write_shell(
        launcher,
        LAUNCHER_PATH.read_text(encoding="utf-8").replace(
            "TARGET_LEVEL=genus", f"TARGET_LEVEL={target_level}"
        ),
    )
    init = (LAUNCHER_PATH.parent / "init.sh").read_text(encoding="utf-8")
    _write_shell(repo / "init.sh", init)
    (repo / "model0").mkdir()
    for name, source in (
        TAXON_SHELL if shell_sources is None else shell_sources
    ).items():
        if source is not None:
            _write_shell(repo / "model0" / name, source)
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _write_shell(
        fake_bin / "conda",
        "#!/usr/bin/env bash\n"
        'printf attempted > "$CAPTURE_ACTIVATION"\nexit 91\n',
    )
    _write_shell(
        fake_bin / "python",
        """#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == -m && "$2" == model0.train ]]
printf '%s\\0' "$@" > "$CAPTURE_ARGS"
pwd > "$CAPTURE_CWD"
env >> "$CAPTURE_ENV"
exit "$FAKE_PYTHON_EXIT_CODE"
""",
    )
    _write_shell(
        repo / "keepcpualive.sh",
        'printf bad > "$CAPTURE_UNEXPECTED_FINALIZE"\nexit 92\n',
    )
    paths = {
        name: tmp_path / name.lower()
        for name in (
            "CAPTURE_ACTIVATION",
            "CAPTURE_ARGS",
            "CAPTURE_CWD",
            "CAPTURE_ENV",
            "CAPTURE_UNEXPECTED_FINALIZE",
        )
    }
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MODEL0_")
    }
    environ.update({name: path.as_posix() for name, path in paths.items()})
    environ.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{environ['PATH']}",
            "HF_CACHE_ROOT": "/cache/huggingface",
            "HF_ENDPOINT": "stale",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "MODEL0_NUM_CPUS": "999",
            "MODEL0_TRAIN_FOLD_COUNT": "999",
            "FAKE_PYTHON_EXIT_CODE": str(python_exit_code),
            "CUDA_VISIBLE_DEVICES": "3",
        }
    )

    result = run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [_bash_executable(), launcher.as_posix(), *extra_arguments],
        cwd=repo,
        env=environ,
        text=True,
        capture_output=True,
        check=False,
    )

    if source_failure:
        CHECK.assertNotEqual(
            result.returncode, 0, f"{result.stdout}{result.stderr}"
        )
        CHECK.assertFalse(paths["CAPTURE_ARGS"].exists())
    else:
        CHECK.assertEqual(
            result.returncode,
            python_exit_code,
            f"{result.stdout}{result.stderr}",
        )
    return paths


@pytest.mark.parametrize("python_exit_code", [0, 23, 130, 143])
def test_launcher_uses_current_environment_and_executes_python(
    tmp_path: Path, python_exit_code: int
) -> None:
    """Keep the caller's environment and Python's exit status."""
    paths = _launch_fake_python(tmp_path, python_exit_code, [])
    CHECK.assertFalse(paths["CAPTURE_ACTIVATION"].exists())
    CHECK.assertEqual(
        _captured_arguments(paths["CAPTURE_ARGS"]),
        [
            "-m",
            "model0.train",
            *_task_arguments(),
        ],
    )
    cwd = paths["CAPTURE_CWD"].read_text().strip()
    CHECK.assertTrue(cwd.endswith("/project with spaces"))
    CHECK.assertFalse(paths["CAPTURE_UNEXPECTED_FINALIZE"].exists())
    exported = dict(
        line.split("=", 1)
        for line in paths["CAPTURE_ENV"].read_text().splitlines()
        if "=" in line
    )
    cache_root = (
        "/inspire/store/project/fdu-zjh-zhangjiang/public"
        "/.cache/huggingface/hub"
    )
    expected = {
        "LD_PRELOAD": os.environ.get("LD_PRELOAD"),
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": cache_root,
        "HF_HUB_CACHE": cache_root,
        "HF_ASSETS_CACHE": f"{cache_root}/assets",
        "HF_HUB_DOWNLOAD_TIMEOUT": "120",
        "HF_HUB_ETAG_TIMEOUT": "30",
        "HF_HUB_VERBOSITY": "info",
        "TABPFN_MODEL_CACHE_DIR": f"{cache_root}/tabpfn",
        "TABPFN_NO_BROWSER": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    for key, value in expected.items():
        CHECK.assertEqual(exported.get(key), value, key)
    for key in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
    ):
        CHECK.assertNotIn(key, exported, key)
    CHECK.assertEqual(
        {
            key: value
            for key, value in exported.items()
            if key.startswith("MODEL0_")
        },
        {
            "MODEL0_NUM_CPUS": "999",
            "MODEL0_TRAIN_FOLD_COUNT": "999",
        },
    )


@pytest.mark.parametrize("external", [None, "32"])
def test_launcher_defaults_or_keeps_mapping_num_cpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: str | None
) -> None:
    """Set the default CPU limit and preserve caller overrides."""
    if external is None:
        monkeypatch.delenv("MAPPING_NUM_CPUS", raising=False)
    else:
        monkeypatch.setenv("MAPPING_NUM_CPUS", external)
    paths = _launch_fake_python(tmp_path, 0, [])
    exported = paths["CAPTURE_ENV"].read_text().splitlines()
    CHECK.assertIn(f"MAPPING_NUM_CPUS={external or '-1'}", exported)


def test_launcher_passes_quoted_overrides_after_defaults(
    tmp_path: Path,
) -> None:
    """Pass quoted command-line overrides after the defaults."""
    overrides = [
        "--year",
        "[[2024]]",
        "--num-cpus",
        "32",
        "--memory-limit",
        "120",
        "--model-root",
        "model output with spaces",
        "--keep-ratio",
        "0.1",
        "--test-size",
        "0.25",
    ]
    paths = _launch_fake_python(tmp_path, 0, overrides)
    arguments = _captured_arguments(paths["CAPTURE_ARGS"], overrides)
    CHECK.assertEqual(
        arguments,
        [
            "-m",
            "model0.train",
            *_task_arguments(extra_arguments=overrides),
        ],
    )
    CHECK.assertFalse(paths["CAPTURE_UNEXPECTED_FINALIZE"].exists())


def test_launcher_appends_keep_ratio_override(
    tmp_path: Path,
) -> None:
    """Pass the explicit keep ratio as the final Python argument."""
    paths = _launch_fake_python(tmp_path, 0, ["--keep-ratio", "0.1"])
    arguments = paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1]
    CHECK.assertEqual(arguments[-2:], ["--keep-ratio", "0.1"])


@pytest.mark.parametrize(
    ("overrides", "level"),
    [
        (["--target-level", "species"], "genus"),
        (["--target-level=species"], "genus"),
        (["--target-level", "genus", "--target-level=species"], "species"),
        (["--target-level=species", "--target-level", "genus"], "species"),
    ],
)
def test_launcher_uses_configured_arrays_and_passes_overrides_last(
    tmp_path: Path, overrides: list[str], level: str
) -> None:
    """Select the Bash arrays and append overrides."""
    paths = _launch_fake_python(tmp_path, 0, overrides, target_level=level)
    arguments = _captured_arguments(paths["CAPTURE_ARGS"], overrides)
    CHECK.assertEqual(
        arguments,
        [
            "-m",
            "model0.train",
            *_task_arguments(level, extra_arguments=overrides),
        ],
    )


def test_launcher_keeps_empty_bash_arrays_empty(tmp_path: Path) -> None:
    """Pass empty Bash arrays without an empty argument."""
    paths = _launch_fake_python(
        tmp_path,
        0,
        [],
        shell_sources={
            "taxon_exclude.sh": "EXCLUDE_GENUS=()\nEXCLUDE_SPECIES=()\n",
            "taxon_target.sh": "TARGET_GENUS=()\nTARGET_SPECIES=()\n",
        },
    )
    arguments = _captured_arguments(paths["CAPTURE_ARGS"])
    CHECK.assertEqual(
        arguments, ["-m", "model0.train", *_task_arguments(empty=True)]
    )


@pytest.mark.parametrize(
    "replacement", [[], ["Custom species", "Other species", "Custom species"]]
)
def test_launcher_passes_duplicate_and_empty_taxon_overrides_at_end(
    tmp_path: Path, replacement: list[str]
) -> None:
    """Keep duplicate or empty taxon overrides in order."""
    overrides = [
        "--exclude-taxon",
        *replacement,
        "--target-taxon",
        *replacement,
    ]
    paths = _launch_fake_python(tmp_path, 0, overrides)
    arguments = _captured_arguments(paths["CAPTURE_ARGS"], overrides)
    CHECK.assertEqual(
        arguments,
        [
            "-m",
            "model0.train",
            *_task_arguments(extra_arguments=overrides),
        ],
    )


@pytest.mark.parametrize("filename", ["taxon_exclude.sh", "taxon_target.sh"])
@pytest.mark.parametrize("source", [None, 'BROKEN_ARRAY=("unfinished"\n'])
def test_launcher_stops_before_training_when_bash_source_fails(
    tmp_path: Path, filename: str, source: str | None
) -> None:
    """Skip training when a required Bash config cannot be sourced."""
    paths = _launch_fake_python(
        tmp_path,
        0,
        [],
        shell_sources=TAXON_SHELL | {filename: source},
        source_failure=True,
    )
    CHECK.assertFalse(paths["CAPTURE_UNEXPECTED_FINALIZE"].exists())
