from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

LAUNCHER_PATH = Path(__file__).resolve().parents[2] / "train.sh"
TASK_ARGUMENTS = [
    "--random-state",
    "42",
    "--target-level",
    "genus",
    "--year",
    "[[2020,2021,2022,2023,2024]]",
    "--model-groups",
    '["tree"]',
    "--bounding-box",
    '{"lon_min":-10.0,"lon_max":40.0,"lat_min":35.0,"lat_max":70.0}',
    "--max-coordinate-uncertainty-in-meters",
    "10",
    "--minimum-class-records",
    "3",
    "--strict-lifeform-filter",
    "true",
    "--spatial-grid-size",
    "10000",
    "--spatial-crs",
    "3035",
    "--spatial-buffer-distance",
    "100",
    "--train-fold-count",
    "11",
    "--num-cpus",
    "15",
    "--num-gpus",
    "1",
    "--memory-limit",
    "250",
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
TAXON_SHELL = {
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
):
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
    shutil.copyfile(LAUNCHER_PATH.parent / "init.sh", repo / "init.sh")
    (repo / "model0").mkdir()
    for name, source in (
        TAXON_SHELL if shell_sources is None else shell_sources
    ).items():
        if source is not None:
            _write_shell(repo / "model0" / name, source)
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    hook = tmp_path / "fake-hook.sh"
    _write_shell(
        hook,
        """conda() {
    if [[ "$1" == shell.bash && "$2" == hook ]]; then
        cat "$FAKE_HOOK"
    elif [[ "$1" == activate ]]; then
        printf '%s\\n' "$2" > "$CAPTURE_ACTIVATION"
        export FAKE_ACTIVATED=1
        export CONDA_PREFIX="$2"
        export HF_ENDPOINT=stale HF_HOME=stale HF_HUB_CACHE=stale
        export HF_ASSETS_CACHE=stale HF_HUB_DOWNLOAD_TIMEOUT=1
        export HF_HUB_ETAG_TIMEOUT=1 HF_HUB_VERBOSITY=error
        export TABPFN_MODEL_CACHE_DIR=stale
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
        export TABPFN_NO_BROWSER=0
        export MODEL0_NUM_CPUS=999 MODEL0_TRAIN_FOLD_COUNT=999
    else
        printf 'Unexpected conda command: %s\\n' "$*" >&2
        return 91
    fi
}
# Capture preload without loading the remote Linux library.
exec() {
    printf 'LD_PRELOAD=%s\\n' "${LD_PRELOAD:-}" > "$CAPTURE_ENV"
    unset LD_PRELOAD
    builtin exec "$@"
}
""",
    )
    _write_shell(
        fake_bin / "python",
        """#!/usr/bin/env bash
set -euo pipefail
[[ "${FAKE_ACTIVATED:-}" == 1 ]]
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
            "BASH_ENV": hook.as_posix(),
            "FAKE_HOOK": hook.as_posix(),
            "FAKE_PYTHON_EXIT_CODE": str(python_exit_code),
            "CUDA_VISIBLE_DEVICES": "3",
        }
    )

    result = subprocess.run(
        [_bash_executable(), launcher.as_posix(), *extra_arguments],
        cwd=repo,
        env=environ,
        text=True,
        capture_output=True,
        check=False,
    )

    if source_failure:
        assert result.returncode != 0, f"{result.stdout}{result.stderr}"
        assert not paths["CAPTURE_ARGS"].exists()
    else:
        assert result.returncode == python_exit_code, (
            f"{result.stdout}{result.stderr}"
        )
    return paths


@pytest.mark.parametrize("python_exit_code", [0, 23, 130, 143])
def test_launcher_activates_then_passes_cli_config_and_executes_python(
    tmp_path: Path, python_exit_code: int
) -> None:
    paths = _launch_fake_python(tmp_path, python_exit_code, [])
    conda_env = (
        "/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/"
        "zjh_25110740047/.conda/envs/ag161"
    )
    assert paths["CAPTURE_ACTIVATION"].read_text().strip() == conda_env
    assert paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1] == [
        "-m",
        "model0.train",
        *_task_arguments(),
    ]
    cwd = paths["CAPTURE_CWD"].read_text().strip()
    assert cwd.endswith("/project with spaces")
    assert not paths["CAPTURE_UNEXPECTED_FINALIZE"].exists()
    exported = dict(
        line.split("=", 1)
        for line in paths["CAPTURE_ENV"].read_text().splitlines()
        if "=" in line
    )
    cache_root = (
        "/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/"
        "zjh_25110740047/.cache/huggingface"
    )
    expected_preload = f"{conda_env}/lib/libstdc++.so.6"
    if previous_preload := os.environ.get("LD_PRELOAD"):
        expected_preload = f"{expected_preload}:{previous_preload}"
    expected = {
        "CONDA_PREFIX": conda_env,
        "LD_PRELOAD": expected_preload,
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": cache_root,
        "HF_HUB_CACHE": f"{cache_root}/hub",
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
        assert exported.get(key) == value, key
    for key in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
    ):
        assert key not in exported, key
    assert {
        key: value
        for key, value in exported.items()
        if key.startswith("MODEL0_")
    } == {
        "MODEL0_NUM_CPUS": "999",
        "MODEL0_TRAIN_FOLD_COUNT": "999",
    }


def test_launcher_passes_quoted_overrides_after_defaults(
    tmp_path: Path,
) -> None:
    overrides = [
        "--year",
        "[[2024]]",
        "--num-cpus",
        "32",
        "--model-root",
        "model output with spaces",
    ]
    paths = _launch_fake_python(tmp_path, 0, overrides)
    arguments = paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1]
    assert arguments == [
        "-m",
        "model0.train",
        *_task_arguments(extra_arguments=overrides),
    ]
    assert not paths["CAPTURE_UNEXPECTED_FINALIZE"].exists()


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
    tmp_path, overrides, level
):
    paths = _launch_fake_python(tmp_path, 0, overrides, target_level=level)
    arguments = paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1]
    assert arguments == [
        "-m",
        "model0.train",
        *_task_arguments(level, extra_arguments=overrides),
    ]


def test_launcher_keeps_empty_bash_arrays_empty(tmp_path):
    paths = _launch_fake_python(
        tmp_path,
        0,
        [],
        shell_sources={
            "taxon_exclude.sh": "EXCLUDE_GENUS=()\nEXCLUDE_SPECIES=()\n",
            "taxon_target.sh": "TARGET_GENUS=()\nTARGET_SPECIES=()\n",
        },
    )
    arguments = paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1]
    assert arguments == ["-m", "model0.train", *_task_arguments(empty=True)]


@pytest.mark.parametrize(
    "replacement", [[], ["Custom species", "Other species", "Custom species"]]
)
def test_launcher_passes_duplicate_and_empty_taxon_overrides_at_end(
    tmp_path, replacement
):
    overrides = [
        "--exclude-taxon",
        *replacement,
        "--target-taxon",
        *replacement,
    ]
    paths = _launch_fake_python(tmp_path, 0, overrides)
    arguments = paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1]
    assert arguments == [
        "-m",
        "model0.train",
        *_task_arguments(extra_arguments=overrides),
    ]


@pytest.mark.parametrize("filename", ["taxon_exclude.sh", "taxon_target.sh"])
@pytest.mark.parametrize("source", [None, 'BROKEN_ARRAY=("unfinished"\n'])
def test_launcher_stops_before_training_when_bash_source_fails(
    tmp_path, filename, source
):
    paths = _launch_fake_python(
        tmp_path,
        0,
        [],
        shell_sources=TAXON_SHELL | {filename: source},
        source_failure=True,
    )
    assert not paths["CAPTURE_UNEXPECTED_FINALIZE"].exists()
