from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER_PATH = Path(__file__).resolve().parents[1] / "run_multiclass_gpu.sh"
TASK_ARGUMENTS = [
    "--random-state",
    "42",
    "--target-level",
    "genus",
    "--year",
    "[[2020,2021,2022,2023,2024],[2022,2023,2024],[2024]]",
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
    "8",
    "--num-cpus",
    "16",
    "--num-gpus",
    "1",
    "--memory-limit",
    "128",
    "--time-limit",
    "null",
    "--eval-metric",
    "f1_macro",
    "--model-root",
    "sync/predictors",
]


def _bash_executable() -> str:
    """Use Git Bash on Windows; the system bash command can be a WSL stub."""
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
    tmp_path: Path, python_exit_code: int, extra_arguments: list[str]
):
    """Replace Conda and Python with shell fakes; never load a training runtime."""
    bash = _bash_executable()
    repo = tmp_path / "project with spaces"
    repo.mkdir()
    launcher = repo / LAUNCHER_PATH.name
    shutil.copyfile(LAUNCHER_PATH, launcher)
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
        export HF_ENDPOINT=stale HF_HOME=stale HF_HUB_CACHE=stale
        export TABPFN_MODEL_CACHE_DIR=stale
        export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 TABPFN_NO_BROWSER=0
        export MODEL0_NUM_CPUS=999 MODEL0_TRAIN_FOLD_COUNT=999
    else
        printf 'Unexpected conda command: %s\\n' "$*" >&2
        return 91
    fi
}
""",
    )
    _write_shell(
        fake_bin / "python",
        """#!/usr/bin/env bash
set -euo pipefail
[[ "${FAKE_ACTIVATED:-}" == 1 ]]
printf '%s\\0' "$@" > "$CAPTURE_ARGS"
pwd > "$CAPTURE_CWD"
env > "$CAPTURE_ENV"
exit "$FAKE_PYTHON_EXIT_CODE"
""",
    )
    _write_shell(
        repo / "run.sh", 'printf bad > "$CAPTURE_UNEXPECTED_FINALIZE"\nexit 92\n'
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
        key: value for key, value in os.environ.items() if not key.startswith("MODEL0_")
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
        [bash, launcher.as_posix(), *extra_arguments],
        cwd=tmp_path,
        env=environ,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == python_exit_code, f"{result.stdout}{result.stderr}"
    return paths


@pytest.mark.parametrize("python_exit_code", [0, 23])
def test_launcher_activates_then_passes_cli_config_and_executes_python(
    tmp_path: Path, python_exit_code: int
) -> None:
    paths = _launch_fake_python(tmp_path, python_exit_code, [])
    assert paths["CAPTURE_ACTIVATION"].read_text().strip() == (
        "/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/"
        ".conda/envs/ag161-cuda124"
    )
    assert paths["CAPTURE_ARGS"].read_bytes().decode().split("\0")[:-1] == [
        "model0/main_multiclass.py",
        *TASK_ARGUMENTS,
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
        "/cpfs01/projects-HDD/cfff-ef56444dc2d8_HDD/zjh_25110740047/.cache/huggingface"
    )
    expected = {
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": cache_root,
        "HF_HUB_CACHE": f"{cache_root}/hub",
        "TABPFN_MODEL_CACHE_DIR": f"{cache_root}/tabpfn",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TABPFN_NO_BROWSER": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    for key, value in expected.items():
        assert exported.get(key) == value, key
    assert {
        key: value for key, value in exported.items() if key.startswith("MODEL0_")
    } == {
        "MODEL0_NUM_CPUS": "999",
        "MODEL0_TRAIN_FOLD_COUNT": "999",
    }


def test_launcher_passes_quoted_overrides_after_defaults(tmp_path: Path) -> None:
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
    assert arguments == ["model0/main_multiclass.py", *TASK_ARGUMENTS, *overrides]
    assert not paths["CAPTURE_UNEXPECTED_FINALIZE"].exists()
