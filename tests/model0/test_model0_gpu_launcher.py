"""Check the shell launcher argument and environment contract."""

# Semgrep requires assertions that also run under Python -O.
# ruff: file-ignore[pytest-unittest-assertion]

from __future__ import annotations

import os
from pathlib import Path
import shutil
from subprocess import CompletedProcess  # ruff: ignore[suspicious-subprocess-import]
from subprocess import run  # ruff: ignore[suspicious-subprocess-import]
import sys
from unittest import TestCase

import geopandas
import pandas as pd
import pyproj
import pytest
import shapely

from model0.data_loader import load

CHECK = TestCase()

ROOT = Path(__file__).resolve().parents[2]
PREPARE = "datapreparation.data_clean"
TRAIN = "model0.train"
GENERA = ["Alnus", "Betula", "Fagus", "Populus"]
EXCLUSIONS = [
    "Abies",
    "Acacia",
    "Acer",
    "Aesculus",
    "Ailanthus",
    "Amelanchier",
    "Aralia",
    "Arbutus",
    "Aria",
    "Broussonetia",
    "Buxus",
    "Caragana",
    "Carpinus",
    "Castanea",
    "Cedrus",
    "Chamaecyparis",
    "Cocos",
    "Coffea",
    "Cormus",
    "Cornus",
    "Corylus",
    "Crataegus",
    "Cryptomeria",
    "Cupressus",
    "Cydonia",
    "Erica",
    "Euonymus",
    "Ficus",
    "Frangula",
    "Fraxinus",
    "Hedlundia",
    "Ilex",
    "Juglans",
    "Juniperus",
    "Laburnum",
    "Larix",
    "Laurus",
    "Ligustrum",
    "Malus",
    "Morus",
    "Myrtus",
    "Olea",
    "Ostrya",
    "Paliurus",
    "Paulownia",
    "Phillyrea",
    "Phoenix",
    "Picea",
    "Pinus",
    "Pistacia",
    "Platanus",
    "Prunus",
    "Pseudotsuga",
    "Ptelea",
    "Pterocarya",
    "Pyrus",
    "Quercus",
    "Rhamnus",
    "Rhododendron",
    "Rhus",
    "Rosa",
    "Salix",
    "Sambucus",
    "Scandosorbus",
    "Sorbaronia",
    "Sorbus",
    "Staphylea",
    "Syringa",
    "Taxodium",
    "Taxus",
    "Thuja",
    "Tilia",
    "Torminalis",
    "Triplochiton",
    "Tsuga",
    "Ulmus",
    "Vachellia",
    "Viburnum",
]
PREPARE_DEFAULTS = {
    "--year": ["2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024"],
    "--lifeform": ["tree"],
    "--target-taxon": GENERA,
    "--exclude-taxon": EXCLUSIONS,
    "--keep-ratio": ["0.001"],
    "--bounding-box": [
        '{"lon_min":-10.0,"lon_max":40.0,"lat_min":35.0,"lat_max":70.0}'
    ],
    "--max-coordinate-uncertainty-in-meters": ["10"],
    "--minimum-class-records": ["0"],
    "--strict-lifeform-filter": ["true"],
    "--spatial-grid-size": ["10000"],
    "--spatial-crs": ["3035"],
    "--spatial-buffer-distance": ["500"],
    "--test-size": ["0.2"],
    "--train-fold-count": ["9"],
}
TRAIN_DEFAULTS = {
    "--num-cpus": ["-1"],
    "--num-gpus": ["-1"],
    "--memory-limit": ["-1"],
    "--time-limit": ["null"],
    "--eval-metric": ["f1_macro"],
}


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


@pytest.fixture(name="repo")
def launcher_project(tmp_path: Path) -> Path:
    """Copy launch scripts to a project without a training package."""
    project = tmp_path / "project with spaces"
    (project / "model0").mkdir(parents=True)
    (project / "bin").mkdir()
    # Git Bash prepends /usr/bin on startup, ahead of our test date.
    _write_shell(project / "env.sh", 'export PATH="$PWD/bin:$PATH"\n')
    for script in ("train.sh", "init.sh", "model0/taxon_exclude.sh"):
        shutil.copyfile(ROOT / script, project / script)
    for path in ("bin/conda", "keepcpualive.sh"):
        _write_shell(
            project / path, "#!/usr/bin/env bash\ntouch unexpected\nexit 91\n"
        )
    return project


def _launch(
    repo: Path, arguments: list[str], env: dict[str, str]
) -> CompletedProcess[str]:
    """Run Bash in isolation with the activated interpreter on PATH."""
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MODEL0_") and key != "PYTHONPATH"
    }
    python_dir = Path(sys.executable).parent
    environ.update(
        BASH_ENV="./env.sh",
        PATH=os.pathsep.join((str(python_dir), environ["PATH"])),
        HF_ENDPOINT="stale",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        MODEL0_NUM_CPUS="999",
        MODEL0_TRAIN_FOLD_COUNT="999",
        CUDA_VISIBLE_DEVICES="3",
        **env,
    )
    result = run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [_bash_executable(), "train.sh", *arguments],
        cwd=repo,
        env=environ,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    CHECK.assertFalse((repo / "unexpected").exists())
    return result


def _launch_fake_python(
    repo: Path,
    arguments: list[str] | None = None,
    *,
    train_code: int = 0,
    prepare_code: int = 0,
) -> tuple[CompletedProcess[str], list[str]]:
    """Record the command lines without publishing data or training."""
    _write_shell(
        repo / "bin/python",
        r"""#!/usr/bin/env bash
set -euo pipefail
[[ $1 == -m ]]
printf '%s\n' "$2" >> calls
printf '%s\0' "$@" > "$2.args"
pwd > "$2.cwd"
env > "$2.env"
if [[ $2 == model0.train ]]; then
    exit "$TRAIN_CODE"
fi
[[ $2 == datapreparation.data_clean ]]
exit "$PREPARE_CODE"
""",
    )
    settings = {
        "TRAIN_CODE": str(train_code),
        "PREPARE_CODE": str(prepare_code),
    }
    result = _launch(repo, arguments or [], settings)
    calls = repo / "calls"
    return result, calls.read_text().splitlines() if calls.exists() else []


def _options(repo: Path, module: str) -> dict[str, list[str]]:
    """Decode NUL-delimited options without assuming their order."""
    args = (repo / f"{module}.args").read_bytes().decode().split("\0")
    CHECK.assertEqual(args[:2], ["-m", module])
    options: dict[str, list[str]] = {}
    key = ""
    for arg in args[2:-1]:
        if arg.startswith("--"):
            key = arg
            CHECK.assertNotIn(key, options)
            options[key] = []
        else:
            options[key].append(arg)
    return options


def _check_environment(repo: Path, module: str) -> None:
    """Both stages must run in place and inherit init.sh settings."""
    CHECK.assertTrue(
        (repo / f"{module}.cwd")
        .read_text()
        .strip()
        .endswith("/project with spaces")
    )
    exported = dict(
        line.split("=", 1)
        for line in (repo / f"{module}.env")
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
        if "=" in line
    )
    cache_root = (
        "/inspire/store/project/fdu-zjh-zhangjiang/public"
        "/.cache/huggingface/hub"
    )
    expected = {
        "LD_PRELOAD": os.environ.get("LD_PRELOAD"),
        "MAPPING_NUM_CPUS": os.environ.get("MAPPING_NUM_CPUS") or "-1",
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


@pytest.mark.parametrize(
    ("code", "arguments"),
    [
        (0, []),
        (23, []),
        (130, []),
        (143, []),
        (0, ["--prepare-only"]),
        (0, ["--year", "2024"]),
        (0, ["--num-cpus=3"]),
        (0, ["--model-root", "other"]),
        (0, ["--exclude-taxon"]),
        (0, ["plain"]),
        (0, [""]),
    ],
)
def test_launcher_stages(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    arguments: list[str],
) -> None:
    """Use only script settings and relay the training exit status."""
    if code == 0:
        monkeypatch.delenv("MAPPING_NUM_CPUS", raising=False)
    else:
        monkeypatch.setenv("MAPPING_NUM_CPUS", "32")
    result, modules = _launch_fake_python(repo, arguments, train_code=code)
    CHECK.assertEqual(modules, [PREPARE, TRAIN], result.stderr)
    CHECK.assertEqual(result.returncode, code, result.stderr)
    (run_dir,) = (repo / "sync/predictors").iterdir()
    CHECK.assertRegex(run_dir.name, r"^\d{8}_\d{6}_\d{6}$")
    shared = {
        "--run-dir": [run_dir.relative_to(repo).as_posix()],
        "--random-state": ["42"],
    }
    CHECK.assertEqual(_options(repo, PREPARE), PREPARE_DEFAULTS | shared)
    CHECK.assertEqual(_options(repo, TRAIN), TRAIN_DEFAULTS | shared)
    for module in modules:
        _check_environment(repo, module)


def test_launcher_edited_settings(repo: Path) -> None:
    """Route edits in the local script to their intended stages."""
    path = repo / "train.sh"
    source = path.read_text(encoding="utf-8")
    source = source.replace("sync/predictors", "output with spaces", 1)
    source = source.replace("--lifeform tree", "--lifeform shrub herb")
    source = source.replace("--num-cpus -1", "--num-cpus 3")
    source = source.replace("--random-state 42", "--random-state 17")
    _write_shell(path, source)
    result, modules = _launch_fake_python(repo)
    CHECK.assertEqual(result.returncode, 0, result.stderr)
    CHECK.assertEqual(modules, [PREPARE, TRAIN])
    (run_dir,) = (repo / "output with spaces").iterdir()
    CHECK.assertFalse((repo / "sync").exists())
    prepare = _options(repo, PREPARE)
    train = _options(repo, TRAIN)
    CHECK.assertEqual(
        prepare["--run-dir"], [run_dir.relative_to(repo).as_posix()]
    )
    CHECK.assertEqual(train["--run-dir"], prepare["--run-dir"])
    CHECK.assertEqual(prepare["--lifeform"], ["shrub", "herb"])
    CHECK.assertEqual(train["--num-cpus"], ["3"])
    CHECK.assertEqual(prepare["--random-state"], ["17"])
    CHECK.assertEqual(train["--random-state"], ["17"])


def test_launcher_stages_missing_exclusions(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale environment variable must not mask an old config."""
    monkeypatch.setenv("EXCLUDE_TAXON", "stale")
    _write_shell(repo / "model0/taxon_exclude.sh", "EXCLUDE_GENUS=(Acer)\n")
    result, modules = _launch_fake_python(repo)
    CHECK.assertEqual(modules, [])
    CHECK.assertNotEqual(result.returncode, 0)
    CHECK.assertIn("EXCLUDE_TAXON", result.stderr)


def test_launcher_stages_empty_exclusions(repo: Path) -> None:
    """An explicitly empty list disables exclusions."""
    _write_shell(repo / "model0/taxon_exclude.sh", "EXCLUDE_TAXON=()\n")
    result, modules = _launch_fake_python(repo)
    CHECK.assertEqual(result.returncode, 0, result.stderr)
    CHECK.assertEqual(modules, [PREPARE, TRAIN])
    CHECK.assertEqual(_options(repo, PREPARE)["--exclude-taxon"], [])


def test_launcher_stages_mixed_taxa(repo: Path) -> None:
    """Pass inline family, genus and quoted species names intact."""
    path = repo / "train.sh"
    source = path.read_text(encoding="utf-8").replace(
        "--target-taxon Alnus Betula Fagus Populus",
        '--target-taxon Poaceae Artemisia "Plantago lanceolata"',
    )
    _write_shell(path, source)
    _write_shell(
        repo / "model0/taxon_exclude.sh",
        'EXCLUDE_TAXON=("Fagus sylvatica" NA)\n',
    )
    result, modules = _launch_fake_python(repo)
    CHECK.assertEqual(modules, [PREPARE, TRAIN], result.stderr)
    CHECK.assertEqual(result.returncode, 0, result.stderr)
    options = _options(repo, PREPARE)
    CHECK.assertEqual(
        options["--target-taxon"],
        ["Poaceae", "Artemisia", "Plantago lanceolata"],
    )
    CHECK.assertEqual(options["--exclude-taxon"], ["Fagus sylvatica", "NA"])


def test_launcher_stages_failed_preparation(repo: Path) -> None:
    """A failed preparation must prevent training."""
    result, modules = _launch_fake_python(repo, prepare_code=23)
    CHECK.assertEqual(
        (modules, result.returncode), ([PREPARE], 23), result.stderr
    )


@pytest.mark.parametrize("filename", ["init.sh", "model0/taxon_exclude.sh"])
@pytest.mark.parametrize("source", [None, 'BROKEN_ARRAY=("unfinished"\n'])
def test_launcher_stops_for_broken_config(
    repo: Path, filename: str, source: str | None
) -> None:
    """Stop before preparation when a required config is broken."""
    path = repo / filename
    if source is None:
        path.unlink()
    else:
        _write_shell(path, source)
    result, modules = _launch_fake_python(repo)
    CHECK.assertEqual(modules, [])
    CHECK.assertNotEqual(result.returncode, 0)


def test_launcher_stages_fresh_run(repo: Path) -> None:
    """A second full launch must prepare a new dataset."""
    for _ in range(2):
        result, modules = _launch_fake_python(repo)
        CHECK.assertEqual(result.returncode, 0, result.stderr)
    CHECK.assertEqual(modules, [PREPARE, TRAIN, PREPARE, TRAIN])
    CHECK.assertEqual(len(list((repo / "sync/predictors").iterdir())), 2)


def test_launcher_stages_collision(repo: Path) -> None:
    """Refuse to reuse a timestamp directory even if empty."""
    existing = repo / "sync/predictors/20241201_015959_123456"
    existing.mkdir(parents=True)
    _write_shell(
        repo / "bin/date", f"#!/usr/bin/env bash\necho {existing.name}\n"
    )
    result, modules = _launch_fake_python(repo)
    CHECK.assertEqual(modules, [])
    CHECK.assertNotEqual(result.returncode, 0)
    CHECK.assertEqual(list(existing.iterdir()), [])


def _write_sources(repo: Path) -> None:
    """Build three source tables for fifteen 10 km grid cells."""
    project = pyproj.Transformer.from_crs(3035, 4326, always_xy=True)
    rows = []
    for grid in range(15):
        lon, lat = project.transform(4205000 + 10000 * grid, 3205000)
        for index, genus in enumerate([*GENERA, "Other"]):
            rows.append(
                {
                    "id": f"{grid:02}{index}",
                    "decimalLongitude": lon,
                    "decimalLatitude": lat,
                    "year": 2024,
                    "coordinateUncertaintyInMeters": 5,
                    "family": "Family",
                    "genus": genus,
                    "species": f"{genus} species",
                    "lifeform": "tree",
                }
            )
    records = pd.DataFrame(rows)
    coords = records[["id", "decimalLongitude", "decimalLatitude"]]
    inputs = {
        "step8_spThin": records,
        "step9_tag_ecoregion": coords.assign(
            ECO_NAME="eco", BIOME_NAME="biome", REALM="realm"
        ),
        "step12_extract": coords.assign(
            year=2024, LULC=2, **{f"A{i:02}": float(i) for i in range(64)}
        ),
    }
    for folder, frame in inputs.items():
        source = repo / "sync" / folder
        source.mkdir(parents=True)
        frame.to_parquet(source / "global_2024.parquet", index=False)
    gis = repo / "sync/GISData"
    gis.mkdir()
    geopandas.GeoDataFrame(
        {"ECO_NAME": ["eco"]},
        geometry=[shapely.box(4200000, 3200000, 4350000, 3210000)],
        crs=3035,
    ).to_parquet(gis / "Ecoregions2017_3035.parquet")


def _check_four_genus_run(run_dir: Path) -> None:
    """Compare each ID, target and fold with the old genus workflow."""
    # Baseline from 3d36e34 spatialsplit on sorted IDs. None means test.
    folds = (None, 4, 6, 2, 7, 3, 1, 0, 8, 1, 5, None, 3, None, 6)
    expected = pd.DataFrame(
        [
            (f"{grid:02}{index}", name, fold)
            for grid, fold in enumerate(folds)
            for index, name in enumerate([*GENERA, "background"])
        ],
        columns=["id", "target", "spatial_fold"],
    ).set_index("id")
    data = run_dir / "data"
    train = (
        pd.read_parquet(data / "train.parquet").set_index("id").sort_index()
    )
    test = pd.read_parquet(data / "test.parquet").set_index("id").sort_index()
    CHECK.assertEqual((len(train), len(test)), (60, 15))
    pd.testing.assert_frame_equal(
        train[["target", "spatial_fold"]],
        expected.dropna().astype({"spatial_fold": "int64"}),
    )
    pd.testing.assert_series_equal(
        test["target"], expected.loc[expected["spatial_fold"].isna(), "target"]
    )
    bundle = load(data)
    CHECK.assertEqual(len(bundle["train"]) + len(bundle["validation"]), 60)
    CHECK.assertEqual(
        (len(bundle["test"]), bundle["validation_fold"]), (15, 8)
    )
    CHECK.assertEqual(set(bundle["manifest"]["id"]), set(expected.index))
    CHECK.assertFalse((run_dir / "autogluon").exists())


def test_fresh_four_genus_runs(repo: Path) -> None:
    """Prepare twice, verify the old split and protect existing data."""
    shutil.copytree(
        ROOT / "datapreparation",
        repo / "datapreparation",
        ignore=shutil.ignore_patterns("__pycache__", ".archive"),
    )
    path = repo / "train.sh"
    source = path.read_text(encoding="utf-8")
    years = " ".join(PREPARE_DEFAULTS["--year"])
    _write_shell(path, source.replace(f"--year {years}", "--year 2024"))
    _write_shell(
        repo / "bin/python",
        r"""#!/usr/bin/env bash
set -euo pipefail
[[ $1 == -m ]]
if [[ $2 == model0.train ]]; then
    printf '%s\0' "$@" > "$2.args"
    exit 0
fi
[[ $2 == datapreparation.data_clean ]]
exec "$REAL_PYTHON" "$@"
""",
    )
    _write_sources(repo)
    parent = repo / "sync/predictors"
    runs: set[Path] = set()
    snapshots: dict[Path, bytes] = {}
    for _ in range(2):
        result = _launch(
            repo,
            [],
            {"MAPPING_NUM_CPUS": "1", "REAL_PYTHON": sys.executable},
        )
        CHECK.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        (run_dir,) = set(parent.iterdir()) - runs
        runs.add(run_dir)
        CHECK.assertRegex(run_dir.name, r"^\d{8}_\d{6}_\d{6}$")
        CHECK.assertEqual(
            _options(repo, TRAIN)["--run-dir"],
            [run_dir.relative_to(repo).as_posix()],
        )
        _check_four_genus_run(run_dir)
        log = (run_dir / "clean.log").read_text(encoding="utf-8")
        CHECK.assertIn("train=60 test=15", log)
        CHECK.assertIn("train=60 test=15", result.stderr)
        snapshots.update(
            {file: file.read_bytes() for file in (run_dir / "data").iterdir()}
        )
    CHECK.assertEqual(len(runs), 2)
    CHECK.assertEqual(len(snapshots), 4)
    CHECK.assertEqual(
        snapshots, {file: file.read_bytes() for file in snapshots}
    )
