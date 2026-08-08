from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step10_download_AEF_LULC as step10_download  # noqa: E402


def test_s5cmd_base_command_uses_configured_worker_count(monkeypatch) -> None:
    monkeypatch.setattr(step10_download, "S5CMD_NUM_WORKERS", 7)

    command = step10_download.s5cmd_base_command()

    assert command[:3] == [step10_download.S5CMD_BINARY, "--numworkers", "7"]
    assert "--no-sign-request" in command


def test_parse_s5cmd_cp_manifest_preserves_quoted_paths(tmp_path: Path) -> None:
    commands_path = tmp_path / "download.s5cmd"
    commands_path.write_text(
        '\n# comment\ncp "s3://bucket/path/a b.tif" "LargeImages/LULC/a b.tif"\n',
        encoding="utf-8",
    )

    entries = step10_download.parse_s5cmd_cp_manifest(commands_path)

    assert len(entries) == 1
    assert entries[0].source_uri == "s3://bucket/path/a b.tif"
    assert entries[0].local_path == Path("LargeImages/LULC/a b.tif")


def test_verify_manifest_treats_size_mismatch_as_warning(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    local_path = Path("LargeImages/LULC/tile.tif")
    local_path.parent.mkdir(parents=True)
    local_path.write_bytes(b"abc")
    commands_path = tmp_path / "download.s5cmd"
    source_uri = "s3://bucket/tile.tif"
    commands_path.write_text(
        f'cp "{source_uri}" "{local_path}"\n',
        encoding="utf-8",
    )

    rows = step10_download.verify_manifest(
        "LULC",
        commands_path,
        remote_size_collector=lambda uris: {source_uri: 10},
        readability_checker=lambda path: (True, ""),
    )
    summary = step10_download.summarize_rows(rows)

    assert rows[0].status == "warning"
    assert "size mismatch" in rows[0].warning
    assert summary.failed == 0
    assert summary.warnings == 1


def test_collect_remote_sizes_preserves_source_uri_keys(monkeypatch) -> None:
    lulc_uri = "s3://io-10m-annual-lulc/30T_2024.tif"
    aef_uri = (
        "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2024/30N/tile.tiff"
    )
    s5cmd_stdout = "\n".join(
        [
            "2025/06/23 20:28:29         122165356  30T_2024.tif",
            "2025/11/05 04:33:07        3481327438  "
            "tge-labs/aef/v1/annual/2024/30N/tile.tiff",
        ]
    )

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout=s5cmd_stdout)

    monkeypatch.setattr(step10_download.subprocess, "run", fake_run)

    sizes = step10_download.collect_remote_sizes([lulc_uri, aef_uri])

    assert sizes == {
        lulc_uri: 122165356,
        aef_uri: 3481327438,
    }


def test_verify_manifest_accepts_s5cmd_object_key_output(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    local_path = Path("LargeImages/LULC/30T_2024.tif")
    local_path.parent.mkdir(parents=True)
    local_path.write_bytes(b"x" * 4)
    source_uri = "s3://io-10m-annual-lulc/30T_2024.tif"
    commands_path = tmp_path / "download.s5cmd"
    commands_path.write_text(
        f'cp "{source_uri}" "{local_path}"\n',
        encoding="utf-8",
    )

    def fake_run(*args, **kwargs):
        return SimpleNamespace(
            stdout="2025/06/23 20:28:29                 4  30T_2024.tif\n"
        )

    monkeypatch.setattr(step10_download.subprocess, "run", fake_run)

    rows = step10_download.verify_manifest(
        "LULC",
        commands_path,
        readability_checker=lambda path: (True, ""),
    )
    summary = step10_download.summarize_rows(rows)

    assert rows[0].status == "ok"
    assert rows[0].remote_bytes == 4
    assert rows[0].size_match is True
    assert rows[0].error == ""
    assert summary.failed == 0


def test_verify_manifest_fails_missing_local_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    commands_path = tmp_path / "download.s5cmd"
    source_uri = "s3://bucket/missing.tif"
    commands_path.write_text(
        f'cp "{source_uri}" "LargeImages/LULC/missing.tif"\n',
        encoding="utf-8",
    )

    rows = step10_download.verify_manifest(
        "LULC",
        commands_path,
        remote_size_collector=lambda uris: {source_uri: 4},
        readability_checker=lambda path: (True, ""),
    )
    summary = step10_download.summarize_rows(rows)

    assert rows[0].status == "failed"
    assert "local file missing" in rows[0].error
    assert summary.failed == 1


def test_check_file_readability_validates_vrt_xml(tmp_path: Path) -> None:
    valid_vrt = tmp_path / "valid.vrt"
    invalid_vrt = tmp_path / "invalid.vrt"
    valid_vrt.write_text("<VRTDataset></VRTDataset>", encoding="utf-8")
    invalid_vrt.write_text("<VRTDataset>", encoding="utf-8")

    assert step10_download.check_file_readability(valid_vrt) == (True, "")
    readable, message = step10_download.check_file_readability(invalid_vrt)

    assert readable is False
    assert "VRT parse failed" in message
