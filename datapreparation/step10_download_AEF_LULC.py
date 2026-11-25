"""下载 AEF/LULC 影像并校验本地文件.

用途:
  执行 Step10 生成的 AEF 与 LULC s5cmd 下载清单;
  下载后校验本地文件。
核心流程:
  1. 依次执行 AEF 与 LULC 的 s5cmd run 下载清单。
  2. 解析清单中的 cp 源路径和本地目标路径。
  3. 用 s5cmd ls 获取远端对象大小,检查本地文件是否存在并可读取。
  4. 将每个对象的校验状态写入 CSV 报告;存在硬错误时终止脚本。
参考文档:
  s5cmd: https://github.com/peak/s5cmd
输入目录与命名:
  sync/step10_estimate_AEF_LULC/download_AEF.s5cmd
  sync/step10_estimate_AEF_LULC/download_LULC.s5cmd
输出目录与命名:
  LargeImages/AEF 与 LargeImages/LULC 为下载目标目录;
  sync/step10_estimate_AEF_LULC/download_verify_report.csv 为校验报告;
  下载日志位于 sync/step10_estimate_AEF_LULC/,
  文件名为 download_[dataset].stdout.log/stderr.log。
可配置参数:
  DOWNLOAD_MANIFESTS、REPORT_PATH、DOWNLOAD_LOG_DIR、S5CMD_BINARY、
  S5CMD_NO_SIGN_REQUEST、S5CMD_NUM_WORKERS。
重要说明:
  本地总字节数与远端总字节数不一致时只记录 warning,不作为硬错误。
  本地文件缺失、远端对象缺失、GeoTIFF/VRT 无法读取会作为硬错误。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import shlex
import subprocess
import tempfile
from typing import NamedTuple
import xml.etree.ElementTree as ET

import rasterio

# Step10 估算脚本生成的 s5cmd 下载清单
DOWNLOAD_MANIFESTS = {
    "AEF": Path("sync/step10_estimate_AEF_LULC/download_AEF.s5cmd"),
    "LULC": Path("sync/step10_estimate_AEF_LULC/download_LULC.s5cmd"),
}

# 下载与校验日志输出目录
DOWNLOAD_LOG_DIR = Path("sync/step10_estimate_AEF_LULC")

# 每个对象的下载后校验报告
REPORT_PATH = DOWNLOAD_LOG_DIR / "download_verify_report.csv"

# s5cmd 可执行文件及公开桶访问参数
S5CMD_BINARY = "s5cmd"
S5CMD_NO_SIGN_REQUEST = True
# 通过本机代理访问公开桶时限制并发,避免连接资源耗尽
S5CMD_NUM_WORKERS = 100

REPORT_COLUMNS = [
    "dataset",
    "source_uri",
    "local_path",
    "remote_bytes",
    "local_bytes",
    "exists",
    "size_match",
    "readable",
    "status",
    "warning",
    "error",
]

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT
)


@dataclass(frozen=True)
class DownloadEntry:
    """One S3 source and its local target from a download manifest."""

    source_uri: str
    local_path: Path
    line_number: int


class VerificationRow(NamedTuple):
    """Download verification results for one manifest entry."""

    dataset: str
    source_uri: str
    local_path: Path
    remote_bytes: int | None
    local_bytes: int | None
    exists: bool
    size_match: bool | None
    readable: bool | None
    status: str
    warning: str
    error: str


@dataclass(frozen=True)
class VerificationSummary:
    """File counts and byte totals for a verification report."""

    total: int
    ok: int
    warnings: int
    failed: int
    remote_bytes: int
    local_bytes: int
    size_mismatches: int

    @property
    def has_failures(self) -> bool:
        """Whether any file has a hard verification failure."""
        return self.failed > 0

    @property
    def has_total_size_warning(self) -> bool:
        """Whether local and remote byte totals differ."""
        return self.remote_bytes != self.local_bytes


def human_size(num_bytes: int) -> str:
    """Format a byte count using binary units."""
    num = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]:
        if num < 1024 or unit == "PiB":
            return f"{num:.2f} {unit}"
        num /= 1024
    raise RuntimeError("unreachable")


def parse_s5cmd_cp_manifest(commands_path: Path) -> list[DownloadEntry]:
    """Parse supported copy commands while preserving manifest order."""
    if not commands_path.exists():
        raise FileNotFoundError(f"s5cmd manifest not found: {commands_path}")

    entries = []
    for line_number, raw_line in enumerate(
        commands_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = shlex.split(line)
        if len(parts) != 3 or parts[0] != "cp":
            raise ValueError(
                f"Unsupported s5cmd command at {commands_path}:{line_number}: "
                f"{raw_line}"
            )

        source_uri, local_path = parts[1], Path(parts[2])
        if not source_uri.startswith("s3://"):
            raise ValueError(
                f"s5cmd source must be an S3 URI at "
                f"{commands_path}:{line_number}: {source_uri}"
            )
        entries.append(
            DownloadEntry(
                source_uri=source_uri,
                local_path=local_path,
                line_number=line_number,
            )
        )

    if not entries:
        raise ValueError(f"s5cmd manifest has no cp commands: {commands_path}")

    return entries


def s5cmd_base_command() -> list[str]:
    """Build the s5cmd command prefix from the configured options."""
    command = [S5CMD_BINARY, "--numworkers", str(S5CMD_NUM_WORKERS)]
    if S5CMD_NO_SIGN_REQUEST:
        command.append("--no-sign-request")
    return command


def run_s5cmd_manifest(dataset_name: str, commands_path: Path) -> None:
    """Run a download manifest and retain its stdout and stderr logs."""
    if not commands_path.exists():
        raise FileNotFoundError(f"s5cmd manifest not found: {commands_path}")

    DOWNLOAD_LOG_DIR.mkdir(parents=True, exist_ok=True)
    dataset_key = dataset_name
    stdout_path = DOWNLOAD_LOG_DIR / f"download_{dataset_key}.stdout.log"
    stderr_path = DOWNLOAD_LOG_DIR / f"download_{dataset_key}.stderr.log"
    command = [*s5cmd_base_command(), "run", str(commands_path)]

    LOGGER.info(
        "Downloading %s with s5cmd manifest: %s", dataset_name, commands_path
    )
    LOGGER.info("+ %s", " ".join(command))
    LOGGER.info("%s stdout log: %s", dataset_name, stdout_path)
    LOGGER.info("%s stderr log: %s", dataset_name, stderr_path)

    with (
        stdout_path.open("w", encoding="utf-8") as stdout_file,
        stderr_path.open("w", encoding="utf-8") as stderr_file,
    ):
        subprocess.run(
            command,
            check=True,
            text=True,
            stdout=stdout_file,
            stderr=stderr_file,
        )


def collect_remote_sizes(source_uris: Sequence[str]) -> dict[str, int]:
    """Query S3 object sizes and map them back to the requested URIs."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".s5cmd", delete=False, encoding="utf-8"
    ) as f:
        commands_path = Path(f.name)
        for uri in sorted(set(source_uris)):
            f.write(f'ls "{uri}"\n')

    LOGGER.info("Reading remote object sizes with s5cmd ls")
    try:
        result = subprocess.run(
            [*s5cmd_base_command(), "run", str(commands_path)],
            check=True,
            text=True,
            capture_output=True,
        )
    finally:
        commands_path.unlink(missing_ok=True)

    listed_sizes = parse_s5cmd_ls_stdout(result.stdout)
    return match_remote_sizes_to_source_uris(source_uris, listed_sizes)


def parse_s5cmd_ls_stdout(stdout: str) -> dict[str, int]:
    """Read object sizes from valid s5cmd listing rows."""
    sizes = {}
    for line in stdout.splitlines():
        parts = line.split(maxsplit=3)
        if len(parts) < 4:
            continue

        try:
            size = int(parts[2])
        except ValueError:
            continue

        sizes[parts[3]] = size
    return sizes


def s3_object_key(source_uri: str) -> str:
    """Extract the object key from an S3 URI."""
    bucket_and_key = source_uri.removeprefix("s3://")
    _, separator, object_key = bucket_and_key.partition("/")
    if not separator or not object_key:
        raise ValueError(f"S3 URI must include an object key: {source_uri}")
    return object_key


def match_remote_sizes_to_source_uris(
    source_uris: Sequence[str],
    listed_sizes: dict[str, int],
) -> dict[str, int]:
    """Match listing sizes by full URI first, then by object key."""
    remote_sizes = {}
    for source_uri in source_uris:
        object_key = s3_object_key(source_uri)
        for listed_key in (source_uri, object_key):
            if listed_key in listed_sizes:
                remote_sizes[source_uri] = listed_sizes[listed_key]
                break
    return remote_sizes


def check_file_readability(local_path: Path) -> tuple[bool, str]:
    """Check VRT or GeoTIFF readability and report any failure."""
    suffix = local_path.suffix.lower()
    if suffix == ".vrt":
        try:
            ET.parse(local_path)
        except (ET.ParseError, OSError) as exc:
            return False, f"VRT parse failed: {exc}"
        return True, ""

    if suffix in {".tif", ".tiff"}:
        try:
            with rasterio.open(local_path) as dataset:
                _ = (dataset.count, dataset.width, dataset.height)
        except Exception as exc:
            LOGGER.warning(
                "GeoTIFF read failed: %s", local_path, exc_info=True
            )
            return False, f"GeoTIFF read failed: {exc}"
        return True, ""

    return True, ""


def _verify_entry(
    entry: DownloadEntry,
    remote_bytes: int | None,
    readability_checker: Callable[[Path], tuple[bool, str]],
) -> dict[str, object]:
    """Collect one file's verification fields in manifest order."""
    exists = entry.local_path.exists()
    local_bytes = entry.local_path.stat().st_size if exists else None
    warnings = []
    errors = []
    readable = None

    if remote_bytes is None:
        errors.append("remote object missing from s5cmd ls output")

    size_match = None
    if exists and remote_bytes is not None:
        size_match = local_bytes == remote_bytes
        if not size_match:
            warnings.append(
                f"size mismatch: remote={remote_bytes} local={local_bytes}"
            )

    if not exists:
        errors.append("local file missing")
    else:
        readable, readability_error = readability_checker(entry.local_path)
        if not readable:
            errors.append(readability_error)

    status = "ok"
    if errors:
        status = "failed"
    elif warnings:
        status = "warning"

    return {
        "source_uri": entry.source_uri,
        "local_path": entry.local_path,
        "remote_bytes": remote_bytes,
        "local_bytes": local_bytes,
        "exists": exists,
        "size_match": size_match,
        "readable": readable,
        "status": status,
        "warning": "; ".join(warnings),
        "error": "; ".join(errors),
    }


def verify_manifest(
    dataset_name: str,
    commands_path: Path,
    *,
    remote_size_collector: Callable[
        [Sequence[str]], dict[str, int]
    ] = collect_remote_sizes,
    readability_checker: Callable[
        [Path], tuple[bool, str]
    ] = check_file_readability,
) -> list[VerificationRow]:
    """Verify entries and warn on size differences."""
    entries = parse_s5cmd_cp_manifest(commands_path)
    remote_sizes = remote_size_collector(
        [entry.source_uri for entry in entries]
    )

    return [
        VerificationRow(
            dataset=dataset_name,
            **_verify_entry(
                entry, remote_sizes.get(entry.source_uri), readability_checker
            ),
        )
        for entry in entries
    ]


def summarize_rows(rows: Sequence[VerificationRow]) -> VerificationSummary:
    """Summarize verification outcomes and local/remote byte totals."""
    return VerificationSummary(
        total=len(rows),
        ok=sum(row.status == "ok" for row in rows),
        warnings=sum(row.status == "warning" for row in rows),
        failed=sum(row.status == "failed" for row in rows),
        remote_bytes=sum(row.remote_bytes or 0 for row in rows),
        local_bytes=sum(row.local_bytes or 0 for row in rows),
        size_mismatches=sum(row.size_match is False for row in rows),
    )


def write_report(rows: Iterable[VerificationRow], report_path: Path) -> None:
    """Write verification rows in the configured CSV column order."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "dataset": row.dataset,
                    "source_uri": row.source_uri,
                    "local_path": str(row.local_path),
                    "remote_bytes": ""
                    if row.remote_bytes is None
                    else row.remote_bytes,
                    "local_bytes": ""
                    if row.local_bytes is None
                    else row.local_bytes,
                    "exists": row.exists,
                    "size_match": ""
                    if row.size_match is None
                    else row.size_match,
                    "readable": "" if row.readable is None else row.readable,
                    "status": row.status,
                    "warning": row.warning,
                    "error": row.error,
                }
            )


def log_summary(summary: VerificationSummary) -> None:
    """Log verification totals and any aggregate size warning."""
    LOGGER.info(
        "Step10 download verification summary: total=%s ok=%s warnings=%s "
        "failed=%s size_mismatches=%s",
        summary.total,
        summary.ok,
        summary.warnings,
        summary.failed,
        summary.size_mismatches,
    )
    LOGGER.info(
        "Remote bytes=%s (%s); local bytes=%s (%s)",
        summary.remote_bytes,
        human_size(summary.remote_bytes),
        summary.local_bytes,
        human_size(summary.local_bytes),
    )
    if summary.has_total_size_warning:
        LOGGER.warning(
            "Local total bytes differ from remote total bytes; "
            "this is reported as a warning only."
        )


def main() -> None:
    """Download and verify datasets, raising on hard failures."""
    all_rows = []
    for dataset_name, commands_path in DOWNLOAD_MANIFESTS.items():
        run_s5cmd_manifest(dataset_name, commands_path)
        all_rows.extend(verify_manifest(dataset_name, commands_path))

    write_report(all_rows, REPORT_PATH)
    LOGGER.info("Wrote verification report: %s", REPORT_PATH)

    summary = summarize_rows(all_rows)
    log_summary(summary)
    if summary.has_failures:
        raise RuntimeError(
            "Step10 download verification failed: "
            f"{summary.failed} object(s) have hard errors. "
            f"See {REPORT_PATH}."
        )


if __name__ == "__main__":
    main()
