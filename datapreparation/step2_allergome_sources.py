"""串行采集、筛选和规范化 Allergome 来源, 按科、属、种归组.

输入: sync/step2_allergome_sources/allergome_sources_v2.csv (Code 列)。
流程: 断点差集 -> 页面缓存/下载 -> 同记录筛选 -> GBIF -> 本地归组。
同目录写入 raw/<Code>.html、checkpoint.csv、normalized.jsonl。
grouped.jsonl 为可重建的分组快照, 包含已处理记录。
恢复: 截去未换行残片, 以输出 code 修复 done, 保留 filtered。
写入: 名称全部查完后先刷新 JSONL, 再记 done; 筛除仅记 filtered。
无效或失败的来源下次整条重试。本地写入异常和用户中断传播。
网络: 请求前补足随机 8-14 秒, GBIF 耗时及退避计入冷却。
按斜杠分名并逐次请求; 同次响应给出谱系, 不缓存、不补查。
按种、属、科归组, 缺失记 OTHER。保留中间谱系、文献及多物种关联。
配置: 下方大写变量设置路径、筛选、阶元、COL XR 和网络时限。
训练目标手工整理到 model0/taxon_target.sh。在 ag 环境的项目根目录运行:
    python datapreparation/step2_allergome_sources.py
"""

from collections.abc import Iterable
from copy import deepcopy
import csv
from http import HTTPStatus
import json
from pathlib import Path
import random
import re
import sys
import time
from types import ModuleType
from typing import TYPE_CHECKING
from urllib.parse import parse_qs
from urllib.parse import urljoin
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from bs4 import Tag
from fake_useragent import UserAgent
import requests
from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_exponential

from pygbif import species

if TYPE_CHECKING:
    from pygbif.species import BackboneResponse
    from pygbif.species import Usage
else:
    BackboneResponse = dict[str, object]

_Source = dict[str, str | list[str] | None]
_Groups = dict[tuple[str, ...], list[dict[str, object]]]
_FINISHED_ATTRIBUTE = "allergome_finished"
_OTHER_TERMS = "... other Source Terms"

# 输入、输出均相对项目根目录, 仅使用 v2 的 Code。
OUTPUT_DIR = Path("sync/step2_allergome_sources")
INPUT_PATH = OUTPUT_DIR / "allergome_sources_v2.csv"
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.csv"
OUTPUT_PATH = OUTPUT_DIR / "normalized.jsonl"
GROUPED_PATH = OUTPUT_DIR / "grouped.jsonl"
# Allergome 每次请求前补足最短随机间隔; 超时和退避单位为秒。
WAIT_MIN_SECONDS, WAIT_MAX_SECONDS = 8.0, 14.0
CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS = 15, 45
MAX_ATTEMPTS, RETRY_WAIT_SECONDS = 3, 60
TIMEOUT, GBIF_RETRY_WAIT_SECONDS = (15, 45), 30
BASE_URL = "https://www.allergome.org/script/"
CSV_COLUMNS = (
    "name",
    "source_terms",
    "tissues",
    "routes_of_exposure",
    "species_of_interest",
    "id_bib",
)
# 同一记录的列表成员必须完整匹配, 忽略大小写; Homo sapiens 表示人。
REQUIRED_VALUES = {
    "tissues": "Pollen",
    "routes_of_exposure": "Inhalation",
    "species_of_interest": "Homo sapiens",
}
# 植物界、COL XR 及接受名阶元; 完整祖先谱系不受最终允许阶元限制。
KINGDOM = "Plantae"
CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"
ALLOWED_RANKS = {
    "FAMILY",
    "GENUS",
    "SPECIES",
    "SUBFAMILY",
    "SUBGENUS",
    "SUBSPECIES",
    "VARIETY",
}
# 科及以下阶元按高到低排列, 兼容植物学别名。科以上节点默认高于此表。
_RANKS_BY_LEVEL = (
    "FAMILY SUBFAMILY INFRAFAMILY SUPERTRIBE TRIBE SUBTRIBE INFRATRIBE",
    "SUPRAGENERIC_NAME SUPERGENUS GENUS SUBGENUS INFRAGENUS DIVISION_BOTANY",
    "SUPERSECTION_BOTANY SECTION SECTION_BOTANY SUBSECTION SUBSECTION_BOTANY",
    "SUPERSERIES_BOTANY SERIES SERIES_BOTANY SUBSERIES SUBSERIES_BOTANY",
    "INFRAGENERIC_NAME SPECIES_AGGREGATE SPECIES INFRASPECIFIC_NAME GREX",
    "KLEPTON SUBSPECIES CULTIVAR_GROUP CONVARIETY INFRASUBSPECIFIC_NAME",
    "PROLES RACE NATIO ABERRATION MORPH SUPERVARIETY VARIETY SUBVARIETY",
    "SUPERFORM FORM SUBFORM CULTIVAR STRAIN",
)
RANK_ORDER: dict[str | None, int] = {
    rank: i for i, rank in enumerate(" ".join(_RANKS_BY_LEVEL).split())
}


def _report(message: object) -> None:
    """Write progress to the active terminal and flush immediately."""
    if "stdout" not in vars(sys):
        error = "lost sys.stdout"
        raise RuntimeError(error)
    stream = sys.stdout
    if stream is not None:
        stream.write(str(message))
        stream.write("\n")
        stream.flush()


def _source_fields(soup: BeautifulSoup) -> dict[str, Tag]:
    """Extract source fields and remove nested label rows."""
    fields = {}
    for label in soup.select("td.td_grigio"):
        key = " ".join(label.get_text(" ", strip=True).split())
        value = label.find_next_sibling("td")
        if value is None or key in fields:
            continue
        value = deepcopy(value)
        # 官网未闭合的表格会把后续字段嵌入当前单元格。
        for nested in filter(
            lambda row: row.parent is not None,
            value.select("tr:has(> td.td_grigio)"),
        ):
            nested.decompose()
        fields[key] = value
    return fields


def _reference_ids(references: Tag | None) -> list[str]:
    """Read unique local bibliography identifiers in source order."""
    ids: list[str] = []
    for anchor in references.select("a[href]") if references else []:
        href = anchor.get_attribute_list("href")[0]
        links = (
            re.findall(r"""['"]([^'"]+)['"]""", href)
            if href.lstrip().casefold().startswith("javascript:")
            else [href]
        )
        for link in links:
            ids.extend(_local_ids(link))
    return list(dict.fromkeys(ids))


def _local_ids(link: str) -> list[str]:
    """Read a single numeric ID from a local bibliography URL."""
    url = urlsplit(urljoin(BASE_URL, link))
    values = parse_qs(url.query).get("id_bib", [])
    if (
        url.hostname in {"www.allergome.org", "allergome.org"}
        and url.path == "/script/bibliography.php"
        and len(values) == 1
        and re.fullmatch(r"[0-9]+", values[0])
    ):
        return values
    return []


def _distinct_text(values: Iterable[str]) -> list[str] | None:
    """Keep nonempty, whitespace-normalized values in order."""
    words = (" ".join(value.split()) for value in values if value.strip())
    return list(dict.fromkeys(words)) or None


def parse_source(content: bytes | str, code: str) -> _Source:
    """只解析六个输出字段, 并检查远端页面是否对应当前来源."""
    soup = BeautifulSoup(content, "html.parser")
    for node in soup.find_all(["script", "style"]):
        node.decompose()
    fields = _source_fields(soup)
    found, name = [
        " ".join(fields[key].get_text(" ", strip=True).split())
        if key in fields
        else None
        for key in ("Allergome Code", "Name")
    ]
    if found != code or not name:
        message = (
            f"Expected source {code}; found Code={found!r}, Name={name!r}"
        )
        raise ValueError(message)
    icon = soup.select_one('img[src*="allergens_"]')
    label = (icon.get("alt") or icon.get("title")) if icon else ""
    status = str(label or "").casefold()
    if "molecule" in status and "source" not in status:
        message = f"Code {code} is a molecule page"
        raise ValueError(message)
    record: _Source = {"name": name}
    for key, label in (
        ("source_terms", "Sources"),
        ("tissues", "Tissues"),
        ("routes_of_exposure", "Routes of Exposure"),
    ):
        cell = fields.get(label)
        values: list[str] = []
        if cell is not None:
            values = [
                a.get_text(" ", strip=True)
                for a in cell.select("a[href]")
                if "search_step2.php" in a["href"] and a.get_text(strip=True)
            ] or re.split(
                r"[,;\n]+",
                cell.get_text("\n", strip=True).partition(_OTHER_TERMS)[0],
            )
        record[key] = _distinct_text(values)
    record["species_of_interest"] = _distinct_text(
        a.get_text(" ", strip=True) for a in soup.select("a.animale")
    )
    record["id_bib"] = _reference_ids(fields.get("References"))
    return record


def _fetch_content(session: requests.Session, url: str) -> bytes:
    """Fetch one page and reject unsuccessful HTTP responses."""
    response = session.get(
        url,
        timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
        allow_redirects=False,
    )
    _report(f"{url} HTTP {response.status_code}")
    if response.status_code != HTTPStatus.OK:
        retry_after = response.headers.get("Retry-After")
        message = f"HTTP {response.status_code}; Retry-After={retry_after}"
        raise requests.HTTPError(message, response=response)
    session.headers["Referer"] = url
    return response.content


def _wait_for_request(
    session: requests.Session, rng: ModuleType | random.Random
) -> None:
    """Use the supplied generator to pace successive requests."""
    finished = getattr(session, _FINISHED_ATTRIBUTE, None)
    if finished is not None:
        interval: float = rng.uniform(WAIT_MIN_SECONDS, WAIT_MAX_SECONDS)
        time.sleep(max(0, interval - (time.monotonic() - finished)))


@retry(
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_WAIT_SECONDS),
    after=lambda s: _report(s.outcome.exception()) if s.outcome else None,
    reraise=True,
)
def fetch(session: requests.Session, url: str) -> bytes:
    """每次尝试前补足冷却, 失败尝试也记录结束时刻."""
    _wait_for_request(session, random)
    try:
        return _fetch_content(session, url)
    finally:
        setattr(session, _FINISHED_ATTRIBUTE, time.monotonic())


@retry(
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=GBIF_RETRY_WAIT_SECONDS),
    before_sleep=_report,
    reraise=True,
)
def fetch_name(query_name: str) -> BackboneResponse:
    """逐次请求 GBIF, 不缓存名称或追加谱系补查."""
    return species.name_backbone(
        scientificName=query_name,
        kingdom=KINGDOM,
        strict=True,
        checklistKey=CHECKLIST_KEY,
        timeout=TIMEOUT,
    )


def _group_record(line: str, seen: set[str], groups: _Groups) -> None:
    """Group the first record for each code at its deepest level."""
    record = json.loads(line)
    if record["code"] in seen:
        return
    seen.add(record["code"])
    targets: _Groups = {}
    best = 0
    species_names, genus_names = set(), set()
    for match in record["gbif_matches"]:
        lineage = {
            node["rank"]: node["name"]
            for node in match["classification"]
            if node["name"]
            and node["name"] != "OTHER"
            and RANK_ORDER.get(node["rank"], -1) < RANK_ORDER[match["rank"]]
        }
        lineage[match["rank"]] = match["scientific_name"]
        key = tuple(
            lineage.get(k, "OTHER") for k in ("FAMILY", "GENUS", "SPECIES")
        )
        _, genus, species_name = key
        if species_name != "OTHER":
            species_names.add(species_name)
        if genus != "OTHER":
            genus_names.add(genus)
        level = max(
            (i for i, name in enumerate(key, 1) if name != "OTHER"), default=0
        )
        if level > best:
            targets.clear()
            best = level
        if level == best:
            targets.setdefault(key, []).append(match)
    for key, matches in (targets or {("OTHER", "OTHER", "OTHER"): []}).items():
        groups.setdefault(key, []).append(
            {
                **record,
                "group_matches": matches,
                "multiple_species": len(species_names) > 1,
                "multiple_genera": len(genus_names) > 1,
            }
        )


def group_sources() -> None:
    """Group normalized records with their supporting evidence."""
    groups: _Groups = {}
    seen: set[str] = set()
    with OUTPUT_PATH.open(encoding="utf-8") as source:
        for line in source:
            _group_record(line, seen, groups)
    with GROUPED_PATH.open("w", encoding="utf-8", newline="\n") as output:
        for key, sources in groups.items():
            lineage = dict(
                zip(("family", "genus", "species"), key, strict=True)
            )
            group = {**lineage, "sources": sources}
            output.write(
                json.dumps(group, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    _report(f"Saved {len(groups)} groups.")


def _name_match(code: str, term: str, query: str) -> dict[str, object] | None:
    """Resolve one name and retain its lineage to the accepted leaf."""
    _report(f"Record {code}: {query!a}")
    response = fetch_name(query)
    usage: Usage = response.get("usage") or {}
    status = usage.get("status")
    accepted: Usage = response.get("acceptedUsage") or (
        usage if status == "ACCEPTED" else {}
    )
    match_type = (response.get("diagnostics") or {}).get("matchType")
    if match_type != "EXACT" or status not in {"ACCEPTED", "SYNONYM"}:
        return None
    nodes = response.get("classification") or []
    if not any(
        n.get("rank") == "KINGDOM" and n.get("name") == KINGDOM for n in nodes
    ):
        return None
    name, rank = accepted.get("canonicalName"), accepted.get("rank")
    if not name or rank not in ALLOWED_RANKS:
        return None
    classification = [
        {"rank": n.get("rank"), "name": n.get("name")} for n in nodes
    ]
    start = next(
        (i for i, n in enumerate(classification) if n["rank"] == "FAMILY"), 0
    )
    lineage = classification[start:]
    end = next(
        (
            i
            for i, n in enumerate(lineage)
            if RANK_ORDER.get(n["rank"], -1) >= RANK_ORDER[rank]
        ),
        len(lineage),
    )
    return {
        "source_term": term,
        "query_name": query,
        "scientific_name": name,
        "rank": rank,
        "match_type": "EXACT",
        "status": status,
        "classification": [*lineage[:end], {"rank": rank, "name": name}],
    }


def _matches(
    code: str, terms: list[str] | str | None
) -> list[dict[str, object]]:
    """Resolve all fragments and repeated queries in source order."""
    return [
        match
        for term in terms or []
        for fragment in term.split("/")
        if (match := _name_match(code, term, fragment.strip())) is not None
    ]


def _load_source(
    code: str,
    path: Path,
    session: requests.Session,
    state: dict[str, int | bool],
) -> _Source | None:
    """Load or fetch one source while keeping cache writes fatal."""
    if path.exists():
        content = path.read_bytes()
        try:
            return parse_source(content, code)
        except ValueError as exc:
            _report(f"{code}: invalid cache: {exc!a}")
    try:
        content = _download(code, session, state)
        record = parse_source(content, code)
    except (requests.RequestException, OSError, ValueError) as exc:
        _report(f"{code}: source failed: {exc!a}")
        return None
    path.write_bytes(content)
    return record


def _download(
    code: str, session: requests.Session, state: dict[str, int | bool]
) -> bytes:
    """Warm the session on demand before fetching a source."""
    if not state["initialized"]:
        session.headers.update(
            {
                "User-Agent": UserAgent(
                    platforms=["desktop"], os=["Windows"]
                ).random,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        fetch(session, BASE_URL + "search_step1.php?clear=1")
        state["initialized"] = True
    return fetch(session, BASE_URL + f"dettaglio.php?id_molecule={code}")


def _pending_codes() -> list[str]:
    """Repair partial records and recover pending codes in order."""
    for path in (OUTPUT_PATH, CHECKPOINT_PATH):
        with path.open("a+b") as handle:
            handle.seek(0)
            content = handle.read()
            handle.seek(content.rfind(b"\n") + 1)
            handle.truncate()
    with OUTPUT_PATH.open(encoding="utf-8") as handle:
        completed = dict.fromkeys(json.loads(line)["code"] for line in handle)
    with CHECKPOINT_PATH.open(encoding="utf-8", newline="") as handle:
        states = {
            row["Code"]: row["status"]
            for row in csv.DictReader(handle)
            if row["status"] == "filtered" or row["Code"] in completed
        }
    states.update(dict.fromkeys(completed, "done"))
    with CHECKPOINT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("Code", "status"))
        writer.writerows(states.items())
    with INPUT_PATH.open(encoding="utf-8-sig", newline="") as handle:
        codes = (row["Code"].strip() for row in csv.DictReader(handle))
        return list(
            dict.fromkeys(code for code in codes if code not in states)
        )


def run() -> None:
    """启动修复断点, 遍历一次差集, 先提交规范化结果再记 done."""
    raw_dir = OUTPUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pending = _pending_codes()
    _report(f"Pending {len(pending)} sources.")
    state = {"saved": 0, "filtered": 0, "failed": 0, "initialized": False}
    with (
        OUTPUT_PATH.open("ab") as output,
        CHECKPOINT_PATH.open("a", encoding="utf-8", newline="") as checkpoint,
        requests.Session() as session,
    ):
        writer = csv.writer(checkpoint, lineterminator="\n")
        for code in pending:
            path = raw_dir / f"{code}.html"
            record = _load_source(code, path, session, state)
            if record is None:
                state["failed"] += 1
                continue
            if not all(
                required.casefold()
                in {value.casefold() for value in record[column] or []}
                for column, required in REQUIRED_VALUES.items()
            ):
                writer.writerow((code, "filtered"))
                checkpoint.flush()
                state["filtered"] += 1
                continue
            try:
                matches = _matches(code, record["source_terms"])
            except (requests.RequestException, OSError, ValueError) as exc:
                state["failed"] += 1
                _report(f"{code}: GBIF failed: {exc!a}")
                continue
            content = json.dumps(
                {"code": code, **record, "gbif_matches": matches},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            output.write(f"{content}\n".encode())
            output.flush()
            writer.writerow((code, "done"))
            checkpoint.flush()
            state["saved"] += 1
            _report(f"{code}: saved.")
    group_sources()
    _report(
        f"Pass: pending={len(pending)}, done={state['saved']}, "
        f"filtered={state['filtered']}, failed={state['failed']}.",
    )


if __name__ == "__main__":
    run()
