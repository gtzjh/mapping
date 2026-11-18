"""串行采集、即时筛选并规范化 Allergome 来源，按科、属、种归组.

输入：sync/allergome_sources/allergome_sources_v2.csv，仅使用 Code 列。
流程：断点差集 -> 页面缓存/下载 -> 同记录筛选 -> GBIF -> 本地归组。
输出：同目录的 raw/<Code>.html、checkpoint.csv、normalized.jsonl、
grouped.jsonl。
断点：启动时截去 CSV/JSONL 未换行残片；
以规范化记录的 code 修复 done，保留 filtered。
合格来源全部名称查询成功后先刷新 JSONL，再刷新 done；筛除仅记 filtered，
失败留待下次。
每轮按已有成功记录重建分组；部分失败时分组只是当前快照，
不代表全量完成。
配置：下方大写变量设置路径、同记录筛选条件、COL XR、
允许阶元及请求间隔/重试秒数。
网络：串行请求；Allergome 请求前补足随机 8–14 秒，
GBIF 工作和退避计入冷却时间。
重试耗尽或远端页面无效时继续下一 Code；本地写入异常及用户中断传播，
不提交半条来源。
名称仅按斜杠拆分且逐次请求，不缓存匹配；谱系来自同次响应，不补查、不猜测
上级。
归组优先实际种、属、科，缺失写 OTHER；
保留中间谱系、多物种关联和来源内文献证据。
分组写入中断可在下次运行时重建；终端使用 print，
不生成额外日志或临时分组文件。
从项目根目录运行 conda run --no-capture-output -n ag python
datapreparation/allergome_sources.py。
"""

from copy import deepcopy
import csv
import json
from pathlib import Path
import random
import re
import time
from typing import Any
from urllib.parse import parse_qs
from urllib.parse import urljoin
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from fake_useragent import UserAgent
from pygbif import species
import requests
from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_exponential

# 输入、输出均相对项目根目录；仅使用 v2 的 Code，不迁移旧产物。
OUTPUT_DIR = Path("sync/allergome_sources")
INPUT_PATH = OUTPUT_DIR / "allergome_sources_v2.csv"
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.csv"
OUTPUT_PATH = OUTPUT_DIR / "normalized.jsonl"
GROUPED_PATH = OUTPUT_DIR / "grouped.jsonl"
# Allergome 每次请求前补足最短随机间隔；超时和退避单位为秒。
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
# 同一记录的列表成员必须完整匹配，忽略大小写；Homo sapiens 表示人。
REQUIRED_VALUES = {
    "tissues": "Pollen",
    "routes_of_exposure": "Inhalation",
    "species_of_interest": "Homo sapiens",
}
# 植物界、COL XR 及接受名阶元；完整祖先谱系不受最终允许阶元限制。
KINGDOM = "Plantae"
CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"
ALLOWED_RANKS = {
    "FAMILY",
    "SUBFAMILY",
    "GENUS",
    "SUBGENUS",
    "SPECIES",
    "SUBSPECIES",
    "VARIETY",
}
# 科以下由高到低的 GBIF 阶元；兼容植物学中间阶元别名，科以上节点默认高于
# 此表。
RANK_ORDER = {
    rank: i
    for i, rank in enumerate(
        (
            "FAMILY SUBFAMILY INFRAFAMILY SUPERTRIBE TRIBE "
            "SUBTRIBE INFRATRIBE "
            "SUPRAGENERIC_NAME SUPERGENUS GENUS SUBGENUS "
            "INFRAGENUS DIVISION_BOTANY "
            "SUPERSECTION_BOTANY SECTION SECTION_BOTANY "
            "SUBSECTION SUBSECTION_BOTANY "
            "SUPERSERIES_BOTANY SERIES SERIES_BOTANY "
            "SUBSERIES SUBSERIES_BOTANY "
            "INFRAGENERIC_NAME SPECIES_AGGREGATE SPECIES "
            "INFRASPECIFIC_NAME GREX KLEPTON SUBSPECIES "
            "CULTIVAR_GROUP CONVARIETY "
            "INFRASUBSPECIFIC_NAME PROLES RACE NATIO "
            "ABERRATION "
            "MORPH SUPERVARIETY VARIETY SUBVARIETY "
            "SUPERFORM FORM SUBFORM CULTIVAR STRAIN"
        ).split()
    )
}


def parse_source(content: bytes | str, code: str) -> dict[str, Any]:
    """只解析六个输出字段，并检查远端页面是否对应当前来源."""
    soup = BeautifulSoup(content, "html.parser")
    for node in soup.find_all(["script", "style"]):
        node.decompose()
    fields = {}
    for label in soup.select("td.td_grigio"):
        key = " ".join(label.get_text(" ", strip=True).split())
        value = label.find_next_sibling("td")
        if value is None or key in fields:
            continue
        value = deepcopy(value)
        # 官网未闭合的表格会把后续字段嵌入当前单元格。
        for nested in value.select("tr:has(> td.td_grigio)"):
            if nested.parent is not None:
                nested.decompose()
        fields[key] = value
    found, name = [
        " ".join(fields[key].get_text(" ", strip=True).split())
        if key in fields
        else None
        for key in ("Allergome Code", "Name")
    ]
    if found != code or not name:
        raise ValueError(
            f"Expected source {code}; found Code={found!r}, Name={name!r}"
        )
    icon = soup.select_one('img[src*="allergens_"]')
    status = (
        (icon.get("alt") or icon.get("title") or "").casefold() if icon else ""
    )
    if "molecule" in status and "source" not in status:
        raise ValueError(f"Code {code} is a molecule page")
    record = {"name": name}
    for key, label in (
        ("source_terms", "Sources"),
        ("tissues", "Tissues"),
        ("routes_of_exposure", "Routes of Exposure"),
    ):
        cell = fields.get(label)
        values = []
        if cell is not None:
            values = [
                a.get_text(" ", strip=True)
                for a in cell.select("a[href]")
                if "search_step2.php" in a["href"] and a.get_text(strip=True)
            ] or re.split(
                r"[,;\n]+",
                cell.get_text("\n", strip=True).split(
                    "... other Source Terms"
                )[0],
            )
        record[key] = (
            list(
                dict.fromkeys(
                    " ".join(value.split())
                    for value in values
                    if value.strip()
                )
            )
            or None
        )
    record["species_of_interest"] = (
        list(
            dict.fromkeys(
                " ".join(a.get_text(" ", strip=True).split())
                for a in soup.select("a.animale")
                if a.get_text(strip=True)
            )
        )
        or None
    )
    references, ids = fields.get("References"), []
    for anchor in references.select("a[href]") if references else []:
        # 从普通链接或 javascript:centra(...) 中只读本站文献编号。
        href = anchor["href"]
        links = (
            re.findall(r"""['"]([^'"]+)['"]""", href)
            if href.lstrip().casefold().startswith("javascript:")
            else [href]
        )
        for link in links:
            url = urlsplit(urljoin(BASE_URL, link))
            values = parse_qs(url.query).get("id_bib", [])
            if (
                url.hostname in ("www.allergome.org", "allergome.org")
                and url.path == "/script/bibliography.php"
                and len(values) == 1
                and re.fullmatch(r"[0-9]+", values[0])
            ):
                ids.extend(values)
    record["id_bib"] = list(dict.fromkeys(ids))
    return record


@retry(
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_WAIT_SECONDS),
    after=lambda state: print(state.outcome.exception(), flush=True),
    reraise=True,
)
def fetch(session: requests.Session, url: str) -> bytes:
    """每次尝试前补足冷却，失败尝试也记录结束时刻."""
    finished = getattr(session, "_allergome_finished", None)
    if finished is not None:
        time.sleep(
            max(
                0,
                random.uniform(WAIT_MIN_SECONDS, WAIT_MAX_SECONDS)
                - (time.monotonic() - finished),
            )
        )
    try:
        response = session.get(
            url,
            timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
            allow_redirects=False,
        )
        print(f"{url} HTTP {response.status_code}", flush=True)
        if response.status_code != 200:
            raise requests.HTTPError(
                f"HTTP {response.status_code}; "
                f"Retry-After={response.headers.get('Retry-After')}",
                response=response,
            )
        session.headers["Referer"] = url
        return response.content
    finally:
        session._allergome_finished = time.monotonic()


@retry(
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=GBIF_RETRY_WAIT_SECONDS),
    before_sleep=lambda state: print(state, flush=True),
    reraise=True,
)
def fetch_name(query_name: str) -> dict[str, Any]:
    """逐次请求 GBIF，不缓存名称或追加谱系补查."""
    return species.name_backbone(
        scientificName=query_name,
        kingdom=KINGDOM,
        strict=True,
        checklistKey=CHECKLIST_KEY,
        timeout=TIMEOUT,
    )


def group_sources() -> None:
    """Group normalized records with their supporting evidence."""
    groups, seen = {}, set()
    with OUTPUT_PATH.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record["code"] in seen:
                continue
            seen.add(record["code"])
            targets = {}
            best = 0
            species_names, genus_names = set(), set()
            for match in record["gbif_matches"]:
                lineage = {
                    node["rank"]: node["name"]
                    for node in match["classification"]
                    if node["name"]
                    and node["name"] != "OTHER"
                    and RANK_ORDER.get(node["rank"], -1)
                    < RANK_ORDER[match["rank"]]
                }
                lineage[match["rank"]] = match["scientific_name"]
                family, genus, species_name = key = tuple(
                    lineage.get(rank, "OTHER")
                    for rank in ("FAMILY", "GENUS", "SPECIES")
                )
                if species_name != "OTHER":
                    species_names.add(species_name)
                if genus != "OTHER":
                    genus_names.add(genus)
                level = max(
                    (i for i, name in enumerate(key, 1) if name != "OTHER"),
                    default=0,
                )
                if level > best:
                    targets.clear()
                    best = level
                if level == best:
                    targets.setdefault(key, []).append(match)
            for key, matches in (
                targets or {("OTHER", "OTHER", "OTHER"): []}
            ).items():
                family, genus, species_name = key
                group = groups.setdefault(
                    key,
                    {
                        "family": family,
                        "genus": genus,
                        "species": species_name,
                        "sources": [],
                    },
                )
                group["sources"].append(
                    {
                        **record,
                        "group_matches": matches,
                        "multiple_species": len(species_names) > 1,
                        "multiple_genera": len(genus_names) > 1,
                    }
                )
    with GROUPED_PATH.open("w", encoding="utf-8", newline="\n") as output:
        for group in groups.values():
            output.write(
                json.dumps(group, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    print(f"Saved {len(groups)} groups.", flush=True)


def run() -> None:
    """启动修复断点，遍历一次差集，先提交规范化结果再记 done."""
    raw_dir = OUTPUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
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
        pending = list(
            dict.fromkeys(
                row["Code"].strip()
                for row in csv.DictReader(handle)
                if row["Code"].strip() not in states
            )
        )
    print(f"Pending {len(pending)} sources.", flush=True)
    saved = filtered = failed = 0
    with (
        OUTPUT_PATH.open("ab") as output,
        CHECKPOINT_PATH.open("a", encoding="utf-8", newline="") as checkpoint,
        requests.Session() as session,
    ):
        writer = csv.writer(checkpoint, lineterminator="\n")
        initialized = False
        for code in pending:
            path = raw_dir / f"{code}.html"
            record = None
            if path.exists():
                content = path.read_bytes()
                try:
                    record = parse_source(content, code)
                except ValueError as exc:
                    print(f"{code}: invalid cache: {exc!a}", flush=True)
            if record is None:
                try:
                    if not initialized:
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
                        initialized = True
                    content = fetch(
                        session, BASE_URL + f"dettaglio.php?id_molecule={code}"
                    )
                    record = parse_source(content, code)
                except (requests.RequestException, OSError, ValueError) as exc:
                    failed += 1
                    print(f"{code}: source failed: {exc!a}", flush=True)
                    continue
                path.write_bytes(content)
            if not all(
                required.casefold()
                in {value.casefold() for value in record[column] or []}
                for column, required in REQUIRED_VALUES.items()
            ):
                writer.writerow((code, "filtered"))
                checkpoint.flush()
                filtered += 1
                continue
            record = {"code": code, **record, "gbif_matches": []}
            try:
                for source_term in record["source_terms"] or []:
                    for fragment in source_term.split("/"):
                        query_name = fragment.strip()
                        print(f"Record {code}: {query_name!a}", flush=True)
                        response = fetch_name(query_name)
                        usage = response.get("usage") or {}
                        status = usage.get("status")
                        accepted = response.get("acceptedUsage") or (
                            usage if status == "ACCEPTED" else {}
                        )
                        if (
                            (response.get("diagnostics") or {}).get(
                                "matchType"
                            )
                            == "EXACT"
                            and status in {"ACCEPTED", "SYNONYM"}
                            and any(
                                taxon.get("rank") == "KINGDOM"
                                and taxon.get("name") == KINGDOM
                                for taxon in response.get("classification")
                                or []
                            )
                            and accepted.get("canonicalName")
                            and accepted.get("rank") in ALLOWED_RANKS
                        ):
                            classification = [
                                {
                                    "rank": node.get("rank"),
                                    "name": node.get("name"),
                                }
                                for node in response["classification"]
                            ]
                            family_index = next(
                                (
                                    i
                                    for i, node in enumerate(classification)
                                    if node["rank"] == "FAMILY"
                                ),
                                0,
                            )
                            classification = classification[family_index:]
                            leaf_index = next(
                                (
                                    i
                                    for i, node in enumerate(classification)
                                    if RANK_ORDER.get(node["rank"], -1)
                                    >= RANK_ORDER[accepted["rank"]]
                                ),
                                len(classification),
                            )
                            classification = classification[:leaf_index] + [
                                {
                                    "rank": accepted["rank"],
                                    "name": accepted["canonicalName"],
                                }
                            ]
                            record["gbif_matches"].append(
                                {
                                    "source_term": source_term,
                                    "query_name": query_name,
                                    "scientific_name": accepted[
                                        "canonicalName"
                                    ],
                                    "rank": accepted["rank"],
                                    "match_type": "EXACT",
                                    "status": status,
                                    "classification": classification,
                                }
                            )
            except (requests.RequestException, OSError, ValueError) as exc:
                failed += 1
                print(f"{code}: GBIF failed: {exc!a}", flush=True)
                continue
            payload = json.dumps(
                record, ensure_ascii=False, separators=(",", ":")
            )
            output.write((payload + "\n").encode("utf-8"))
            output.flush()
            writer.writerow((code, "done"))
            checkpoint.flush()
            saved += 1
            print(f"{code}: saved.", flush=True)
    group_sources()
    print(
        f"Pass: pending={len(pending)}, done={saved}, "
        f"filtered={filtered}, failed={failed}.",
        flush=True,
    )


if __name__ == "__main__":
    run()
