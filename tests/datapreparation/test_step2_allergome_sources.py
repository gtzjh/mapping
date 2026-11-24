"""Check the merged source pipeline without real network access."""

from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stdout
import csv
import gzip
import importlib.util
import io
import json
from operator import itemgetter
import os
from pathlib import Path
import socket
from types import MethodType
from types import ModuleType
from types import SimpleNamespace
from typing import IO, NoReturn, TYPE_CHECKING
from unittest.mock import Mock

import pytest
import requests

from datapreparation import step2_allergome_sources as crawl
from pygbif import species

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence, Sized

    InputRow = dict[str, Sequence[object]]

# These JSON fields contain arrays of records in the pipeline's output.
source_entries: Callable[[dict[str, object]], list[dict[str, object]]] = (
    itemgetter("sources")
)
gbif_matches: Callable[[dict[str, object]], list[dict[str, object]]] = (
    itemgetter("gbif_matches")
)

classification_entries: Callable[
    [dict[str, object]], list[dict[str, str | None]]
] = itemgetter("classification")

Normalizer = tuple[ModuleType, list[float]]
Case = tuple[ModuleType, Path, Path, list[float]]
Target = tuple[str, str, str]
Scenario = tuple[
    str, str, list[tuple[str, str]], list[tuple[str, str]], Target
]


def check_equal(actual: object, expected: object) -> None:
    """Compare with Python equality and report both operands."""
    if actual == expected:
        return
    message = f"Expected {expected!r}, got {actual!r}"
    raise AssertionError(message)


def check_count(items: Sized, expected: int) -> None:
    """Report the observed collection alongside its expected length."""
    actual = len(items)
    if actual != expected:
        message = f"Expected {expected} items, got {actual}: {items!r}"
        raise AssertionError(message)


def check_identity(actual: object, expected: object) -> None:
    """Require that two references identify the same object."""
    if actual is not expected:
        message = f"Expected the same object as {expected!r}, got {actual!r}"
        raise AssertionError(message)


def check(condition: object, message: str, *, actual: object = ...) -> None:
    """Report a failed condition with its observed value."""
    if not condition:
        if actual is not ...:
            message = f"{message}. Actual: {actual!r}"
        raise AssertionError(message)


def respond_on_call(mock: Mock, handler: Callable[[], object]) -> None:
    """Run the handler after recording each call to this mock."""
    result: object = None

    def dispatch(_mock: Mock) -> AttributeError | None:
        nonlocal result
        try:
            result = handler()
        except AttributeError as error:
            # Let Mock raise it after attribute lookup has finished.
            return error
        return None

    # Each mock has its own type. Keep a returned exception as data.
    type(mock).side_effect = property(dispatch)
    type(mock).return_value = property(lambda _mock: result)


def path_method(mock: Mock) -> Mock:
    """Bind the mock on instances and leave class calls unbound."""

    def bind(
        receiver: Mock, instance: Path | None, _owner: type[Path]
    ) -> Mock | MethodType:
        return receiver if instance is None else MethodType(receiver, instance)

    mock.__get__ = bind
    return mock


def keyword_mock(respond: Callable[[dict[str, object]], object]) -> Mock:
    """Record a keyword-only call and forward the keyword values."""
    mock = Mock()

    def dispatch() -> object:
        return respond(dict(mock.call_args.kwargs))

    # Bind positional arguments just as the keyword-only mock would.
    respond_on_call(mock, lambda: dispatch(*mock.call_args.args))
    return mock


def fixed_delay() -> Mock:
    """Accept positional delay bounds and always return ten seconds."""
    mock = Mock()

    def delay() -> int:
        return 10

    respond_on_call(mock, lambda: delay(**mock.call_args.kwargs))
    return mock


ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "datapreparation/step2_allergome_sources.py"
FIXTURES = ROOT / "tests/fixtures/allergome"
RANKS = (
    "FAMILY",
    "SUBFAMILY",
    "GENUS",
    "SUBGENUS",
    "SPECIES",
    "SUBSPECIES",
    "VARIETY",
)


@pytest.fixture(name="case")
def offline_case(
    normalizer: Normalizer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Case:
    """Configure a fresh set of input, output, and checkpoint paths."""
    module, sleeps = normalizer
    monkeypatch.setattr(module, "INPUT_PATH", tmp_path / "input.csv")
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(module, "OUTPUT_PATH", tmp_path / "output.jsonl")
    monkeypatch.setattr(module, "GROUPED_PATH", tmp_path / "grouped.jsonl")
    monkeypatch.setattr(module, "CHECKPOINT_PATH", tmp_path / "checkpoint.csv")
    monkeypatch.setattr(
        module, "parse_source", lambda content, _code: json.loads(content)
    )
    return module, module.INPUT_PATH, module.OUTPUT_PATH, sleeps


def write_input(
    path: Path, records: Sequence[dict[str, object] | InputRow]
) -> bytes:
    """Write the input codes and their cached source records."""
    raw = path.parent / "raw"
    raw.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["Code"])
        for index, row in enumerate(records):
            row.setdefault("code", str(index))
            writer.writerow([row["code"]])
            (raw / f"{row['code']}.html").write_text(
                json.dumps(row), encoding="utf-8"
            )
    return path.read_bytes()


def page(
    code: str = "12",
    name: str = "Test",
    extra: str = "",
    encoding: str = "utf-8",
) -> bytes:
    """Render a minimal source page with the specified encoding."""
    return (
        f'<meta charset="{encoding}"><table><tr><td class="td_grigio">'
        f'Allergome Code</td><td>{code}</td></tr><tr><td class="td_grigio">'
        f"Name</td><td>{name}</td></tr>{extra}</table>"
    ).encode(encoding)


@pytest.mark.parametrize(
    ("code", "count"),
    [("2312", 42), ("2275", 7), ("3754", 1), ("1888", 160), ("1741", 185)],
)
def test_saved_source_pages(code: str, count: int) -> None:
    """Verify saved pages have the expected fields and references."""
    parsed = crawl.parse_source(
        gzip.decompress((FIXTURES / f"{code}.html.gz").read_bytes()), code
    )
    check_equal(tuple(parsed), crawl.CSV_COLUMNS)
    # These four fields contain lists on the five archived source pages.
    bib_ids: list[str] = itemgetter("id_bib")(parsed)
    total = len(bib_ids)
    distinct = set(bib_ids)
    unique_count = len(distinct)
    if total != unique_count or unique_count != count:
        message = (
            f"Expected {count} distinct references, got {total} IDs "
            f"({bib_ids!r}) and {unique_count} unique IDs ({distinct!r})"
        )
        raise AssertionError(message)
    species_list: list[str] = itemgetter("species_of_interest")(parsed)
    check(
        "Homo sapiens" in species_list,
        "Expected 'Homo sapiens' in species_of_interest",
        actual=species_list,
    )
    terms: list[str] = itemgetter("source_terms")(parsed)
    check(
        all("other Source Terms" not in value for value in terms),
        "Unexpected 'other Source Terms' in source_terms",
        actual=terms,
    )
    tissues: list[str] = itemgetter("tissues")(parsed)
    check(
        "References" not in tissues,
        "Unexpected 'References' in tissues",
        actual=tissues,
    )


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"<title>Home</title>", "12"),
        (page(code="13"), "12"),
        (page(name=""), "12"),
        (gzip.decompress((FIXTURES / "482.html.gz").read_bytes()), "482"),
    ],
    ids=["home", "wrong-code", "empty-name", "molecule"],
)
def test_remote_page_identity(content: bytes, code: str) -> None:
    """Verify remote page identity."""
    try:
        crawl.parse_source(content, code)
    except ValueError:
        return
    pytest.fail("DID NOT RAISE <class 'ValueError'>")


def test_missing_fields_nested_tables_and_encoding() -> None:
    """Verify missing fields nested tables and encoding."""
    parsed = crawl.parse_source(
        page(extra="<script>Tissues Pollen Inhalation</script>"), "12"
    )
    check_equal(
        parsed,
        {
            "name": "Test",
            "source_terms": None,
            "tissues": None,
            "routes_of_exposure": None,
            "species_of_interest": None,
            "id_bib": [],
        },
    )
    extra = (
        '<tr><td class="td_grigio">Links to Source Images</td><td>'
        '<a href="https://example.com">image</a>'
        '<tr><td class="td_grigio">Sources</td><td>Plants, Trees</td></tr>'
        '<tr><td class="td_grigio">Tissues</td><td>'
        '<a href="search_step2.php">Pollen</a></td></tr>'
        '<tr><td class="td_grigio">Routes of Exposure</td>'
        "<td>Inhalation</td></tr>"
        '<tr><td class="td_grigio">References</td><td>'
        '<a href="bibliography.php?id_bib=42">ref</a></td></tr>'
        '<a class="animale" href="search_step2.php">Homo sapiens</a>'
        '<a class="animale" href="search_step2.php">Homo sapiens</a>'
    )
    parsed = crawl.parse_source(
        page(name="çé", encoding="iso-8859-1", extra=extra), "12"
    )
    check_equal(
        parsed,
        {
            "name": "çé",
            "source_terms": ["Plants", "Trees"],
            "tissues": ["Pollen"],
            "routes_of_exposure": ["Inhalation"],
            "species_of_interest": ["Homo sapiens"],
            "id_bib": ["42"],
        },
    )
    check_equal(crawl.parse_source(page(name="植物"), "12")["name"], "植物")


def test_bibliography_ids_are_scoped_and_deduplicated() -> None:
    """Verify bibliography ids are scoped and deduplicated."""
    refs = """<tr><td class="td_grigio">References</td><td>
    <a href="javascript:centra('https://www.allergome.org/script/\
bibliography.php?id_bib=42', '750')">one</a>
    <a href="bibliography.php?id_bib=42">duplicate</a>
    <a href="bibliography.php?id_bib=7&amp;lang=en">two</a>
    <a href="/script/bibliography.php?id_bib=8">three</a>
    <a href="bibliography.php?id_bib=123bad">bad</a>
    <a href="bibliography.php">missing</a>
    <a href="bibliography.php?id_bib=1&amp;id_bib=2">ambiguous</a>
    <a href="dettaglio_references.php?id_molecule=12">listing</a>
    <a href="https://example.com/bibliography.php?id_bib=99">external</a>
    <a href="//example.com/script/bibliography.php?id_bib=102">external</a>
    <a href="notbibliography.php?id_bib=104">wrong filename</a>
    <a href="/elsewhere/bibliography.php?id_bib=105">wrong path</a></td></tr>
    <a href="bibliography.php?id_bib=100">outside references</a>"""
    check_equal(
        crawl.parse_source(page(extra=refs), "12")["id_bib"],
        [
            "42",
            "7",
            "8",
        ],
    )


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail every attempted network connection immediately."""
    message = "The acceptance tests must not use live network access"
    deny = Mock(side_effect=pytest.fail.Exception(message))

    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, deny)
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(species, "name_backbone", deny)
    monkeypatch.setattr(species, "name_usage", deny)
    monkeypatch.setattr(requests.sessions.Session, "request", deny)


@pytest.fixture(name="normalizer")
def offline_normalizer(monkeypatch: pytest.MonkeyPatch) -> Normalizer:
    """Fail if module import writes a file or calls the GBIF API."""
    builtin_open = builtins.open
    path_open = Path.open
    descriptor_open = os.open

    def text_access(path: object, mode: str = "r") -> tuple[object, str]:
        check(not any(flag in mode for flag in "wax+"), "Import wrote a file")
        return path, mode

    def file_access(file: object, mode: str = "r") -> tuple[object, str]:
        return text_access(file, mode)

    def os_access(path: object, flags: int) -> tuple[object, int]:
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            message = (
                f"Write flags {flags} intersect mask "
                f"(os.O_WRONLY={os.O_WRONLY} | os.O_RDWR={os.O_RDWR} | "
                f"os.O_CREAT={os.O_CREAT} | os.O_TRUNC={os.O_TRUNC})"
            )
            raise AssertionError(message)
        return path, flags

    def monitored(path_key: str, access_key: str) -> Mock:
        calls = Mock()

        def open_checked() -> object:
            args, kwargs = calls.call_args
            options = dict(kwargs)
            # Bind the guarded fields before forwarding options.
            head = (
                {path_key: options.pop(path_key)}
                if path_key in options
                else {}
            )
            if access_key in options:
                head[access_key] = options.pop(access_key)
            if access_key == "flags":
                path, flags = os_access(*args[:2], **head)
                return descriptor_open(*(path, flags, *args[2:]), **options)
            if path_key == "file":
                file, mode = file_access(*args[:2], **head)
                return builtin_open(*(file, mode, *args[2:]), **options)
            path, mode = text_access(*args[:2], **head)
            return path_open(*(path, mode, *args[2:]), **options)

        respond_on_call(calls, open_checked)
        return calls

    spec = importlib.util.spec_from_file_location("offline_normalizer", SOURCE)
    if spec is None or spec.loader is None:
        pytest.fail(f"Cannot load the pipeline module from {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as guard:
        guard.setattr(
            builtins,
            "open",
            monitored("file", "mode"),
        )
        guard.setattr(
            Path,
            "open",
            path_method(monitored("path", "mode")),
        )
        guard.setattr(os, "open", monitored("path", "flags"))
        spec.loader.exec_module(module)
    sleeps: list[float] = []
    monkeypatch.setattr(module.fetch_name.retry, "sleep", sleeps.append)
    return module, sleeps


def record(terms: Sequence[object], name: str = "0007") -> InputRow:
    """Build a source record with the original multilingual fields."""
    return {
        "name": name,
        "source_terms": terms,
        "tissues": ["Pollen", "叶", "Pollen"],
        "routes_of_exposure": ["Inhalation", "Contact"],
        "species_of_interest": ["Homo sapiens", "Canis familiaris"],
        "id_bib": ["00042", 17, "é", "00042"],
    }


def reply(
    rank: str = "SPECIES",
    status: str = "ACCEPTED",
    name: str = "Betula pendula",
) -> dict[str, object]:
    """Build a deterministic GBIF match response."""
    return {
        "usage": {"canonicalName": name, "rank": rank, "status": status},
        "classification": [
            {"rank": "PHYLUM", "name": "Tracheophyta"},
            {"rank": "KINGDOM", "name": "Plantae"},
        ],
        "diagnostics": {"matchType": "EXACT", "confidence": 99},
    }


def match(
    term: object,
    query: str | None = None,
    name: str = "Betula pendula",
    rank: str = "SPECIES",
    *,
    status: str = "ACCEPTED",
    classification: list[dict[str, str | None]] | None = None,
) -> dict[str, object]:
    """Build the normalized match expected for a source term."""
    return {
        "source_term": term,
        "query_name": term if query is None else query,
        "scientific_name": name,
        "rank": rank,
        "match_type": "EXACT",
        "status": status,
        "classification": classification
        if classification is not None
        else [
            {"rank": "PHYLUM", "name": "Tracheophyta"},
            {"rank": "KINGDOM", "name": "Plantae"},
            {"rank": rank, "name": name},
        ],
    }


def read_output(path: Path) -> list[dict[str, object]]:
    """Read JSON lines and verify the exact UTF-8 wire format."""
    data = path.read_bytes()
    check(
        not data.startswith(b"\xef\xbb\xbf"),
        "Unexpected UTF-8 byte-order mark",
        actual=(path, data),
    )
    check(b"\r" not in data, "Unexpected carriage return", actual=(path, data))
    check(
        not data or data.endswith(b"\n"),
        "Missing final line feed",
        actual=(path, data),
    )
    rows = [json.loads(line) for line in data.splitlines()]
    check_equal(
        data,
        b"".join(
            (
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            ).encode()
            for row in rows
        ),
    )
    return rows


def test_unicode_query_with_gbk_terminal(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unicode query with gbk terminal."""
    module, input_path, output_path, _ = case
    term = "Curaçao Aloe"
    row = record([term])
    original = write_input(input_path, [row])
    api = Mock(return_value=reply(name="Aloe vera"))
    monkeypatch.setattr(species, "name_backbone", api)

    with (
        io.TextIOWrapper(
            io.BytesIO(), encoding="gbk", errors="strict"
        ) as terminal,
        redirect_stdout(terminal),
    ):
        module.run()

    check_equal(api.call_args.kwargs["scientificName"], term)
    check_equal(input_path.read_bytes(), original)
    check_equal(
        read_output(output_path),
        [{**row, "gbif_matches": [match(term, name="Aloe vera")]}],
    )


def test_fetch_returns_raw_reply_and_uses_required_request(
    normalizer: Normalizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fetch returns raw reply and uses required request."""
    module, sleeps = normalizer
    response = reply()
    response["unmodeled_field"] = ["keep", {"raw": True}]
    api = Mock(return_value=response)
    monkeypatch.setattr(species, "name_backbone", api)

    check_identity(module.fetch_name(" Betula sp. "), response)
    api.assert_called_once_with(
        scientificName=" Betula sp. ",
        kingdom="Plantae",
        strict=True,
        checklistKey="7ddf754f-d193-4cc9-b351-99906754a03b",
        timeout=(15, 45),
    )
    check_equal(sleeps, [])


@pytest.mark.parametrize("rank", RANKS)
@pytest.mark.parametrize("status", ["ACCEPTED", "SYNONYM"])
def test_all_allowed_final_ranks(
    case: Case, monkeypatch: pytest.MonkeyPatch, rank: str, status: str
) -> None:
    """Verify all allowed final ranks."""
    module, input_path, output_path, sleeps = case
    rows = [record(["old name"])]
    original = write_input(input_path, rows)
    response = reply(rank="FORM", status=status, name="Original usage")
    response["acceptedUsage"] = {
        "canonicalName": "Final accepted name",
        "rank": rank,
        "status": "ACCEPTED",
    }
    api = Mock(return_value=response)
    monkeypatch.setattr(species, "name_backbone", api)

    check_identity(module.run(), None)
    check_equal(
        read_output(output_path),
        [
            {
                **rows[0],
                "gbif_matches": [
                    match(
                        "old name",
                        name="Final accepted name",
                        rank=rank,
                        status=status,
                    )
                ],
            }
        ],
    )
    check_equal(input_path.read_bytes(), original)
    check_equal(sleeps, [])
    api.assert_called_once()


@pytest.mark.parametrize("accepted", ["absent", None, {}])
@pytest.mark.parametrize("status", ["ACCEPTED", "SYNONYM"])
def test_missing_accepted_usage_depends_on_original_status(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
    accepted: str | dict[str, object] | None,
    status: str,
) -> None:
    """Verify missing accepted usage depends on original status."""
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["query"])])
    response = reply(status=status)
    if accepted != "absent":
        response["acceptedUsage"] = accepted
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    expected = [match("query")] if status == "ACCEPTED" else []
    check_equal(gbif_matches(read_output(output_path)[0]), expected)


@pytest.mark.parametrize(
    "change",
    [
        {"diagnostics": {"matchType": "FUZZY", "confidence": 100}},
        {"diagnostics": {"matchType": "HIGHERRANK"}},
        {"diagnostics": {"matchType": "NONE"}},
        {"diagnostics": {}},
        {
            "usage": {
                "status": "DOUBTFUL",
                "canonicalName": "A",
                "rank": "SPECIES",
            }
        },
        {
            "usage": {
                "status": "MISAPPLIED",
                "canonicalName": "A",
                "rank": "SPECIES",
            }
        },
        {"classification": [{"rank": "KINGDOM", "name": "Animalia"}]},
        {"classification": [{"rank": "PHYLUM", "name": "Plantae"}]},
        {"classification": []},
        {"acceptedUsage": {"canonicalName": "A", "rank": "ORDER"}},
        {"acceptedUsage": {"canonicalName": "A", "rank": "FORM"}},
        {"acceptedUsage": {"canonicalName": "A", "rank": "KINGDOM"}},
        {"acceptedUsage": {"canonicalName": "A"}},
        {"acceptedUsage": {"canonicalName": "", "rank": "SPECIES"}},
        {"acceptedUsage": {"canonicalName": None, "rank": "SPECIES"}},
        {"acceptedUsage": {"rank": "SPECIES"}},
    ],
)
def test_excluded_replies_are_normal_results(
    case: Case, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]
) -> None:
    """Verify excluded replies are normal results."""
    module, input_path, output_path, sleeps = case
    rows = [record(["excluded"])]
    write_input(input_path, rows)
    response = reply()
    response.update(change)
    response["alternatives"] = [reply()]
    api = Mock(return_value=response)
    monkeypatch.setattr(species, "name_backbone", api)

    check_identity(module.run(), None)

    check_equal(read_output(output_path), [{**rows[0], "gbif_matches": []}])
    api.assert_called_once()
    check_equal(sleeps, [])


def test_slashes_punctuation_repeats_and_original_json(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify slashes punctuation repeats and original json."""
    module, input_path, output_path, sleeps = case
    terms = [
        "  Betula pendula / white birch  ",
        "Betula pendula",
        "Betula pendula",
        "A-b",
        "B. alba",
        "O'brien plant",
        "A x B",
        "A X B",
        "A \N{MULTIPLICATION SIGN} B",
        "label / 未定属",
        "Line\nname",
    ]
    queries = [
        "Betula pendula",
        "white birch",
        "Betula pendula",
        "Betula pendula",
        "A-b",
        "B. alba",
        "O'brien plant",
        "A x B",
        "A X B",
        "A \N{MULTIPLICATION SIGN} B",
        "label",
        "未定属",
        "Line\nname",
    ]
    rows = [record(terms, name="0012 来源"), record([], name="NA")]
    original = write_input(input_path, rows)
    api = Mock(return_value=reply())
    monkeypatch.setattr(species, "name_backbone", api)

    module.run()

    check_equal(
        [call.kwargs["scientificName"] for call in api.call_args_list], queries
    )
    expected = [
        match(terms[0], queries[0]),
        match(terms[0], queries[1]),
        *[match(term) for term in terms[1:9]],
        match(terms[9], "label"),
        match(terms[9], "未定属"),
        match(terms[10]),
    ]
    check_equal(
        read_output(output_path),
        [
            {**rows[0], "gbif_matches": expected},
            {**rows[1], "gbif_matches": []},
        ],
    )
    check_equal(input_path.read_bytes(), original)
    check_equal(
        {path.name for path in input_path.parent.iterdir()},
        {
            "input.csv",
            "output.jsonl",
            "grouped.jsonl",
            "raw",
            "checkpoint.csv",
        },
    )
    check_equal(sleeps, [])


def test_retry_recovers_with_exponential_waits(
    normalizer: Normalizer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify retry recovers with exponential waits."""
    module, sleeps = normalizer
    response = reply()
    api = Mock(
        side_effect=[OSError("failure one"), OSError("failure two"), response]
    )
    monkeypatch.setattr(species, "name_backbone", api)

    check_identity(module.fetch_name("query"), response)

    check_equal(api.call_count, 3)
    check_equal(sleeps, [30, 60])
    output = capsys.readouterr().out
    check(output.strip(), "Expected nonblank retry output", actual=output)


def test_completed_row_is_flushed_before_next_request(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify completed row is flushed before next request."""
    module, input_path, output_path, _ = case
    rows = [record(["first"]), record(["next"])]
    write_input(input_path, rows)

    def api(options: dict[str, object]) -> dict[str, object]:
        if options["scientificName"] == "next":
            check_equal(
                read_output(output_path),
                [{**rows[0], "gbif_matches": [match("first")]}],
            )
            raise KeyboardInterrupt
        return reply()

    monkeypatch.setattr(species, "name_backbone", keyword_mock(api))
    with pytest.raises(KeyboardInterrupt):
        module.run()

    check_equal(
        read_output(output_path),
        [{**rows[0], "gbif_matches": [match("first")]}],
    )


@pytest.mark.parametrize(
    "tail", [b'{"name":"\xe4\xb8', b'{"gbif_matches":[]}']
)
@pytest.mark.parametrize("has_prefix", [False, True])
def test_truncate_only_unterminated_tail(
    case: Case, monkeypatch: pytest.MonkeyPatch, tail: bytes, has_prefix: bool
) -> None:
    """Verify truncate only unterminated tail."""
    module, input_path, output_path, _ = case
    rows = [record(["first"]), record(["second"])]
    original = write_input(input_path, rows)
    prefix = (
        (
            json.dumps(
                {**rows[0], "gbif_matches": []},
                ensure_ascii=False,
                indent=None,
            )
            + "\n"
        ).encode()
        if has_prefix
        else b""
    )
    output_path.write_bytes(prefix + tail)
    calls: list[object] = []

    def api(options: dict[str, object]) -> dict[str, object]:
        if not calls:
            check_equal(output_path.read_bytes(), prefix)
        calls.append(options["scientificName"])
        return reply()

    monkeypatch.setattr(species, "name_backbone", keyword_mock(api))

    check_identity(module.run(), None)

    check_equal(calls, ["second"] if has_prefix else ["first", "second"])
    data = output_path.read_bytes()
    check(
        data.startswith(prefix),
        f"Expected initial bytes {prefix!r}",
        actual=data,
    )
    appended = output_path.read_bytes()[len(prefix) :]
    expected = rows[1:] if has_prefix else rows
    check_equal(
        [json.loads(line) for line in appended.splitlines()],
        [
            {**row, "gbif_matches": [match(row["source_terms"][0])]}
            for row in expected
        ],
    )
    check_equal(input_path.read_bytes(), original)


@pytest.mark.parametrize("tail", [b"", b'{"broken":"\xe4'])
def test_complete_checkpoint_makes_no_requests(
    case: Case, monkeypatch: pytest.MonkeyPatch, tail: bytes
) -> None:
    """Verify complete checkpoint makes no requests."""
    module, input_path, output_path, sleeps = case
    rows = [record(["first"]), record(["second"])]
    original = write_input(input_path, rows)
    prefix = b"".join(
        (
            json.dumps({**row, "gbif_matches": []}, ensure_ascii=False) + "\n"
        ).encode()
        for row in rows
    )
    output_path.write_bytes(prefix + tail)
    api = Mock(
        side_effect=AssertionError(
            "A complete checkpoint must make no request"
        )
    )
    monkeypatch.setattr(species, "name_backbone", api)

    check_identity(module.run(), None)
    check_identity(module.run(), None)

    check_equal(output_path.read_bytes(), prefix)
    check_equal(input_path.read_bytes(), original)
    api.assert_not_called()
    check_equal(sleeps, [])


def test_new_run_is_complete_on_second_call(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify new run is complete on second call."""
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["same", "same"])])
    api = Mock(return_value=reply())
    monkeypatch.setattr(species, "name_backbone", api)
    check_identity(module.run(), None)
    check_equal(api.call_count, 2)
    complete = output_path.read_bytes()
    api.reset_mock()

    check_identity(module.run(), None)

    check_equal(output_path.read_bytes(), complete)
    api.assert_not_called()


def lineage(
    nodes: Sequence[tuple[str, str | None]],
) -> list[dict[str, str | None]]:
    """Build ordered classification nodes from ranks and names."""
    return [{"rank": rank, "name": name} for rank, name in nodes]


def write_normalized(
    path: Path, rows: Sequence[dict[str, object] | InputRow]
) -> None:
    """Write a compact UTF-8 normalization checkpoint."""
    for index, row in enumerate(rows):
        row.setdefault("code", str(index))
    path.write_bytes(
        b"".join(
            (
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            ).encode()
            for row in rows
        )
    )


def test_synonym_keeps_accepted_lineage_and_intermediate_ranks(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify synonym keeps accepted lineage and intermediate ranks."""
    module, input_path, output_path, _ = case
    row = record(["Bromus arundinaceus"])
    write_input(input_path, [row])
    response = reply(status="SYNONYM", name="Bromus arundinaceus")
    response["acceptedUsage"] = {
        "canonicalName": "Lolium arundinaceum",
        "rank": "SPECIES",
    }
    response["classification"] = lineage(
        [
            ("KINGDOM", "Plantae"),
            ("ORDER", "Poales"),
            ("FAMILY", "Poaceae"),
            ("SUBFAMILY", "Pooideae"),
            ("TRIBE", "Poeae"),
            ("GENUS", "Lolium"),
            ("SECTION", "Schedonorus"),
            ("SPECIES", "Outdated leaf"),
        ]
    )
    classification_entries(response)[2]["key"] = "not retained"
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    expected = lineage(
        [
            ("FAMILY", "Poaceae"),
            ("SUBFAMILY", "Pooideae"),
            ("TRIBE", "Poeae"),
            ("GENUS", "Lolium"),
            ("SECTION", "Schedonorus"),
            ("SPECIES", "Lolium arundinaceum"),
        ]
    )
    matched = gbif_matches(read_output(output_path)[0])[0]
    check_equal(
        matched,
        match(
            "Bromus arundinaceus",
            name="Lolium arundinaceum",
            status="SYNONYM",
            classification=expected,
        ),
    )
    grouped = read_output(module.GROUPED_PATH)
    check_equal(
        [(g["family"], g["genus"], g["species"]) for g in grouped],
        [("Poaceae", "Lolium", "Lolium arundinaceum")],
    )
    check_equal(source_entries(grouped[0])[0]["group_matches"], [matched])


def test_missing_family_retains_available_classification(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing family retains available classification."""
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["birch"])])
    response = reply()
    response["classification"] = lineage(
        [
            ("KINGDOM", "Plantae"),
            ("ORDER", "Fagales"),
            ("GENUS", "Betula"),
        ]
    )
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    check_equal(
        gbif_matches(read_output(output_path)[0])[0]["classification"],
        [
            *classification_entries(response),
            {"rank": "SPECIES", "name": "Betula pendula"},
        ],
    )
    group = read_output(module.GROUPED_PATH)[0]
    check_equal(
        (group["family"], group["genus"], group["species"]),
        (
            "OTHER",
            "Betula",
            "Betula pendula",
        ),
    )


def test_accepted_leaf_replaces_stale_leaf_and_descendants(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify accepted leaf replaces stale leaf and descendants."""
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["accepted genus"])])
    response = reply(rank="GENUS", name="Betula")
    response["classification"] = lineage(
        [
            ("KINGDOM", "Plantae"),
            ("FAMILY", "Betulaceae"),
            ("GENUS", "Old genus"),
            ("SPECIES", "Old genus species"),
        ]
    )
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    check_equal(
        gbif_matches(read_output(output_path)[0])[0]["classification"],
        lineage(
            [
                ("FAMILY", "Betulaceae"),
                ("GENUS", "Betula"),
            ]
        ),
    )
    group = read_output(module.GROUPED_PATH)[0]
    check_equal(
        (group["family"], group["genus"], group["species"]),
        (
            "Betulaceae",
            "Betula",
            "OTHER",
        ),
    )


@pytest.mark.parametrize(
    "scenario",
    [
        (
            "GENUS",
            "Betula",
            [("FAMILY", "Betulaceae"), ("SPECIES", "Betula pendula")],
            [("FAMILY", "Betulaceae")],
            ("Betulaceae", "Betula", "OTHER"),
        ),
        (
            "GENUS",
            "Acacia",
            [
                ("FAMILY", "Fabaceae"),
                ("TRIBE", "Acacieae"),
                ("SUPERGENUS", "Middle supergenus"),
                ("SECTION_BOTANY", "Juliflorae"),
            ],
            [
                ("FAMILY", "Fabaceae"),
                ("TRIBE", "Acacieae"),
                ("SUPERGENUS", "Middle supergenus"),
            ],
            ("Fabaceae", "Acacia", "OTHER"),
        ),
        (
            "FAMILY",
            "Betulaceae",
            [("GENUS", "Betula")],
            [("KINGDOM", "Plantae")],
            ("Betulaceae", "OTHER", "OTHER"),
        ),
        (
            "GENUS",
            "Betula",
            [
                ("FAMILY", "Betulaceae"),
                ("SUBFAMILY", "Betuloideae"),
                ("TRIBE", "Betuleae"),
                ("SUBTRIBE", "Middle ancestor"),
                ("SECTION", "Invalid descendant"),
                ("SPECIES", "Betula pendula"),
            ],
            [
                ("FAMILY", "Betulaceae"),
                ("SUBFAMILY", "Betuloideae"),
                ("TRIBE", "Betuleae"),
                ("SUBTRIBE", "Middle ancestor"),
            ],
            ("Betulaceae", "Betula", "OTHER"),
        ),
        (
            "SUBSPECIES",
            "Betula pendula mandshurica",
            [
                ("GENUS", "Betula"),
                ("SUBGENUS", "Middle subgenus"),
                ("SECTION_BOTANY", "Middle botanical section"),
                ("SUBSECTION_BOTANY", "Middle botanical subsection"),
                ("SERIES", "Middle series"),
                ("SUBSERIES", "Middle subseries"),
                ("SPECIES", "Betula pendula"),
                ("VARIETY", "Invalid descendant"),
            ],
            [
                ("KINGDOM", "Plantae"),
                ("GENUS", "Betula"),
                ("SUBGENUS", "Middle subgenus"),
                ("SECTION_BOTANY", "Middle botanical section"),
                ("SUBSECTION_BOTANY", "Middle botanical subsection"),
                ("SERIES", "Middle series"),
                ("SUBSERIES", "Middle subseries"),
                ("SPECIES", "Betula pendula"),
            ],
            ("OTHER", "Betula", "Betula pendula"),
        ),
    ],
)
def test_sparse_classification_stops_before_descendants(
    case: Case, monkeypatch: pytest.MonkeyPatch, scenario: Scenario
) -> None:
    """Verify sparse classification stops before descendants."""
    rank, name, returned, ancestors, target = scenario
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["query"])])
    response = reply(rank=rank, name=name)
    response["classification"] = lineage([("KINGDOM", "Plantae"), *returned])
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    matched = gbif_matches(read_output(output_path)[0])[0]
    check_equal(matched["classification"], lineage([*ancestors, (rank, name)]))
    group = read_output(module.GROUPED_PATH)[0]
    check_equal((group["family"], group["genus"], group["species"]), target)
    check_equal(source_entries(group)[0]["group_matches"], [matched])


@pytest.mark.parametrize(
    ("rank", "name", "target"),
    [
        ("GENUS", "Betula", ("Betulaceae", "Betula", "OTHER")),
        ("FAMILY", "Betulaceae", ("Betulaceae", "OTHER", "OTHER")),
    ],
)
def test_grouping_ignores_descendants_in_saved_matches(
    case: Case, rank: str, name: str, target: Target
) -> None:
    """Verify grouping ignores descendants in saved matches."""
    module, _, output_path, _ = case
    matched = match(
        "query",
        name=name,
        rank=rank,
        classification=lineage(
            [
                ("FAMILY", "Betulaceae"),
                ("GENUS", "Betula"),
                ("SPECIES", "Betula pendula"),
            ]
        ),
    )
    write_normalized(
        output_path, [{**record(["query"]), "gbif_matches": [matched]}]
    )

    module.group_sources()

    group = read_output(module.GROUPED_PATH)[0]
    check_equal((group["family"], group["genus"], group["species"]), target)
    entry = source_entries(group)[0]
    check_equal(entry["gbif_matches"], [matched])
    check_identity(entry["multiple_species"], False)
    check_identity(entry["multiple_genera"], False)


@pytest.mark.parametrize(
    ("rank", "name", "parents", "expected"),
    [
        (
            "SPECIES",
            "Known species",
            [("FAMILY", "Known family")],
            ("Known family", "OTHER", "Known species"),
        ),
        ("SPECIES", "Known species", [], ("OTHER", "OTHER", "Known species")),
        (
            "SUBSPECIES",
            "Unrelated leaf words",
            [("FAMILY", "F"), ("GENUS", "G"), ("SPECIES", "True parent")],
            ("F", "G", "True parent"),
        ),
        (
            "VARIETY",
            "Unrelated variety words",
            [("GENUS", "G"), ("SPECIES", "True parent")],
            ("OTHER", "G", "True parent"),
        ),
        (
            "SUBSPECIES",
            "Do not split this",
            [("FAMILY", "F"), ("GENUS", "G")],
            ("F", "G", "OTHER"),
        ),
        (
            "VARIETY",
            "Do not split this",
            [("FAMILY", "F")],
            ("F", "OTHER", "OTHER"),
        ),
        ("SUBSPECIES", "Do not split this", [], ("OTHER", "OTHER", "OTHER")),
        ("GENUS", "G", [("FAMILY", "F")], ("F", "G", "OTHER")),
        ("GENUS", "G", [], ("OTHER", "G", "OTHER")),
        (
            "SUBGENUS",
            "Subgenus",
            [("FAMILY", "F"), ("GENUS", "G")],
            ("F", "G", "OTHER"),
        ),
        ("SUBGENUS", "Subgenus", [("FAMILY", "F")], ("F", "OTHER", "OTHER")),
        ("FAMILY", "F", [], ("F", "OTHER", "OTHER")),
        ("SUBFAMILY", "Subfamily", [("FAMILY", "F")], ("F", "OTHER", "OTHER")),
        ("SUBFAMILY", "Subfamily", [], ("OTHER", "OTHER", "OTHER")),
        (
            "VARIETY",
            "Leaf",
            [("GENUS", None), ("SPECIES", "")],
            ("OTHER", "OTHER", "OTHER"),
        ),
    ],
)
def test_grouping_uses_only_resolved_parents(
    case: Case,
    rank: str,
    name: str,
    parents: list[tuple[str, str | None]],
    *,
    expected: Target,
) -> None:
    """Verify grouping uses only resolved parents."""
    module, _, output_path, _ = case
    matched = match(
        "query", name=name, rank=rank, classification=lineage([*parents])
    )
    row = {**record(["query"]), "gbif_matches": [matched]}
    write_normalized(output_path, [row])
    original = output_path.read_bytes()

    check_identity(module.group_sources(), None)

    group = read_output(module.GROUPED_PATH)[0]
    check_equal((group["family"], group["genus"], group["species"]), expected)
    check_equal(
        source_entries(group),
        [
            {
                **row,
                "group_matches": [matched],
                "multiple_species": False,
                "multiple_genera": False,
            }
        ],
    )
    check_equal(output_path.read_bytes(), original)


def test_species_merge_keeps_aliases_infraspecific_names_and_source_identity(
    case: Case,
) -> None:
    """Group aliases and infraspecific names for each source."""
    module, _, output_path, _ = case
    parents = lineage([("FAMILY", "Salicaceae"), ("GENUS", "Populus")])
    species_match = match(
        "Populus deltoides",
        name="Populus deltoides",
        classification=parents,
    )
    alias_match = match(
        "Populus monilifera",
        name="Populus deltoides monilifera",
        rank="SUBSPECIES",
        status="SYNONYM",
        classification=[
            *parents,
            {"rank": "SPECIES", "name": "Populus deltoides"},
        ],
    )
    variety_match = match(
        "variety",
        name="Populus deltoides variety",
        rank="VARIETY",
        classification=[
            *parents,
            {"rank": "SPECIES", "name": "Populus deltoides"},
        ],
    )
    rows = [
        {
            **record(["Populus deltoides"], "same name"),
            "gbif_matches": [species_match],
        },
        {
            **record(["Populus monilifera", "variety"], "same name"),
            "gbif_matches": [alias_match, alias_match, variety_match],
        },
    ]
    rows.append(rows[0])
    write_normalized(output_path, rows)

    module.group_sources()

    groups = read_output(module.GROUPED_PATH)
    check_count(groups, 1)
    group = groups[0]
    check_equal(
        (group["family"], group["genus"], group["species"]),
        (
            "Salicaceae",
            "Populus",
            "Populus deltoides",
        ),
    )
    check_count(source_entries(group), 2)
    check_equal(
        [s["group_matches"] for s in source_entries(group)],
        [
            [species_match],
            [alias_match, alias_match, variety_match],
        ],
    )
    for entry, original in zip(source_entries(group), rows[:2], strict=False):
        check_equal({field: entry[field] for field in original}, original)
        check_identity(entry["multiple_species"], False)
        check_identity(entry["multiple_genera"], False)
    first_output = module.GROUPED_PATH.read_bytes()
    module.group_sources()
    check_equal(module.GROUPED_PATH.read_bytes(), first_output)


def test_source_best_level_keeps_all_species_and_flags_all_genera(
    case: Case,
) -> None:
    """Group all best-rank species and flag multiple genera."""
    module, _, output_path, _ = case
    matches = [
        match(
            "family", name="Amaranthaceae", rank="FAMILY", classification=[]
        ),
        match(
            "unrelated genus",
            name="Amaryllis",
            rank="GENUS",
            classification=[],
        ),
        match(
            "first",
            name="Atriplex littoralis",
            classification=lineage(
                [("FAMILY", "Amaranthaceae"), ("GENUS", "Atriplex")]
            ),
        ),
        match(
            "second",
            name="Atriplex patula",
            classification=lineage(
                [("FAMILY", "Amaranthaceae"), ("GENUS", "Atriplex")]
            ),
        ),
        match(
            "third",
            name="Lolium perenne",
            classification=lineage(
                [("FAMILY", "Poaceae"), ("GENUS", "Lolium")]
            ),
        ),
    ]
    row = {
        **record([m["source_term"] for m in matches]),
        "gbif_matches": matches,
    }
    write_normalized(output_path, [row])

    module.group_sources()

    groups = read_output(module.GROUPED_PATH)
    check_equal(
        [(g["family"], g["genus"], g["species"]) for g in groups],
        [
            ("Amaranthaceae", "Atriplex", "Atriplex littoralis"),
            ("Amaranthaceae", "Atriplex", "Atriplex patula"),
            ("Poaceae", "Lolium", "Lolium perenne"),
        ],
    )
    for group, supporting in zip(groups, matches[2:], strict=False):
        check_equal(
            source_entries(group),
            [
                {
                    **row,
                    "group_matches": [supporting],
                    "multiple_species": True,
                    "multiple_genera": True,
                }
            ],
        )


def test_ignored_genus_match_still_sets_review_flag(case: Case) -> None:
    """Verify ignored genus match still sets review flag."""
    module, _, output_path, _ = case
    matches = [
        match("species", classification=lineage([("GENUS", "Betula")])),
        match(
            "unrelated genus",
            name="Amaryllis",
            rank="GENUS",
            classification=[],
        ),
    ]
    write_normalized(output_path, [{**record([]), "gbif_matches": matches}])

    module.group_sources()

    groups = read_output(module.GROUPED_PATH)
    check_count(groups, 1)
    entry = source_entries(groups[0])[0]
    check_equal(entry["group_matches"], [matches[0]])
    check_identity(entry["multiple_species"], False)
    check_identity(entry["multiple_genera"], True)


@pytest.mark.parametrize("rank", ["GENUS", "FAMILY"])
def test_all_targets_at_best_level_are_kept(case: Case, rank: str) -> None:
    """Verify all targets at best level are kept."""
    module, _, output_path, _ = case
    matches = [
        match("first", name="First", rank=rank, classification=[]),
        match("second", name="Second", rank=rank, classification=[]),
        match("first alias", name="First", rank=rank, classification=[]),
    ]
    if rank == "GENUS":
        matches.append(
            match("family", name="Lower", rank="FAMILY", classification=[])
        )
    write_normalized(output_path, [{**record([]), "gbif_matches": matches}])

    module.group_sources()

    groups = read_output(module.GROUPED_PATH)
    check_count(groups, 2)
    check_equal([group[rank.lower()] for group in groups], ["First", "Second"])
    check_equal(
        [source_entries(group)[0]["group_matches"] for group in groups],
        [
            [matches[0], matches[2]],
            [matches[1]],
        ],
    )


def test_empty_input_replaces_stale_grouped_output(case: Case) -> None:
    """Verify empty input replaces stale grouped output."""
    module, input_path, output_path, _ = case
    write_input(input_path, [])
    module.GROUPED_PATH.write_bytes(b"stale output")

    module.run()

    check_equal(output_path.read_bytes(), b"")
    check_equal(module.GROUPED_PATH.read_bytes(), b"")


def test_other_groups_keep_unknown_sources_separate_from_known_species(
    case: Case,
) -> None:
    """Keep unknown sources separate from known species."""
    module, _, output_path, _ = case
    rows = []
    candidates = [
        match(
            "known",
            classification=lineage(
                [("FAMILY", "Betulaceae"), ("GENUS", "Betula")]
            ),
        ),
        match(
            "genus",
            name="Betula",
            rank="GENUS",
            classification=lineage([("FAMILY", "Betulaceae")]),
        ),
        match("family", name="Betulaceae", rank="FAMILY", classification=[]),
        match(
            "other family", name="Fagaceae", rank="FAMILY", classification=[]
        ),
        None,
        None,
    ]
    for i, candidate in enumerate(candidates):
        rows.append(
            {
                **record([], str(i)),
                "gbif_matches": [candidate] if candidate else [],
            }
        )
    write_normalized(output_path, rows)

    module.group_sources()

    groups = read_output(module.GROUPED_PATH)
    check_equal(
        [(g["family"], g["genus"], g["species"]) for g in groups],
        [
            ("Betulaceae", "Betula", "Betula pendula"),
            ("Betulaceae", "Betula", "OTHER"),
            ("Betulaceae", "OTHER", "OTHER"),
            ("Fagaceae", "OTHER", "OTHER"),
            ("OTHER", "OTHER", "OTHER"),
        ],
    )
    check_equal(
        [[s["name"] for s in source_entries(g)] for g in groups],
        [
            ["0"],
            ["1"],
            ["2"],
            ["3"],
            ["4", "5"],
        ],
    )
    for source in source_entries(groups[-1]):
        check_equal(source["group_matches"], [])
        check(
            not source["multiple_species"] and not source["multiple_genera"],
            "Unknown sources should have neither review flag",
            actual=source,
        )


def test_complete_checkpoint_rebuilds_grouped_output(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify complete checkpoint rebuilds grouped output."""
    module, input_path, output_path, _ = case
    row = record(["birch"])
    write_input(input_path, [row])
    write_normalized(output_path, [{**row, "gbif_matches": [match("birch")]}])
    checkpoint = output_path.read_bytes()
    module.GROUPED_PATH.write_bytes(b"broken previous output")
    api = Mock(side_effect=AssertionError("No new request is allowed"))
    monkeypatch.setattr(species, "name_backbone", api)

    module.run()

    expected = module.GROUPED_PATH.read_bytes()
    check_equal(
        source_entries(read_output(module.GROUPED_PATH)[0])[0]["name"],
        row["name"],
    )
    module.GROUPED_PATH.unlink()
    module.run()
    check_equal(module.GROUPED_PATH.read_bytes(), expected)
    check_equal(output_path.read_bytes(), checkpoint)
    api.assert_not_called()


def observe_path_open(
    observe: Callable[[Path, str, IO[str] | IO[bytes]], IO[str] | IO[bytes]],
) -> Mock:
    """Observe a handle after forwarding its original open arguments."""
    original_open = Path.open
    calls = Mock()

    def open_path(path: Path) -> IO[str] | IO[bytes]:
        args, kwargs = calls.call_args
        options = dict(kwargs)
        options.pop("path", None)
        handle = original_open(path, *args[1:], **options)
        mode = args[1] if len(args) > 1 else options.get("mode", "r")
        return observe(path, mode, handle)

    def open_observed() -> IO[str] | IO[bytes]:
        args, kwargs = calls.call_args
        named = {"path": kwargs["path"]} if "path" in kwargs else {}
        return open_path(*args[:1], **named)

    respond_on_call(calls, open_observed)
    return path_method(calls)


def test_grouping_failure_resumes_from_closed_complete_checkpoint(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume grouping after the normalized-output handles close."""
    module, input_path, output_path, _ = case
    row = record(["birch"])
    write_input(input_path, [row])
    api = Mock(return_value=reply())
    monkeypatch.setattr(species, "name_backbone", api)
    handles: list[IO[str] | IO[bytes]] = []

    def track_open(
        path: Path, _mode: str, handle: IO[str] | IO[bytes]
    ) -> IO[str] | IO[bytes]:
        if path == output_path:
            handles.append(handle)
        return handle

    def failed_grouping() -> NoReturn:
        check(handles, "Expected at least one tracked handle", actual=handles)
        check(
            all(handle.closed for handle in handles),
            "Expected all tracked handles to be closed",
            actual=handles,
        )
        check_equal(
            read_output(output_path),
            [{**row, "gbif_matches": [match("birch")]}],
        )
        message = "grouped output unavailable"
        raise OSError(message)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", observe_path_open(track_open))
        guard.setattr(module, "group_sources", failed_grouping)
        with pytest.raises(OSError, match="grouped output unavailable"):
            module.run()

    api.assert_called_once()
    api.reset_mock()
    module.run()
    api.assert_not_called()
    check_count(read_output(module.GROUPED_PATH), 1)


def eligible_page(
    code: str,
    terms: str = "Betula pendula",
    tissues: str = "Pollen",
    routes: str = "Inhalation",
    *,
    human: str = "Homo sapiens",
) -> bytes:
    """Render a source page with adjustable inclusion criteria."""
    return page(
        code=code,
        extra=(
            f'<tr><td class="td_grigio">Sources</td><td>{terms}</td></tr>'
            f'<tr><td class="td_grigio">Tissues</td><td>{tissues}</td></tr>'
            '<tr><td class="td_grigio">Routes of Exposure</td>'
            f"<td>{routes}</td></tr>"
            f'<a class="animale">{human}</a>'
        ),
    )


def http_response(
    url: str,
    code: str,
    value: int | bytes | BaseException,
    monkeypatch: pytest.MonkeyPatch,
) -> requests.Response:
    """Build a response or propagate its simulated failure."""
    if isinstance(value, BaseException):
        raise value
    response = requests.Response()
    response.url = url
    response.status_code = value if isinstance(value, int) else 200
    content = value if isinstance(value, bytes) else eligible_page(code)
    monkeypatch.setattr(response, "raw", io.BytesIO(content))
    return response


@pytest.fixture(name="pipeline")
def offline_pipeline(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Serve fixed HTTP and GBIF results on a simulated clock."""
    module, input_path, *_ = case
    monkeypatch.setattr(module, "parse_source", crawl.parse_source)
    clock = [0.0]
    sleeps: list[float] = []
    calls: list[tuple[str, float, str | bytes | None]] = []
    responses: dict[str, list[int | bytes | BaseException]] = {}
    sessions: list[requests.Session] = []
    events: list[tuple[str, object]] = []
    make_session = requests.Session

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    def session_factory() -> requests.Session:
        session = make_session()
        sessions.append(session)

        get = Mock()

        def respond(url: str) -> requests.Response:
            kwargs = dict(get.call_args.kwargs)
            kwargs.pop("url", None)
            check_equal(
                kwargs, {"timeout": (15, 45), "allow_redirects": False}
            )
            code = "warmup" if "search_step1" in url else url.rsplit("=", 1)[1]
            calls.append((code, clock[0], session.headers.get("Referer")))
            events.append(("allergome", code))
            queue = responses.get(code, [])
            value = queue.pop(0) if queue else 200
            clock[0] += 1
            return http_response(url, code, value, monkeypatch)

        def next_response() -> requests.Response:
            args, options = get.call_args
            named = {"url": options["url"]} if "url" in options else {}
            return respond(*args, **named)

        respond_on_call(get, next_response)
        monkeypatch.setattr(session, "get", get)
        return session

    def set_codes(codes: list[str]) -> None:
        input_path.write_text(
            "Code\n" + "".join(f"{code}\n" for code in codes),
            encoding="utf-8-sig",
        )

    def next_match(options: dict[str, object]) -> dict[str, object]:
        events.append(("gbif", options["scientificName"]))
        return reply()

    monkeypatch.setattr(module.requests, "Session", session_factory)
    monkeypatch.setattr(
        module,
        "UserAgent",
        keyword_mock(lambda _options: SimpleNamespace(random="offline-UA")),
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", sleep)
    monkeypatch.setattr(module.random, "uniform", fixed_delay())
    monkeypatch.setattr(module.fetch.retry, "sleep", sleep)
    monkeypatch.setattr(module.fetch_name.retry, "sleep", sleep)
    monkeypatch.setattr(species, "name_backbone", keyword_mock(next_match))
    return SimpleNamespace(
        module=module,
        input=input_path,
        output=module.OUTPUT_PATH,
        clock=clock,
        sleeps=sleeps,
        calls=calls,
        responses=responses,
        sessions=sessions,
        events=events,
        set_codes=set_codes,
    )


def checkpoints(module: ModuleType) -> list[dict[str, str]]:
    """Read checkpoint rows in file order and verify the header."""
    with module.CHECKPOINT_PATH.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        check_equal(reader.fieldnames, ["Code", "status"])
        return list(reader)


def test_new_defaults_and_five_public_function_interface(
    normalizer: Normalizer,
) -> None:
    """Verify new defaults and five public function interface."""
    module, _ = normalizer
    check_equal(module.OUTPUT_DIR, Path("sync/step2_allergome_sources"))
    check_equal(
        module.INPUT_PATH, module.OUTPUT_DIR / "allergome_sources_v2.csv"
    )
    check_equal(module.OUTPUT_PATH, module.OUTPUT_DIR / "normalized.jsonl")
    check_equal(module.GROUPED_PATH, module.OUTPUT_DIR / "grouped.jsonl")
    check_equal(module.CHECKPOINT_PATH, module.OUTPUT_DIR / "checkpoint.csv")
    check_equal((module.WAIT_MIN_SECONDS, module.WAIT_MAX_SECONDS), (8, 14))
    check_equal(
        (module.CONNECT_TIMEOUT_SECONDS, module.READ_TIMEOUT_SECONDS),
        (
            15,
            45,
        ),
    )
    check_equal(
        (
            module.MAX_ATTEMPTS,
            module.RETRY_WAIT_SECONDS,
            module.GBIF_RETRY_WAIT_SECONDS,
        ),
        (3, 60, 30),
    )
    check_equal(module.KINGDOM, "Plantae")
    check_equal(module.CHECKLIST_KEY, "7ddf754f-d193-4cc9-b351-99906754a03b")
    check_equal(module.ALLOWED_RANKS, set(RANKS))
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    line_count = len(source.splitlines())
    check(
        line_count < 534,
        "Expected fewer than 534 source lines",
        actual=line_count,
    )
    first_class = next(
        (
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
        ),
        None,
    )
    check(
        first_class is None,
        "The entry point defines a class",
        actual=first_class,
    )
    check_equal(
        [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and not node.name.startswith("_")
        ],
        [
            "parse_source",
            "fetch",
            "fetch_name",
            "group_sources",
            "run",
        ],
    )


def test_immediate_gbif_then_next_source_and_allowed_outputs(
    pipeline: SimpleNamespace,
) -> None:
    """Verify immediate gbif then next source and allowed outputs."""
    p = pipeline
    p.set_codes(["0002", "0001"])
    original = p.input.read_bytes()
    p.module.run()
    check_equal(
        p.events,
        [
            ("allergome", "warmup"),
            ("allergome", "0002"),
            ("gbif", "Betula pendula"),
            ("allergome", "0001"),
            ("gbif", "Betula pendula"),
        ],
    )
    check_equal(
        [row["code"] for row in read_output(p.output)], ["0002", "0001"]
    )
    check_equal(
        checkpoints(p.module),
        [{"Code": code, "status": "done"} for code in ["0002", "0001"]],
    )
    check_equal(p.sessions[0].headers["User-Agent"], "offline-UA")
    check_equal(p.calls[1][2], p.module.BASE_URL + "search_step1.php?clear=1")
    check_equal(
        p.calls[2][2], p.module.BASE_URL + "dettaglio.php?id_molecule=0002"
    )
    check_equal(p.input.read_bytes(), original)
    check_equal(
        {path.name for path in p.output.parent.iterdir()},
        {
            "input.csv",
            "raw",
            "checkpoint.csv",
            "output.jsonl",
            "grouped.jsonl",
        },
    )


@pytest.mark.parametrize(
    ("tissues", "routes", "human", "keep"),
    [
        ("Leaf,Pollen", "Contact;Inhalation", "Homo sapiens", True),
        ("pollen", "INHALATION", "homo sapiens", True),
        ("Leaf", "Inhalation", "Homo sapiens", False),
        ("Pollen", "Ingestion", "Homo sapiens", False),
        ("Pollen", "Inhalation", "Canis familiaris", False),
        ("Pollen extract", "Inhalation", "Homo sapiens", False),
        ("Pollen", "Inhalation-like", "Homo sapiens", False),
        ("Pollen", "Inhalation", "Homo sapiens-like", False),
        ("", "Inhalation", "Homo sapiens", False),
        ("Pollen", "", "Homo sapiens", False),
        ("Pollen", "Inhalation", "", False),
    ],
)
def test_same_row_filter_before_any_gbif(
    pipeline: SimpleNamespace,
    tissues: str,
    routes: str,
    human: str,
    *,
    keep: bool,
) -> None:
    """Verify same row filter before any gbif."""
    p = pipeline
    p.set_codes(["12"])
    p.responses["12"] = [
        eligible_page("12", tissues=tissues, routes=routes, human=human)
    ]
    p.module.run()
    check_equal(
        checkpoints(p.module),
        [{"Code": "12", "status": "done" if keep else "filtered"}],
    )
    check_count(read_output(p.output), int(keep))
    check_count([event for event in p.events if event[0] == "gbif"], int(keep))
    if not keep:
        check_equal(p.module.GROUPED_PATH.read_bytes(), b"")


@pytest.mark.parametrize("status", [403, 429, 404, 503, 302])
def test_http_exhaustion_continues_and_restart_only_retries_missing(
    pipeline: SimpleNamespace, status: int
) -> None:
    """Retry only missing codes after HTTP attempts are exhausted."""
    p = pipeline
    p.set_codes(["2", "1", "3"])
    p.responses["2"] = [status] * 3
    p.responses["3"] = [page("3")]
    p.module.run()
    check_equal(
        [call[0] for call in p.calls], ["warmup", "2", "2", "2", "1", "3"]
    )
    check_equal(
        checkpoints(p.module),
        [
            {"Code": "1", "status": "done"},
            {"Code": "3", "status": "filtered"},
        ],
    )
    check_equal([r["code"] for r in read_output(p.output)], ["1"])
    check_equal(
        [
            s["code"]
            for g in read_output(p.module.GROUPED_PATH)
            for s in source_entries(g)
        ],
        ["1"],
    )
    p.calls.clear()
    p.module.run()
    check_equal([call[0] for call in p.calls], ["warmup", "2"])
    check_equal([r["code"] for r in read_output(p.output)], ["1", "2"])
    check_equal([r["Code"] for r in checkpoints(p.module)], ["1", "3", "2"])


def test_warmup_exhaustion_does_not_stop_later_codes(
    pipeline: SimpleNamespace,
) -> None:
    """Verify warmup exhaustion does not stop later codes."""
    p = pipeline
    p.set_codes(["1", "2"])
    p.responses["warmup"] = [429, 429, 429, 200]
    p.module.run()
    check_equal([call[0] for call in p.calls], ["warmup"] * 4 + ["2"])
    check_equal(checkpoints(p.module), [{"Code": "2", "status": "done"}])


def test_invalid_cache_is_refetched_and_invalid_remote_not_saved(
    pipeline: SimpleNamespace,
) -> None:
    """Replace invalid cached pages and reject invalid responses."""
    p = pipeline
    p.set_codes(["1", "2", "3", "4"])
    raw = p.module.OUTPUT_DIR / "raw"
    raw.mkdir()
    (raw / "1.html").write_bytes(page("1"))
    (raw / "2.html").write_bytes(b"bad")
    p.responses["3"] = [b"bad"]
    p.module.run()
    check_equal([call[0] for call in p.calls], ["warmup", "2", "3", "4"])
    check_equal(sorted(path.stem for path in raw.iterdir()), ["1", "2", "4"])
    check_equal(
        checkpoints(p.module),
        [
            {"Code": "1", "status": "filtered"},
            {"Code": "2", "status": "done"},
            {"Code": "4", "status": "done"},
        ],
    )


def test_gbif_exhaustion_keeps_html_no_partial_source_and_continues(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep HTML and skip incomplete sources after GBIF retries."""
    p = pipeline
    p.set_codes(["1", "2"])
    p.responses["1"] = [eligible_page("1", terms="a / b")]
    api = Mock(
        side_effect=[
            reply(),
            requests.Timeout("gbif"),
            requests.Timeout("gbif"),
            requests.Timeout("gbif"),
            reply(),
        ]
    )
    monkeypatch.setattr(species, "name_backbone", api)
    p.module.run()
    check_equal(
        [call.kwargs["scientificName"] for call in api.call_args_list],
        [
            "a",
            "b",
            "b",
            "b",
            "Betula pendula",
        ],
    )
    raw_file = p.module.OUTPUT_DIR / "raw/1.html"
    check(raw_file.exists(), "Missing raw HTML file", actual=raw_file)
    check_equal(checkpoints(p.module), [{"Code": "2", "status": "done"}])
    check_equal([r["code"] for r in read_output(p.output)], ["2"])
    p.calls.clear()
    api.reset_mock(side_effect=True)
    api.return_value = reply()
    p.module.run()
    check_equal(p.calls, [])
    check_equal(
        [call.kwargs["scientificName"] for call in api.call_args_list],
        [
            "a",
            "b",
        ],
    )
    check_equal([r["code"] for r in read_output(p.output)], ["2", "1"])


@pytest.mark.parametrize(
    ("gbif_time", "remaining"), [(0, 10), (4, 6), (25, 0)]
)
def test_gbif_time_counts_towards_cooldown(
    pipeline: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    gbif_time: int,
    remaining: int,
) -> None:
    """Verify gbif time counts towards cooldown."""
    p = pipeline
    p.set_codes(["1", "2"])

    def api(_options: dict[str, object]) -> dict[str, object]:
        p.clock[0] += gbif_time
        return reply()

    monkeypatch.setattr(species, "name_backbone", keyword_mock(api))
    p.module.run()
    check_equal(p.sleeps, [10, remaining])
    check_equal(p.calls[2][1] - (p.calls[1][1] + 1), max(gbif_time, 10))


def test_gbif_backoff_counts_towards_cooldown(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify gbif backoff counts towards cooldown."""
    p = pipeline
    p.set_codes(["1", "2"])
    monkeypatch.setattr(
        species,
        "name_backbone",
        Mock(side_effect=[requests.Timeout(), reply(), reply()]),
    )
    p.module.run()
    check_equal(p.sleeps, [10, 30, 0])
    check_equal(p.calls[2][1] - (p.calls[1][1] + 1), 30)


@pytest.mark.parametrize(
    "failure",
    [requests.Timeout("timeout"), requests.ConnectionError("connection"), 429],
)
def test_allergome_backoff_and_failed_attempt_completion(
    pipeline: SimpleNamespace, failure: BaseException | int
) -> None:
    """Verify allergome backoff and failed attempt completion."""
    p = pipeline
    p.set_codes(["1", "2"])
    p.responses["1"] = [failure, failure, 200]
    p.module.run()
    check_equal(p.sleeps, [10, 60, 0, 120, 0, 10])
    check_equal([call[1] for call in p.calls], [0, 11, 72, 193, 204])
    check_equal(p.calls[-1][1] - (p.calls[-2][1] + 1), 10)


@pytest.mark.parametrize("tail", [b"12,don", b"13,filtered", b"\xe4\xb8"])
def test_csv_tail_and_missing_done_recovery(
    pipeline: SimpleNamespace, tail: bytes
) -> None:
    """Verify csv tail and missing done recovery."""
    p = pipeline
    p.set_codes(["1", "2", "3", "4"])
    p.module.CHECKPOINT_PATH.write_bytes(
        b"Code,status\n1,done\n2,filtered\n" + tail
    )
    row = {"code": "3", **record([]), "gbif_matches": []}
    write_normalized(p.output, [row])
    p.module.run()
    check_equal([call[0] for call in p.calls], ["warmup", "1", "4"])
    check_equal(
        checkpoints(p.module),
        [
            {"Code": "2", "status": "filtered"},
            {"Code": "3", "status": "done"},
            {"Code": "1", "status": "done"},
            {"Code": "4", "status": "done"},
        ],
    )


def test_complete_checkpoint_zero_network_including_warmup(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify complete checkpoint zero network including warmup."""
    p = pipeline
    p.set_codes(["1", "2"])
    write_normalized(
        p.output, [{"code": "1", **record([]), "gbif_matches": []}]
    )
    p.module.CHECKPOINT_PATH.write_text(
        "Code,status\n2,filtered\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        p.module, "UserAgent", Mock(side_effect=AssertionError("No warmup"))
    )
    monkeypatch.setattr(
        species, "name_backbone", Mock(side_effect=AssertionError("No GBIF"))
    )
    p.module.run()
    p.module.run()
    check_equal(p.calls, [])
    check_count(read_output(p.output), 1)
    check_equal({row["Code"] for row in checkpoints(p.module)}, {"1", "2"})


@pytest.mark.parametrize(
    "location",
    [
        "raw",
        "normalized-write",
        "normalized-flush",
        "checkpoint-write",
        "checkpoint-flush",
    ],
)
def test_local_write_faults_propagate_and_recover(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    """Recover both codes after a simulated disk failure."""
    p = pipeline
    p.set_codes(["1", "2"])
    path_write_bytes = Path.write_bytes

    def raw_fault(path: Path, content: bytes) -> int:
        if path.suffix == ".html":
            message = "disk failure"
            raise OSError(message)
        return path_write_bytes(path, content)

    def fault_open(
        path: Path, mode: str, handle: IO[str] | IO[bytes]
    ) -> IO[str] | IO[bytes]:
        target = (
            p.output
            if location.startswith("normalized")
            else p.module.CHECKPOINT_PATH
        )
        if path == target and mode in {"ab", "a"}:
            proxy = Mock(wraps=handle)
            proxy.__enter__ = Mock(return_value=proxy)
            proxy.__exit__ = Mock(side_effect=handle.__exit__)
            method = "flush" if location.endswith("flush") else "write"
            setattr(proxy, method, Mock(side_effect=OSError("disk failure")))
            return proxy
        return handle

    with monkeypatch.context() as guard:
        if location == "raw":
            guard.setattr(Path, "write_bytes", raw_fault)
        else:
            guard.setattr(Path, "open", observe_path_open(fault_open))
        with pytest.raises(OSError, match="disk failure"):
            p.module.run()
    check(
        not p.module.GROUPED_PATH.exists(),
        "Unexpected grouped output file",
        actual=p.module.GROUPED_PATH,
    )
    called_codes = [call[0] for call in p.calls]
    check(
        "2" not in called_codes,
        "Unexpected call for code 2",
        actual=called_codes,
    )
    p.calls.clear()
    p.module.run()
    check_equal([row["code"] for row in read_output(p.output)], ["1", "2"])
    check_equal(
        checkpoints(p.module),
        [
            {"Code": "1", "status": "done"},
            {"Code": "2", "status": "done"},
        ],
    )


def test_keyboard_interrupt_propagates_and_does_not_commit_current(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propagate interruptions before recording a completed source."""
    p = pipeline
    p.set_codes(["1", "2"])
    monkeypatch.setattr(
        species, "name_backbone", Mock(side_effect=KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        p.module.run()
    check_equal(checkpoints(p.module), [])
    check_equal(p.output.read_bytes(), b"")
    check_equal([call[0] for call in p.calls], ["warmup", "1"])


def test_interrupted_group_write_rebuilds_from_checkpoint(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuild interrupted groups from the durable checkpoint."""
    module, input_path, output_path, _ = case
    names = ["Betula pendula", "Betula pubescens"]
    rows = [
        {
            "code": str(index),
            **record([]),
            "gbif_matches": [match(name, name=name)],
        }
        for index, name in enumerate(names)
    ]
    write_input(input_path, rows)
    write_normalized(output_path, rows)
    normalized = output_path.read_bytes()
    api = Mock(side_effect=AssertionError("No new request is allowed"))
    monkeypatch.setattr(species, "name_backbone", api)
    serialize = json.dumps

    dumps = Mock()

    def serialize_group(value: dict[str, object]) -> str:
        if value["species"] == names[1]:
            message = "group write interrupted"
            raise OSError(message)
        args, options = dumps.call_args
        kwargs = dict(options)
        kwargs.pop("value", None)
        return serialize(value, *args[1:], **kwargs)

    def next_group() -> str:
        args, options = dumps.call_args
        named = {"value": options["value"]} if "value" in options else {}
        return serialize_group(*args[:1], **named)

    respond_on_call(dumps, next_group)
    with monkeypatch.context() as guard:
        guard.setattr(module.json, "dumps", dumps)
        with pytest.raises(OSError, match="group write interrupted"):
            module.run()
    check_equal(
        [group["species"] for group in read_output(module.GROUPED_PATH)],
        names[:1],
    )
    check_equal(
        checkpoints(module),
        [{"Code": row["code"], "status": "done"} for row in rows],
    )
    check_equal(output_path.read_bytes(), normalized)
    module.run()
    check_equal(
        [group["species"] for group in read_output(module.GROUPED_PATH)], names
    )
    check_equal(output_path.read_bytes(), normalized)
    api.assert_not_called()
