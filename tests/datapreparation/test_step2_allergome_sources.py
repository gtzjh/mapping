"""Check the merged source pipeline without real network access."""

import ast
import builtins
from contextlib import redirect_stdout
import csv
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import Mock

from pygbif import species
import pytest
import requests

from datapreparation import step2_allergome_sources as crawl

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


@pytest.fixture
def case(normalizer, monkeypatch, tmp_path):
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


def write_input(path, records):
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


def page(code="12", name="Test", extra="", encoding="utf-8"):
    return (
        f'<meta charset="{encoding}"><table><tr><td class="td_grigio">'
        f'Allergome Code</td><td>{code}</td></tr><tr><td class="td_grigio">'
        f"Name</td><td>{name}</td></tr>{extra}</table>"
    ).encode(encoding)


@pytest.mark.parametrize(
    "code,count",
    [("2312", 42), ("2275", 7), ("3754", 1), ("1888", 160), ("1741", 185)],
)
def test_saved_source_pages(code, count):
    parsed = crawl.parse_source(
        gzip.decompress((FIXTURES / f"{code}.html.gz").read_bytes()), code
    )
    assert tuple(parsed) == crawl.CSV_COLUMNS
    assert len(parsed["id_bib"]) == len(set(parsed["id_bib"])) == count
    assert "Homo sapiens" in parsed["species_of_interest"]
    assert all(
        "other Source Terms" not in value for value in parsed["source_terms"]
    )
    assert "References" not in parsed["tissues"]


@pytest.mark.parametrize(
    "content,code",
    [
        (b"<title>Home</title>", "12"),
        (page(code="13"), "12"),
        (page(name=""), "12"),
        (gzip.decompress((FIXTURES / "482.html.gz").read_bytes()), "482"),
    ],
    ids=["home", "wrong-code", "empty-name", "molecule"],
)
def test_remote_page_identity(content, code):
    with pytest.raises(ValueError):
        crawl.parse_source(content, code)


def test_missing_fields_nested_tables_and_encoding():
    parsed = crawl.parse_source(
        page(extra="<script>Tissues Pollen Inhalation</script>"), "12"
    )
    assert parsed == {
        "name": "Test",
        "source_terms": None,
        "tissues": None,
        "routes_of_exposure": None,
        "species_of_interest": None,
        "id_bib": [],
    }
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
    assert parsed == {
        "name": "çé",
        "source_terms": ["Plants", "Trees"],
        "tissues": ["Pollen"],
        "routes_of_exposure": ["Inhalation"],
        "species_of_interest": ["Homo sapiens"],
        "id_bib": ["42"],
    }
    assert crawl.parse_source(page(name="植物"), "12")["name"] == "植物"


def test_bibliography_ids_are_scoped_and_deduplicated():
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
    assert crawl.parse_source(page(extra=refs), "12")["id_bib"] == [
        "42",
        "7",
        "8",
    ]


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def deny(*_args, **_kwargs):
        pytest.fail("The acceptance tests must not use live network access")

    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, deny)
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, deny)
    monkeypatch.setattr(species, "name_backbone", deny)
    monkeypatch.setattr(species, "name_usage", deny)
    monkeypatch.setattr(requests.sessions.Session, "request", deny)


@pytest.fixture
def normalizer(monkeypatch):
    """Fail if module import writes a file or calls the GBIF API."""
    original_open = builtins.open
    original_path_open = Path.open
    original_os_open = os.open

    def guarded_open(file, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+"), "Import wrote a file"
        return original_open(file, mode, *args, **kwargs)

    def guarded_path_open(path, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+"), "Import wrote a file"
        return original_path_open(path, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        assert not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        return original_os_open(path, flags, *args, **kwargs)

    spec = importlib.util.spec_from_file_location("offline_normalizer", SOURCE)
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as guard:
        guard.setattr(builtins, "open", guarded_open)
        guard.setattr(Path, "open", guarded_path_open)
        guard.setattr(os, "open", guarded_os_open)
        spec.loader.exec_module(module)
    sleeps = []
    monkeypatch.setattr(module.fetch_name.retry, "sleep", sleeps.append)
    return module, sleeps


def record(terms, name="0007"):
    return {
        "name": name,
        "source_terms": terms,
        "tissues": ["Pollen", "叶", "Pollen"],
        "routes_of_exposure": ["Inhalation", "Contact"],
        "species_of_interest": ["Homo sapiens", "Canis familiaris"],
        "id_bib": ["00042", 17, "é", "00042"],
    }


def reply(rank="SPECIES", status="ACCEPTED", name="Betula pendula"):
    return {
        "usage": {"canonicalName": name, "rank": rank, "status": status},
        "classification": [
            {"rank": "PHYLUM", "name": "Tracheophyta"},
            {"rank": "KINGDOM", "name": "Plantae"},
        ],
        "diagnostics": {"matchType": "EXACT", "confidence": 99},
    }


def match(
    term,
    query=None,
    name="Betula pendula",
    rank="SPECIES",
    *,
    status="ACCEPTED",
    classification=None,
):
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


def read_output(path):
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in data
    assert not data or data.endswith(b"\n")
    rows = [json.loads(line) for line in data.splitlines()]
    assert data == b"".join(
        (
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode()
        for row in rows
    )
    return rows


def test_unicode_query_with_gbk_terminal(case, monkeypatch):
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

    assert api.call_args.kwargs["scientificName"] == term
    assert input_path.read_bytes() == original
    assert read_output(output_path) == [
        {**row, "gbif_matches": [match(term, name="Aloe vera")]}
    ]


def test_fetch_returns_raw_reply_and_uses_required_request(
    normalizer, monkeypatch
):
    module, sleeps = normalizer
    response = reply()
    response["unmodeled_field"] = ["keep", {"raw": True}]
    api = Mock(return_value=response)
    monkeypatch.setattr(species, "name_backbone", api)

    assert module.fetch_name(" Betula sp. ") is response
    api.assert_called_once_with(
        scientificName=" Betula sp. ",
        kingdom="Plantae",
        strict=True,
        checklistKey="7ddf754f-d193-4cc9-b351-99906754a03b",
        timeout=(15, 45),
    )
    assert sleeps == []


@pytest.mark.parametrize("rank", RANKS)
@pytest.mark.parametrize("status", ["ACCEPTED", "SYNONYM"])
def test_all_allowed_final_ranks(case, monkeypatch, rank, status):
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

    assert module.run() is None
    assert read_output(output_path) == [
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
    ]
    assert input_path.read_bytes() == original
    assert sleeps == []
    api.assert_called_once()


@pytest.mark.parametrize("accepted", ["absent", None, {}])
@pytest.mark.parametrize("status", ["ACCEPTED", "SYNONYM"])
def test_missing_accepted_usage_depends_on_original_status(
    case, monkeypatch, accepted, status
):
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["query"])])
    response = reply(status=status)
    if accepted != "absent":
        response["acceptedUsage"] = accepted
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    expected = [match("query")] if status == "ACCEPTED" else []
    assert read_output(output_path)[0]["gbif_matches"] == expected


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
def test_excluded_replies_are_normal_results(case, monkeypatch, change):
    module, input_path, output_path, sleeps = case
    rows = [record(["excluded"])]
    write_input(input_path, rows)
    response = reply()
    response.update(change)
    response["alternatives"] = [reply()]
    api = Mock(return_value=response)
    monkeypatch.setattr(species, "name_backbone", api)

    assert module.run() is None

    assert read_output(output_path) == [{**rows[0], "gbif_matches": []}]
    api.assert_called_once()
    assert sleeps == []


def test_slashes_punctuation_repeats_and_original_json(case, monkeypatch):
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
        "A × B",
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
        "A × B",
        "label",
        "未定属",
        "Line\nname",
    ]
    rows = [record(terms, name="0012 来源"), record([], name="NA")]
    original = write_input(input_path, rows)
    api = Mock(return_value=reply())
    monkeypatch.setattr(species, "name_backbone", api)

    module.run()

    assert [
        call.kwargs["scientificName"] for call in api.call_args_list
    ] == queries
    expected = [
        match(terms[0], queries[0]),
        match(terms[0], queries[1]),
        *[match(term) for term in terms[1:9]],
        match(terms[9], "label"),
        match(terms[9], "未定属"),
        match(terms[10]),
    ]
    assert read_output(output_path) == [
        {**rows[0], "gbif_matches": expected},
        {**rows[1], "gbif_matches": []},
    ]
    assert input_path.read_bytes() == original
    assert {path.name for path in input_path.parent.iterdir()} == {
        "input.csv",
        "output.jsonl",
        "grouped.jsonl",
        "raw",
        "checkpoint.csv",
    }
    assert sleeps == []


def test_retry_recovers_with_exponential_waits(
    normalizer, monkeypatch, capsys
):
    module, sleeps = normalizer
    response = reply()
    api = Mock(
        side_effect=[OSError("failure one"), OSError("failure two"), response]
    )
    monkeypatch.setattr(species, "name_backbone", api)

    assert module.fetch_name("query") is response

    assert api.call_count == 3
    assert sleeps == [30, 60]
    assert capsys.readouterr().out.strip()


def test_completed_row_is_flushed_before_next_request(case, monkeypatch):
    module, input_path, output_path, _ = case
    rows = [record(["first"]), record(["next"])]
    write_input(input_path, rows)

    def api(**kwargs):
        if kwargs["scientificName"] == "next":
            assert read_output(output_path) == [
                {**rows[0], "gbif_matches": [match("first")]}
            ]
            raise KeyboardInterrupt()
        return reply()

    monkeypatch.setattr(species, "name_backbone", api)
    with pytest.raises(KeyboardInterrupt):
        module.run()

    assert read_output(output_path) == [
        {**rows[0], "gbif_matches": [match("first")]}
    ]


@pytest.mark.parametrize(
    "tail", [b'{"name":"\xe4\xb8', b'{"gbif_matches":[]}']
)
@pytest.mark.parametrize("has_prefix", [False, True])
def test_truncate_only_unterminated_tail(case, monkeypatch, tail, has_prefix):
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
    calls = []

    def api(**kwargs):
        if not calls:
            assert output_path.read_bytes() == prefix
        calls.append(kwargs["scientificName"])
        return reply()

    monkeypatch.setattr(species, "name_backbone", api)

    assert module.run() is None

    assert calls == (["second"] if has_prefix else ["first", "second"])
    assert output_path.read_bytes().startswith(prefix)
    appended = output_path.read_bytes()[len(prefix) :]
    expected = rows[1:] if has_prefix else rows
    assert [json.loads(line) for line in appended.splitlines()] == [
        {**row, "gbif_matches": [match(row["source_terms"][0])]}
        for row in expected
    ]
    assert input_path.read_bytes() == original


@pytest.mark.parametrize("tail", [b"", b'{"broken":"\xe4'])
def test_complete_checkpoint_makes_no_requests(case, monkeypatch, tail):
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

    assert module.run() is None
    assert module.run() is None

    assert output_path.read_bytes() == prefix
    assert input_path.read_bytes() == original
    api.assert_not_called()
    assert sleeps == []


def test_new_run_is_complete_on_second_call(case, monkeypatch):
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["same", "same"])])
    api = Mock(return_value=reply())
    monkeypatch.setattr(species, "name_backbone", api)
    assert module.run() is None
    assert api.call_count == 2
    complete = output_path.read_bytes()
    api.reset_mock()

    assert module.run() is None

    assert output_path.read_bytes() == complete
    api.assert_not_called()


def lineage(*nodes):
    return [{"rank": rank, "name": name} for rank, name in nodes]


def write_normalized(path, rows):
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
    case, monkeypatch
):
    module, input_path, output_path, _ = case
    row = record(["Bromus arundinaceus"])
    write_input(input_path, [row])
    response = reply(status="SYNONYM", name="Bromus arundinaceus")
    response["acceptedUsage"] = {
        "canonicalName": "Lolium arundinaceum",
        "rank": "SPECIES",
    }
    response["classification"] = lineage(
        ("KINGDOM", "Plantae"),
        ("ORDER", "Poales"),
        ("FAMILY", "Poaceae"),
        ("SUBFAMILY", "Pooideae"),
        ("TRIBE", "Poeae"),
        ("GENUS", "Lolium"),
        ("SECTION", "Schedonorus"),
        ("SPECIES", "Outdated leaf"),
    )
    response["classification"][2]["key"] = "not retained"
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    expected = lineage(
        ("FAMILY", "Poaceae"),
        ("SUBFAMILY", "Pooideae"),
        ("TRIBE", "Poeae"),
        ("GENUS", "Lolium"),
        ("SECTION", "Schedonorus"),
        ("SPECIES", "Lolium arundinaceum"),
    )
    matched = read_output(output_path)[0]["gbif_matches"][0]
    assert matched == match(
        "Bromus arundinaceus",
        name="Lolium arundinaceum",
        status="SYNONYM",
        classification=expected,
    )
    grouped = read_output(module.GROUPED_PATH)
    assert [(g["family"], g["genus"], g["species"]) for g in grouped] == [
        ("Poaceae", "Lolium", "Lolium arundinaceum")
    ]
    assert grouped[0]["sources"][0]["group_matches"] == [matched]


def test_missing_family_retains_available_classification(case, monkeypatch):
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["birch"])])
    response = reply()
    response["classification"] = lineage(
        ("KINGDOM", "Plantae"),
        ("ORDER", "Fagales"),
        ("GENUS", "Betula"),
    )
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    assert read_output(output_path)[0]["gbif_matches"][0][
        "classification"
    ] == [
        *response["classification"],
        {"rank": "SPECIES", "name": "Betula pendula"},
    ]
    group = read_output(module.GROUPED_PATH)[0]
    assert (group["family"], group["genus"], group["species"]) == (
        "OTHER",
        "Betula",
        "Betula pendula",
    )


def test_accepted_leaf_replaces_stale_leaf_and_descendants(case, monkeypatch):
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["accepted genus"])])
    response = reply(rank="GENUS", name="Betula")
    response["classification"] = lineage(
        ("KINGDOM", "Plantae"),
        ("FAMILY", "Betulaceae"),
        ("GENUS", "Old genus"),
        ("SPECIES", "Old genus species"),
    )
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    assert read_output(output_path)[0]["gbif_matches"][0][
        "classification"
    ] == lineage(
        ("FAMILY", "Betulaceae"),
        ("GENUS", "Betula"),
    )
    group = read_output(module.GROUPED_PATH)[0]
    assert (group["family"], group["genus"], group["species"]) == (
        "Betulaceae",
        "Betula",
        "OTHER",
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
    case,
    monkeypatch,
    scenario,
):
    rank, name, returned, ancestors, target = scenario
    module, input_path, output_path, _ = case
    write_input(input_path, [record(["query"])])
    response = reply(rank=rank, name=name)
    response["classification"] = lineage(("KINGDOM", "Plantae"), *returned)
    monkeypatch.setattr(species, "name_backbone", Mock(return_value=response))

    module.run()

    matched = read_output(output_path)[0]["gbif_matches"][0]
    assert matched["classification"] == lineage(*ancestors, (rank, name))
    group = read_output(module.GROUPED_PATH)[0]
    assert (group["family"], group["genus"], group["species"]) == target
    assert group["sources"][0]["group_matches"] == [matched]


@pytest.mark.parametrize(
    "rank,name,target",
    [
        ("GENUS", "Betula", ("Betulaceae", "Betula", "OTHER")),
        ("FAMILY", "Betulaceae", ("Betulaceae", "OTHER", "OTHER")),
    ],
)
def test_grouping_ignores_descendants_in_saved_matches(
    case, rank, name, target
):
    module, _, output_path, _ = case
    matched = match(
        "query",
        name=name,
        rank=rank,
        classification=lineage(
            ("FAMILY", "Betulaceae"),
            ("GENUS", "Betula"),
            ("SPECIES", "Betula pendula"),
        ),
    )
    write_normalized(
        output_path, [{**record(["query"]), "gbif_matches": [matched]}]
    )

    module.group_sources()

    group = read_output(module.GROUPED_PATH)[0]
    assert (group["family"], group["genus"], group["species"]) == target
    entry = group["sources"][0]
    assert entry["gbif_matches"] == [matched]
    assert entry["multiple_species"] is False
    assert entry["multiple_genera"] is False


@pytest.mark.parametrize(
    "rank,name,parents,expected",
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
    case, rank, name, parents, *, expected
):
    module, _, output_path, _ = case
    matched = match(
        "query", name=name, rank=rank, classification=lineage(*parents)
    )
    row = {**record(["query"]), "gbif_matches": [matched]}
    write_normalized(output_path, [row])
    original = output_path.read_bytes()

    assert module.group_sources() is None

    group = read_output(module.GROUPED_PATH)[0]
    assert (group["family"], group["genus"], group["species"]) == expected
    assert group["sources"] == [
        {
            **row,
            "group_matches": [matched],
            "multiple_species": False,
            "multiple_genera": False,
        }
    ]
    assert output_path.read_bytes() == original


def test_species_merge_keeps_aliases_infraspecific_names_and_source_identity(
    case,
):
    module, _, output_path, _ = case
    parents = lineage(("FAMILY", "Salicaceae"), ("GENUS", "Populus"))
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
    assert len(groups) == 1
    group = groups[0]
    assert (group["family"], group["genus"], group["species"]) == (
        "Salicaceae",
        "Populus",
        "Populus deltoides",
    )
    assert len(group["sources"]) == 2
    assert [s["group_matches"] for s in group["sources"]] == [
        [species_match],
        [alias_match, alias_match, variety_match],
    ]
    for entry, original in zip(group["sources"], rows[:2]):
        assert {field: entry[field] for field in original} == original
        assert entry["multiple_species"] is False
        assert entry["multiple_genera"] is False
    first_output = module.GROUPED_PATH.read_bytes()
    module.group_sources()
    assert module.GROUPED_PATH.read_bytes() == first_output


def test_source_best_level_keeps_all_species_and_flags_all_genera(case):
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
                ("FAMILY", "Amaranthaceae"), ("GENUS", "Atriplex")
            ),
        ),
        match(
            "second",
            name="Atriplex patula",
            classification=lineage(
                ("FAMILY", "Amaranthaceae"), ("GENUS", "Atriplex")
            ),
        ),
        match(
            "third",
            name="Lolium perenne",
            classification=lineage(("FAMILY", "Poaceae"), ("GENUS", "Lolium")),
        ),
    ]
    row = {
        **record([m["source_term"] for m in matches]),
        "gbif_matches": matches,
    }
    write_normalized(output_path, [row])

    module.group_sources()

    groups = read_output(module.GROUPED_PATH)
    assert [(g["family"], g["genus"], g["species"]) for g in groups] == [
        ("Amaranthaceae", "Atriplex", "Atriplex littoralis"),
        ("Amaranthaceae", "Atriplex", "Atriplex patula"),
        ("Poaceae", "Lolium", "Lolium perenne"),
    ]
    for group, supporting in zip(groups, matches[2:]):
        assert group["sources"] == [
            {
                **row,
                "group_matches": [supporting],
                "multiple_species": True,
                "multiple_genera": True,
            }
        ]


def test_ignored_genus_match_still_sets_review_flag(case):
    module, _, output_path, _ = case
    matches = [
        match("species", classification=lineage(("GENUS", "Betula"))),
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
    assert len(groups) == 1
    entry = groups[0]["sources"][0]
    assert entry["group_matches"] == [matches[0]]
    assert entry["multiple_species"] is False
    assert entry["multiple_genera"] is True


@pytest.mark.parametrize("rank", ["GENUS", "FAMILY"])
def test_all_targets_at_best_level_are_kept(case, rank):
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
    assert len(groups) == 2
    assert [group[rank.lower()] for group in groups] == ["First", "Second"]
    assert [group["sources"][0]["group_matches"] for group in groups] == [
        [matches[0], matches[2]],
        [matches[1]],
    ]


def test_empty_input_replaces_stale_grouped_output(case):
    module, input_path, output_path, _ = case
    write_input(input_path, [])
    module.GROUPED_PATH.write_bytes(b"stale output")

    module.run()

    assert output_path.read_bytes() == b""
    assert module.GROUPED_PATH.read_bytes() == b""


def test_other_groups_keep_unknown_sources_separate_from_known_species(case):
    module, _, output_path, _ = case
    rows = []
    candidates = [
        match(
            "known",
            classification=lineage(
                ("FAMILY", "Betulaceae"), ("GENUS", "Betula")
            ),
        ),
        match(
            "genus",
            name="Betula",
            rank="GENUS",
            classification=lineage(("FAMILY", "Betulaceae")),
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
    assert [(g["family"], g["genus"], g["species"]) for g in groups] == [
        ("Betulaceae", "Betula", "Betula pendula"),
        ("Betulaceae", "Betula", "OTHER"),
        ("Betulaceae", "OTHER", "OTHER"),
        ("Fagaceae", "OTHER", "OTHER"),
        ("OTHER", "OTHER", "OTHER"),
    ]
    assert [[s["name"] for s in g["sources"]] for g in groups] == [
        ["0"],
        ["1"],
        ["2"],
        ["3"],
        ["4", "5"],
    ]
    for source in groups[-1]["sources"]:
        assert source["group_matches"] == []
        assert not source["multiple_species"] and not source["multiple_genera"]


def test_complete_checkpoint_rebuilds_grouped_output(case, monkeypatch):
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
    assert (
        read_output(module.GROUPED_PATH)[0]["sources"][0]["name"]
        == row["name"]
    )
    module.GROUPED_PATH.unlink()
    module.run()
    assert module.GROUPED_PATH.read_bytes() == expected
    assert output_path.read_bytes() == checkpoint
    api.assert_not_called()


def test_grouping_failure_resumes_from_closed_complete_checkpoint(
    case, monkeypatch
):
    module, input_path, output_path, _ = case
    row = record(["birch"])
    write_input(input_path, [row])
    api = Mock(return_value=reply())
    monkeypatch.setattr(species, "name_backbone", api)
    original_open = Path.open
    handles = []

    def track_open(path, *args, **kwargs):
        handle = original_open(path, *args, **kwargs)
        if path == output_path:
            handles.append(handle)
        return handle

    def failed_grouping():
        assert handles and all(handle.closed for handle in handles)
        assert read_output(output_path) == [
            {**row, "gbif_matches": [match("birch")]}
        ]
        raise OSError("grouped output unavailable")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", track_open)
        guard.setattr(module, "group_sources", failed_grouping)
        with pytest.raises(OSError, match="grouped output unavailable"):
            module.run()

    api.assert_called_once()
    api.reset_mock()
    module.run()
    api.assert_not_called()
    assert len(read_output(module.GROUPED_PATH)) == 1


def eligible_page(
    code,
    terms="Betula pendula",
    tissues="Pollen",
    routes="Inhalation",
    *,
    human="Homo sapiens",
):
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


@pytest.fixture
def pipeline(case, monkeypatch):
    module, input_path, *_ = case
    monkeypatch.setattr(module, "parse_source", crawl.parse_source)
    clock, sleeps, calls, responses, sessions, events = (
        [0.0],
        [],
        [],
        {},
        [],
        [],
    )
    make_session = requests.Session

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    def session_factory():
        session = make_session()
        sessions.append(session)

        def get(url, **kwargs):
            assert kwargs == {"timeout": (15, 45), "allow_redirects": False}
            code = "warmup" if "search_step1" in url else url.rsplit("=", 1)[1]
            calls.append((code, clock[0], session.headers.get("Referer")))
            events.append(("allergome", code))
            queue = responses.get(code, [])
            value = queue.pop(0) if queue else 200
            clock[0] += 1
            if isinstance(value, BaseException):
                raise value
            response = requests.Response()
            response.url = url
            response.status_code = value if isinstance(value, int) else 200
            response.raw = io.BytesIO(
                value if isinstance(value, bytes) else eligible_page(code)
            )
            return response

        monkeypatch.setattr(session, "get", get)
        return session

    def set_codes(codes):
        input_path.write_text(
            "Code\n" + "".join(f"{code}\n" for code in codes),
            encoding="utf-8-sig",
        )

    def api(**kwargs):
        events.append(("gbif", kwargs["scientificName"]))
        return reply()

    monkeypatch.setattr(module.requests, "Session", session_factory)
    monkeypatch.setattr(
        module, "UserAgent", lambda **_: SimpleNamespace(random="offline-UA")
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", sleep)
    monkeypatch.setattr(module.random, "uniform", lambda *_: 10)
    monkeypatch.setattr(module.fetch.retry, "sleep", sleep)
    monkeypatch.setattr(module.fetch_name.retry, "sleep", sleep)
    monkeypatch.setattr(species, "name_backbone", api)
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


def checkpoints(module):
    with module.CHECKPOINT_PATH.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["Code", "status"]
        return list(reader)


def test_new_defaults_and_five_public_function_interface(normalizer):
    module, _ = normalizer
    assert module.OUTPUT_DIR == Path("sync/step2_allergome_sources")
    assert module.INPUT_PATH == module.OUTPUT_DIR / "allergome_sources_v2.csv"
    assert module.OUTPUT_PATH == module.OUTPUT_DIR / "normalized.jsonl"
    assert module.GROUPED_PATH == module.OUTPUT_DIR / "grouped.jsonl"
    assert module.CHECKPOINT_PATH == module.OUTPUT_DIR / "checkpoint.csv"
    assert (module.WAIT_MIN_SECONDS, module.WAIT_MAX_SECONDS) == (8, 14)
    assert (module.CONNECT_TIMEOUT_SECONDS, module.READ_TIMEOUT_SECONDS) == (
        15,
        45,
    )
    assert (
        module.MAX_ATTEMPTS,
        module.RETRY_WAIT_SECONDS,
        module.GBIF_RETRY_WAIT_SECONDS,
    ) == (3, 60, 30)
    assert module.KINGDOM == "Plantae"
    assert module.CHECKLIST_KEY == "7ddf754f-d193-4cc9-b351-99906754a03b"
    assert module.ALLOWED_RANKS == set(RANKS)
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert len(source.splitlines()) < 534
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    assert [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ] == [
        "parse_source",
        "fetch",
        "fetch_name",
        "group_sources",
        "run",
    ]


def test_immediate_gbif_then_next_source_and_allowed_outputs(pipeline):
    p = pipeline
    p.set_codes(["0002", "0001"])
    original = p.input.read_bytes()
    p.module.run()
    assert p.events == [
        ("allergome", "warmup"),
        ("allergome", "0002"),
        ("gbif", "Betula pendula"),
        ("allergome", "0001"),
        ("gbif", "Betula pendula"),
    ]
    assert [row["code"] for row in read_output(p.output)] == ["0002", "0001"]
    assert checkpoints(p.module) == [
        {"Code": code, "status": "done"} for code in ["0002", "0001"]
    ]
    assert p.sessions[0].headers["User-Agent"] == "offline-UA"
    assert p.calls[1][2] == p.module.BASE_URL + "search_step1.php?clear=1"
    assert (
        p.calls[2][2] == p.module.BASE_URL + "dettaglio.php?id_molecule=0002"
    )
    assert p.input.read_bytes() == original
    assert {path.name for path in p.output.parent.iterdir()} == {
        "input.csv",
        "raw",
        "checkpoint.csv",
        "output.jsonl",
        "grouped.jsonl",
    }


@pytest.mark.parametrize(
    "tissues,routes,human,keep",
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
    pipeline, tissues, routes, human, *, keep
):
    p = pipeline
    p.set_codes(["12"])
    p.responses["12"] = [
        eligible_page("12", tissues=tissues, routes=routes, human=human)
    ]
    p.module.run()
    assert checkpoints(p.module) == [
        {"Code": "12", "status": "done" if keep else "filtered"}
    ]
    assert len(read_output(p.output)) == int(keep)
    assert len([event for event in p.events if event[0] == "gbif"]) == int(
        keep
    )
    if not keep:
        assert p.module.GROUPED_PATH.read_bytes() == b""


@pytest.mark.parametrize("status", [403, 429, 404, 503, 302])
def test_http_exhaustion_continues_and_restart_only_retries_missing(
    pipeline, status
):
    p = pipeline
    p.set_codes(["2", "1", "3"])
    p.responses["2"] = [status] * 3
    p.responses["3"] = [page("3")]
    p.module.run()
    assert [call[0] for call in p.calls] == ["warmup", "2", "2", "2", "1", "3"]
    assert checkpoints(p.module) == [
        {"Code": "1", "status": "done"},
        {"Code": "3", "status": "filtered"},
    ]
    assert [r["code"] for r in read_output(p.output)] == ["1"]
    assert [
        s["code"]
        for g in read_output(p.module.GROUPED_PATH)
        for s in g["sources"]
    ] == ["1"]
    p.calls.clear()
    p.module.run()
    assert [call[0] for call in p.calls] == ["warmup", "2"]
    assert [r["code"] for r in read_output(p.output)] == ["1", "2"]
    assert [r["Code"] for r in checkpoints(p.module)] == ["1", "3", "2"]


def test_warmup_exhaustion_does_not_stop_later_codes(pipeline):
    p = pipeline
    p.set_codes(["1", "2"])
    p.responses["warmup"] = [429, 429, 429, 200]
    p.module.run()
    assert [call[0] for call in p.calls] == ["warmup"] * 4 + ["2"]
    assert checkpoints(p.module) == [{"Code": "2", "status": "done"}]


def test_invalid_cache_is_refetched_and_invalid_remote_not_saved(pipeline):
    p = pipeline
    p.set_codes(["1", "2", "3", "4"])
    raw = p.module.OUTPUT_DIR / "raw"
    raw.mkdir()
    (raw / "1.html").write_bytes(page("1"))
    (raw / "2.html").write_bytes(b"bad")
    p.responses["3"] = [b"bad"]
    p.module.run()
    assert [call[0] for call in p.calls] == ["warmup", "2", "3", "4"]
    assert sorted(path.stem for path in raw.iterdir()) == ["1", "2", "4"]
    assert checkpoints(p.module) == [
        {"Code": "1", "status": "filtered"},
        {"Code": "2", "status": "done"},
        {"Code": "4", "status": "done"},
    ]


def test_gbif_exhaustion_keeps_html_no_partial_source_and_continues(
    pipeline, monkeypatch
):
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
    assert [call.kwargs["scientificName"] for call in api.call_args_list] == [
        "a",
        "b",
        "b",
        "b",
        "Betula pendula",
    ]
    assert (p.module.OUTPUT_DIR / "raw/1.html").exists()
    assert checkpoints(p.module) == [{"Code": "2", "status": "done"}]
    assert [r["code"] for r in read_output(p.output)] == ["2"]
    p.calls.clear()
    api.reset_mock(side_effect=True)
    api.return_value = reply()
    p.module.run()
    assert p.calls == []
    assert [call.kwargs["scientificName"] for call in api.call_args_list] == [
        "a",
        "b",
    ]
    assert [r["code"] for r in read_output(p.output)] == ["2", "1"]


@pytest.mark.parametrize("gbif_time,remaining", [(0, 10), (4, 6), (25, 0)])
def test_gbif_time_counts_towards_cooldown(
    pipeline, monkeypatch, gbif_time, remaining
):
    p = pipeline
    p.set_codes(["1", "2"])

    def api(**_kwargs):
        p.clock[0] += gbif_time
        return reply()

    monkeypatch.setattr(species, "name_backbone", api)
    p.module.run()
    assert p.sleeps == [10, remaining]
    assert p.calls[2][1] - (p.calls[1][1] + 1) == max(gbif_time, 10)


def test_gbif_backoff_counts_towards_cooldown(pipeline, monkeypatch):
    p = pipeline
    p.set_codes(["1", "2"])
    monkeypatch.setattr(
        species,
        "name_backbone",
        Mock(side_effect=[requests.Timeout(), reply(), reply()]),
    )
    p.module.run()
    assert p.sleeps == [10, 30, 0]
    assert p.calls[2][1] - (p.calls[1][1] + 1) == 30


@pytest.mark.parametrize(
    "failure",
    [requests.Timeout("timeout"), requests.ConnectionError("connection"), 429],
)
def test_allergome_backoff_and_failed_attempt_completion(pipeline, failure):
    p = pipeline
    p.set_codes(["1", "2"])
    p.responses["1"] = [failure, failure, 200]
    p.module.run()
    assert p.sleeps == [10, 60, 0, 120, 0, 10]
    assert [call[1] for call in p.calls] == [0, 11, 72, 193, 204]
    assert p.calls[-1][1] - (p.calls[-2][1] + 1) == 10


@pytest.mark.parametrize("tail", [b"12,don", b"13,filtered", b"\xe4\xb8"])
def test_csv_tail_and_missing_done_recovery(pipeline, tail):
    p = pipeline
    p.set_codes(["1", "2", "3", "4"])
    p.module.CHECKPOINT_PATH.write_bytes(
        b"Code,status\n1,done\n2,filtered\n" + tail
    )
    row = {"code": "3", **record([]), "gbif_matches": []}
    write_normalized(p.output, [row])
    p.module.run()
    assert [call[0] for call in p.calls] == ["warmup", "1", "4"]
    assert checkpoints(p.module) == [
        {"Code": "2", "status": "filtered"},
        {"Code": "3", "status": "done"},
        {"Code": "1", "status": "done"},
        {"Code": "4", "status": "done"},
    ]


def test_complete_checkpoint_zero_network_including_warmup(
    pipeline, monkeypatch
):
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
    assert p.calls == []
    assert len(read_output(p.output)) == 1
    assert {row["Code"] for row in checkpoints(p.module)} == {"1", "2"}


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
    pipeline, monkeypatch, location
):
    p = pipeline
    p.set_codes(["1", "2"])
    path_open = Path.open
    path_write_bytes = Path.write_bytes

    def raw_fault(path, content):
        if path.suffix == ".html":
            raise OSError("disk failure")
        return path_write_bytes(path, content)

    def fault_open(path, *args, **kwargs):
        handle = path_open(path, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        target = (
            p.output
            if location.startswith("normalized")
            else p.module.CHECKPOINT_PATH
        )
        if path == target and mode in ("ab", "a"):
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
            guard.setattr(Path, "open", fault_open)
        with pytest.raises(OSError, match="disk failure"):
            p.module.run()
    assert not p.module.GROUPED_PATH.exists()
    assert "2" not in [call[0] for call in p.calls]
    p.calls.clear()
    p.module.run()
    assert [row["code"] for row in read_output(p.output)] == ["1", "2"]
    assert checkpoints(p.module) == [
        {"Code": "1", "status": "done"},
        {"Code": "2", "status": "done"},
    ]


def test_keyboard_interrupt_propagates_and_does_not_commit_current(
    pipeline, monkeypatch
):
    p = pipeline
    p.set_codes(["1", "2"])
    monkeypatch.setattr(
        species, "name_backbone", Mock(side_effect=KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        p.module.run()
    assert checkpoints(p.module) == []
    assert p.output.read_bytes() == b""
    assert [call[0] for call in p.calls] == ["warmup", "1"]


def test_interrupted_group_write_rebuilds_from_checkpoint(case, monkeypatch):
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

    def fail_second_group(value, *args, **kwargs):
        if value["species"] == names[1]:
            raise OSError("group write interrupted")
        return serialize(value, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(module.json, "dumps", fail_second_group)
        with pytest.raises(OSError, match="group write interrupted"):
            module.run()
    assert [
        group["species"] for group in read_output(module.GROUPED_PATH)
    ] == names[:1]
    assert checkpoints(module) == [
        {"Code": row["code"], "status": "done"} for row in rows
    ]
    assert output_path.read_bytes() == normalized
    module.run()
    assert [
        group["species"] for group in read_output(module.GROUPED_PATH)
    ] == names
    assert output_path.read_bytes() == normalized
    api.assert_not_called()
