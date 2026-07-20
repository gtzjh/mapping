from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "datapreparation") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "datapreparation"))

from datapreparation import step2_1_allergen_query as allergen_step  # noqa: E402


class FakeResponse:
    def __init__(self, text: str, url: str = "", status_code: int = 200) -> None:
        self.text = text
        self.url = url
        self.status_code = status_code


def _parent_page(rows: str, iso_rows: str = "") -> str:
    return f"""
    <html><body>
      <table>{rows}</table>
      <table id="isotable">{iso_rows}</table>
    </body></html>
    """


def _field_row(name: str, value: str) -> str:
    return f"<tr><th>{name}:</th><td>{value}</td></tr>"


def test_fetch_allergen_list_accepts_detail_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detail_url = "https://allergen.org/viewallergen.php?aid=696"
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse("<html></html>", detail_url),
    )

    assert allergen_step._fetch_allergen_list("Fagus sylvatica") == [detail_url]


def test_fetch_allergen_list_parses_standard_search_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = """
    <p class="page_title">Search Results: 2</p>
    <a href="viewallergen.php?aid=1">One</a>
    <a href="https://allergen.org/viewallergen.php?aid=2">Two</a>
    """
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(html, "https://allergen.org/search.php"),
    )

    assert allergen_step._fetch_allergen_list("Example species") == [
        "https://allergen.org/viewallergen.php?aid=1",
        "https://allergen.org/viewallergen.php?aid=2",
    ]


def test_fetch_allergen_list_returns_none_for_explicit_zero_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = '<p class="page_title">Search Results: 0</p>'
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(html, "https://allergen.org/search.php"),
    )

    assert allergen_step._fetch_allergen_list("Missing species") is None


def test_fetch_allergen_list_rejects_page_without_search_results_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(
            "<html></html>", "https://allergen.org/search.php"
        ),
    )

    with pytest.raises(ValueError, match="Search results title not found"):
        allergen_step._fetch_allergen_list.__wrapped__("Example species")


def test_fetch_allergen_list_rejects_page_without_parseable_result_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = '<p class="page_title">Search Results: unknown</p>'
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(html, "https://allergen.org/search.php"),
    )

    with pytest.raises(ValueError, match="Search results count not found"):
        allergen_step._fetch_allergen_list.__wrapped__("Example species")


def test_fetch_allergen_list_rejects_malformed_nonzero_result_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = '<p class="page_title">Search Results: 1</p>'
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(html, "https://allergen.org/search.php"),
    )

    fetch_once = allergen_step._fetch_allergen_list.retry_with(
        stop=allergen_step.stop_after_attempt(1)
    )
    with pytest.raises(ValueError, match="reported 1 results"):
        fetch_once("Example species")


def test_fetch_protein_data_merges_dynamic_isoallergen_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_html = _parent_page(
        "".join(
            [
                _field_row("Allergen name", "Example 1"),
                _field_row("Route of allergen exposure", "Airway"),
            ]
        ),
        '<tr id="1043"><td>Example 1.0101</td></tr>',
    )
    iso_html = """
    <table class="isodetail">
      <tr><th>Allergenicity:</th><td>12 allergic subjects had positive IgE ELISA.</td></tr>
      <tr><th>Route of allergen exposure:</th><td>Other route</td></tr>
    </table>
    """
    post_calls = []
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(parent_html),
    )

    def fake_post(*args, **kwargs):
        post_calls.append((args, kwargs))
        return FakeResponse(iso_html)

    monkeypatch.setattr(allergen_step.requests, "post", fake_post)

    result = allergen_step._fetch_protein_data(
        "https://allergen.org/viewallergen.php?aid=1", "Example species"
    )

    assert result["allergenicity"] == "12 allergic subjects had positive IgE ELISA."
    assert result["route_of_allergen_exposure"] == "Airway"
    assert post_calls[0][0][0] == "https://allergen.org/isodetails2.php"
    assert post_calls[0][1]["data"] == {"IsoID": "1043"}


def test_fetch_protein_data_merges_isoallergens_in_order_without_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_evidence = "Parent evidence"
    parent_html = _parent_page(
        "".join(
            [
                _field_row("Allergen name", "Example 1"),
                _field_row("Allergenicity", parent_evidence),
            ]
        ),
        '<tr id="1"><td>Example 1.0101</td></tr><tr id="2"><td>Example 1.0201</td></tr>',
    )
    iso_html = {
        "1": f"<table>{_field_row('Allergenicity', parent_evidence)}</table>",
        "2": f"<table>{_field_row('Allergenicity', 'Second isoallergen evidence')}</table>",
    }
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(parent_html),
    )
    monkeypatch.setattr(
        allergen_step.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(iso_html[kwargs["data"]["IsoID"]]),
    )

    result = allergen_step._fetch_protein_data(
        "https://allergen.org/viewallergen.php?aid=1", "Example species"
    )

    assert result["allergenicity"] == "Parent evidence\nSecond isoallergen evidence"


def test_fetch_protein_data_uses_isoallergen_route_as_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_html = _parent_page(
        _field_row("Allergen name", "Example 1"),
        '<tr id="1"><td>Example 1.0101</td></tr>',
    )
    iso_html = (
        "<table>"
        + "".join(
            [
                _field_row("Allergenicity", "Isoallergen evidence"),
                _field_row("Route of allergen exposure", "Airway"),
            ]
        )
        + "</table>"
    )
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(parent_html),
    )
    monkeypatch.setattr(
        allergen_step.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(iso_html),
    )

    result = allergen_step._fetch_protein_data(
        "https://allergen.org/viewallergen.php?aid=1", "Example species"
    )

    assert result["route_of_allergen_exposure"] == "Airway"


def test_fetch_protein_data_preserves_parent_only_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_html = (
        "<table>"
        + "".join(
            [
                _field_row("Allergen name", "Example 1"),
                _field_row("Allergenicity", "Parent evidence"),
                _field_row("Route of allergen exposure", "Airway"),
            ]
        )
        + "</table>"
    )
    monkeypatch.setattr(
        allergen_step.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(parent_html),
    )
    monkeypatch.setattr(
        allergen_step.requests,
        "post",
        lambda *args, **kwargs: pytest.fail(
            "Parent-only page must not request isoallergen details"
        ),
    )

    result = allergen_step._fetch_protein_data(
        "https://allergen.org/viewallergen.php?aid=1", "Example species"
    )

    assert result["allergenicity"] == "Parent evidence"
    assert result["route_of_allergen_exposure"] == "Airway"
