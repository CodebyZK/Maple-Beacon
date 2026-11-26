from typing import Any

import httpx
from conftest import ORG_PROFILE, PERSON_PROFILE, FakeOpenAI, model_output

from maple_beacon.insight import InsightGenerator, apply_rules
from maple_beacon.verify import (
    fetch_page_text,
    names_match,
    page_matches_person,
    summary_within_person_limits,
)

PERSON = {
    **PERSON_PROFILE,
    "name": "Doe, Jane",
    "locations": [{"city": "Mississauga", "province": "ON", "count": 1}],
    "affiliation": {"name": "University of Example", "businessNumber": "1", "agreementCount": 1},
}

CONFIRMED_PERSON = model_output(
    summary="Jane Doe is a graduate student in psychology at the University of Example.",
    summary_source_urls=["https://uni.example/students"],
    sources=[
        {"title": "Students", "url": "https://uni.example/students", "publisher": "Uni", "note": "Lists Jane Doe."},
        {"title": "Unrelated", "url": "https://other.example/x", "publisher": "Other", "note": "Other page."},
    ],
    person_category={"category": "student", "confidence": 90, "reasoning": "Scholarship."},
)


def test_page_must_name_the_person_and_a_location_or_institution() -> None:
    assert page_matches_person("<p>Jane Doe, Psychology, University of Example</p>", PERSON)
    assert page_matches_person("Doe, Jane (Mississauga)", PERSON)
    assert not page_matches_person("Jane Smith, University of Example", PERSON)
    assert not page_matches_person("Jane Doe, Vancouver", PERSON)


def test_person_summary_length_limits() -> None:
    assert summary_within_person_limits("A student. At a university.")
    assert not summary_within_person_limits("One. Two. Three.")
    assert not summary_within_person_limits("x" * 400)


def _generator(output: dict[str, Any], pages: dict[str, str] | None) -> InsightGenerator:
    fetch = None if pages is None else (lambda url: pages.get(url))
    return InsightGenerator(
        FakeOpenAI([output]), model="m", web_search_tool="web_search", ledger=None, fetch_page=fetch
    )


def test_verified_person_keeps_summary_and_only_supporting_sources() -> None:
    result = _generator(
        CONFIRMED_PERSON,
        {"https://uni.example/students": "Graduate students: Jane Doe (University of Example)"},
    ).generate(PERSON)

    assert result["identity_confirmed"] is True
    assert result["summary"].startswith("Jane Doe")
    assert [source["url"] for source in result["sources"]] == ["https://uni.example/students"]


def test_model_confirmation_without_a_matching_page_fails_closed() -> None:
    result = _generator(
        CONFIRMED_PERSON,
        {"https://uni.example/students": "Graduate students: John Smith"},
    ).generate(PERSON)

    assert result["identity_confirmed"] is False
    assert result["summary"] == ""
    assert result["sources"] == []
    assert result["person_category"]["category"] == "student"


def test_person_summary_is_never_published_without_a_fetcher() -> None:
    result = _generator(CONFIRMED_PERSON, None).generate(PERSON)

    assert result["summary"] == ""
    assert result["sources"] == []


def test_overlong_person_summary_fails_closed() -> None:
    output = {**CONFIRMED_PERSON, "summary": "Jane Doe studies. She researches. She teaches."}
    result = _generator(
        output, {"https://uni.example/students": "Jane Doe, University of Example"}
    ).generate(PERSON)

    assert result["summary"] == ""


def test_highlights_must_cite_a_listed_source() -> None:
    raw = model_output(
        financial_highlights=[
            {"label": "Revenue", "value": "$5B", "period": "2024", "source_url": "https://example.com/about"},
            {"label": "Staff", "value": "900", "period": "2024", "source_url": "https://unlisted.example/x"},
        ]
    )

    result = apply_rules(raw, is_person=False)

    assert [item["label"] for item in result["financial_highlights"]] == ["Revenue"]


class FakeLedger:
    def __init__(self, company_name: str) -> None:
        self.company_name = company_name

    def financials(self, ticker: str) -> dict[str, Any]:
        return {"companyName": self.company_name, "ticker": ticker, "metrics": [{"label": "Revenue"}]}


def _public_output() -> dict[str, Any]:
    return model_output(public_company={"is_public": True, "ticker": "NVB", "exchange": "NYSE", "confidence": 80})


def test_sec_figures_attach_only_when_the_company_name_matches() -> None:
    matching = InsightGenerator(
        FakeOpenAI([_public_output()]), model="m", web_search_tool="web_search",
        ledger=FakeLedger("NORTHVOLT BATTERIES INC"),
    ).generate(ORG_PROFILE)
    other = InsightGenerator(
        FakeOpenAI([_public_output()]), model="m", web_search_tool="web_search",
        ledger=FakeLedger("Unrelated Mining Corp"),
    ).generate(ORG_PROFILE)

    assert matching["structured_financials"] is not None
    assert other["structured_financials"] is None
    assert any("does not clearly match" in caveat for caveat in other["caveats"])
    assert names_match("Acme Robotics Inc. | Acme Robotique", "ACME ROBOTICS CORP")


def _client(routes: dict[str, httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda request: routes[str(request.url)]))


def test_fetch_refuses_private_hosts_including_after_redirects() -> None:
    client = _client(
        {
            "https://public.example/a": httpx.Response(302, headers={"location": "https://internal.example/secret"}),
            "https://public.example/b": httpx.Response(200, headers={"content-type": "text/html"}, text="<b>Jane</b> Doe"),
        }
    )
    is_public = lambda host: host == "public.example"  # noqa: E731

    assert fetch_page_text("https://public.example/b", client=client, is_public_host=is_public) == " Jane  Doe"
    assert fetch_page_text("https://public.example/a", client=client, is_public_host=is_public) is None
    assert fetch_page_text("http://public.example/b", client=client, is_public_host=is_public) is None
    assert fetch_page_text("https://internal.example/x", client=client, is_public_host=is_public) is None


def test_fetch_ignores_non_html_content() -> None:
    client = _client(
        {"https://public.example/file.pdf": httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")}
    )

    assert fetch_page_text("https://public.example/file.pdf", client=client, is_public_host=lambda host: True) is None
