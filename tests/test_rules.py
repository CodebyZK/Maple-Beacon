from conftest import ORG_PROFILE, PERSON_PROFILE, FakeOpenAI, model_output

from maple_beacon.insight import InsightGenerator, apply_rules, facts_for_prompt


def test_unconfirmed_person_keeps_only_category_and_grant_based_insights() -> None:
    raw = model_output(
        identity_confirmed=False,
        summary="Jane Doe is a student who lives on Main Street.",
        person_category={"category": "student", "confidence": 72, "reasoning": "Scholarship program."},
        public_company={"is_public": True, "ticker": "XYZ", "exchange": "TSX", "confidence": 90},
        financial_highlights=[{"label": "Revenue", "value": "$1", "period": "2024", "source_url": "https://x.test"}],
    )

    result = apply_rules(raw, is_person=True)

    assert result["summary"] == ""
    assert result["sources"] == []
    assert result["identity_confirmed"] is False
    assert result["person_category"] == {
        "category": "student",
        "confidence": 72,
        "reasoning": "Scholarship program.",
    }
    assert result["public_company"]["is_public"] is False
    assert result["financial_highlights"] == []
    assert result["funding_insights"]


def test_person_confirmation_requires_a_source() -> None:
    raw = model_output(identity_confirmed=True, sources=[], summary="Professor of physics.")

    result = apply_rules(raw, is_person=True)

    assert result["identity_confirmed"] is False
    assert result["summary"] == ""


def test_confirmed_person_keeps_summary_and_gets_a_category() -> None:
    raw = model_output(
        summary="Professor of physics at the University of Example.",
        person_category={"category": "not_applicable", "confidence": 95, "reasoning": ""},
    )

    result = apply_rules(raw, is_person=True)

    assert result["summary"].startswith("Professor")
    assert result["person_category"]["category"] == "other"
    assert result["person_category"]["confidence"] <= 30


def test_organization_never_gets_a_person_category() -> None:
    raw = model_output(person_category={"category": "student", "confidence": 80, "reasoning": "x"})

    result = apply_rules(raw, is_person=False)

    assert result["person_category"] == {"category": "not_applicable", "confidence": 0, "reasoning": ""}


def test_unsourced_organization_claims_are_dropped() -> None:
    raw = model_output(
        sources=[{"title": "bad", "url": "not-a-url"}],
        public_company={"is_public": True, "ticker": "XYZ", "exchange": "NYSE", "confidence": 80},
        financial_highlights=[
            {"label": "Revenue", "value": "$5B", "period": "2024", "source_url": "https://ok.test"},
            {"label": "Employees", "value": "900", "period": "2024", "source_url": ""},
        ],
    )

    result = apply_rules(raw, is_person=False)

    assert result["sources"] == []
    assert result["identity_confirmed"] is False
    assert result["public_company"] == {"is_public": False, "ticker": "", "exchange": "", "confidence": 0}
    assert result["financial_highlights"] == []


def test_generator_sends_facts_and_merges_citations() -> None:
    fake = FakeOpenAI([model_output()])
    generator = InsightGenerator(fake, model="m", web_search_tool="web_search", ledger=None)

    result = generator.generate(ORG_PROFILE)

    call = fake.responses.calls[0]
    assert call["model"] == "m"
    assert call["tools"] == [{"type": "web_search", "search_context_size": "low"}]
    assert call["reasoning"] == {"effort": "low"}
    assert call["max_output_tokens"] == 1600
    assert call["max_tool_calls"] == 2
    assert call["text"]["format"]["strict"] is True
    assert "Strategic Innovation Fund" in call["input"]
    assert "ORGANIZATION" in call["input"]
    assert {source["url"] for source in result["sources"]} == {
        "https://example.com/about",
        "https://news.example/item",
    }
    assert result["usage"]["input_tokens"] == 100
    assert result["usage"]["output_tokens"] == 50


def test_person_facts_include_affiliation_but_no_business_number() -> None:
    facts = facts_for_prompt(PERSON_PROFILE)

    assert "PERSON" in facts
    assert "University of Example" in facts
    assert "222222223" not in facts


def test_person_instructions_forbid_third_parties_and_personal_details() -> None:
    from maple_beacon.insight import INSTRUCTIONS

    for phrase in ("never name or describe any other individual", "nicknames", "supervisors"):
        assert phrase in INSTRUCTIONS



def test_sources_keep_publisher_and_note_and_fill_publisher_from_domain() -> None:
    raw = model_output(
        summary_source_urls=["https://example.com/about", "https://not-a-source.test/x"],
        sources=[
            {"title": "Company site", "url": "https://example.com/about", "publisher": "Northvolt", "note": "About page."},
            {"title": "Story", "url": "https://www.cbc.ca/news/story", "publisher": "", "note": ""},
            {"title": "Duplicate", "url": "https://example.com/about", "publisher": "", "note": "Other."},
        ],
    )

    result = apply_rules(raw, is_person=False)

    assert result["sources"] == [
        {"title": "Company site", "url": "https://example.com/about", "publisher": "Northvolt", "note": "About page."},
        {"title": "Story", "url": "https://www.cbc.ca/news/story", "publisher": "cbc.ca", "note": ""},
    ]
    assert result["summary_source_urls"] == ["https://example.com/about"]


def test_unconfirmed_person_has_no_summary_sources() -> None:
    result = apply_rules(model_output(identity_confirmed=False), is_person=True)

    assert result["summary_source_urls"] == []



def test_inline_markdown_citations_are_removed_from_text() -> None:
    raw = model_output(
        summary="A graduate student in psychology. ([utm.utoronto.ca](https://www.utm.utoronto.ca/x))",
        identity_evidence="Listed by [NSERC](https://nserc.example/2512) and the university.",
    )

    result = apply_rules(raw, is_person=False)

    assert result["summary"] == "A graduate student in psychology."
    assert result["identity_evidence"] == "Listed by NSERC and the university."


def test_prompt_label_for_government_data_is_not_shown() -> None:
    raw = model_output(
        summary="The FACTS list Toronto, while the FACTS also name Windsor.",
        caveats=["Per FACTS, two agreements."],
    )

    result = apply_rules(raw, is_person=False)

    assert result["summary"] == (
        "The Government of Canada data list Toronto, while the Government of Canada data also name Windsor."
    )
    assert result["caveats"] == ["Per the Government of Canada data, two agreements."]



def test_cost_settings_can_be_turned_off_and_facts_are_trimmed() -> None:
    fake = FakeOpenAI([model_output()])
    generator = InsightGenerator(
        fake, model="m", web_search_tool="web_search", ledger=None,
        search_context="", reasoning_effort="", max_output_tokens=1500, max_searches=0,
    )
    profile = {
        **ORG_PROFILE,
        "largestAgreements": [
            {**ORG_PROFILE["largestAgreements"][0], "agreement_title": f"Project {index}", "description": "x" * 500}
            for index in range(8)
        ],
    }

    generator.generate(profile)

    call = fake.responses.calls[0]
    assert call["tools"] == [{"type": "web_search"}]
    assert "reasoning" not in call
    assert "max_tool_calls" not in call
    assert call["max_output_tokens"] == 1500
    assert "Project 4" in call["input"] and "Project 5" not in call["input"]
    assert "x" * 200 not in call["input"]


def test_incomplete_response_is_a_clear_failure() -> None:
    import pytest

    fake = FakeOpenAI([model_output()])
    original = fake.responses.create

    def incomplete(**kwargs):
        response = original(**kwargs)
        response.status = "incomplete"
        return response

    fake.responses.create = incomplete
    generator = InsightGenerator(fake, model="m", web_search_tool="web_search", ledger=None)

    with pytest.raises(RuntimeError, match="max_output_tokens"):
        generator.generate(ORG_PROFILE)


def test_long_answers_are_trimmed_keeping_summary_sources() -> None:
    sources = [
        {"title": f"Page {index}", "url": f"https://site{index}.example/p", "publisher": "", "note": ""}
        for index in range(7)
    ]
    raw = model_output(
        funding_insights=[{"insight": f"Reason {index}", "basis": "Program"} for index in range(6)],
        caveats=["one", "two", "three"],
        sources=sources,
        summary_source_urls=["https://site6.example/p"],
        financial_highlights=[
            {"label": "Revenue", "value": "$1B", "period": "2024", "source_url": "https://site6.example/p"},
            {"label": "Staff", "value": "900", "period": "2024", "source_url": "https://site5.example/p"},
        ],
    )

    result = apply_rules(raw, is_person=False)

    assert len(result["funding_insights"]) == 3
    assert result["caveats"] == ["one", "two"]
    assert len(result["sources"]) == 4
    assert result["sources"][0]["url"] == "https://site6.example/p"
    assert result["summary_source_urls"] == ["https://site6.example/p"]
    assert [item["label"] for item in result["financial_highlights"]] == ["Revenue"]
