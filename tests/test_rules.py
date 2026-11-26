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
    assert call["tools"] == [{"type": "web_search"}]
    assert call["text"]["format"]["strict"] is True
    assert "Strategic Innovation Fund" in call["input"]
    assert "ORGANIZATION" in call["input"]
    assert {source["url"] for source in result["sources"]} == {
        "https://example.com/about",
        "https://news.example/item",
    }
    assert result["usage"] == {"input_tokens": 100, "output_tokens": 50}


def test_person_facts_include_affiliation_but_no_business_number() -> None:
    facts = facts_for_prompt(PERSON_PROFILE)

    assert "PERSON" in facts
    assert "University of Example" in facts
    assert "222222223" not in facts
