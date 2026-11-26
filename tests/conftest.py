from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from maple_beacon.insight import InsightGenerator
from maple_beacon.service import Beacon, Limits
from maple_beacon.store import Store

ORG_PROFILE: dict[str, Any] = {
    "recipientId": "rec-org",
    "name": "Northvolt Batteries Inc.",
    "otherNames": [],
    "isPerson": False,
    "recipientType": "F",
    "recipientTypeLabel": "For-profit organization",
    "businessNumber": "111111112",
    "affiliation": None,
    "locations": [{"city": "Montreal", "province": "QC", "count": 2}],
    "totalFunding": 1_500_000.0,
    "agreementCount": 2,
    "firstAgreementStart": "2023-01-01",
    "lastAgreementStart": "2024-01-01",
    "byYear": [],
    "undated": {"value": 0.0, "count": 0},
    "departments": [{"name": "Innovation", "value": 1_500_000.0, "count": 2}],
    "programs": [{"name": "Strategic Innovation Fund", "value": 1_500_000.0, "count": 2}],
    "largestAgreements": [
        {
            "agreement_title": "Battery plant",
            "agreement_value": 1_000_000.0,
            "agreement_start_date": "2024-01-01",
            "department": "Innovation",
            "program_name": "Strategic Innovation Fund",
            "description": "Build a battery cell plant.",
        }
    ],
    "dataset": {"retrievedAt": "2026-07-04T17:21:35Z"},
}

PERSON_PROFILE: dict[str, Any] = {
    **ORG_PROFILE,
    "recipientId": "rec-person",
    "name": "Doe, Jane",
    "isPerson": True,
    "recipientType": "P",
    "recipientTypeLabel": "Individual",
    "businessNumber": None,
    "affiliation": {"name": "University of Example", "businessNumber": "222222223", "agreementCount": 1},
}


def model_output(**overrides: Any) -> dict[str, Any]:
    output: dict[str, Any] = {
        "identity_confirmed": True,
        "identity_evidence": "Company website matches name and city.",
        "summary": "A battery manufacturer.",
        "funding_insights": [
            {"insight": "Likely funded for its battery plant.", "basis": "Program: Strategic Innovation Fund"}
        ],
        "person_category": {"category": "not_applicable", "confidence": 0, "reasoning": ""},
        "public_company": {"is_public": False, "ticker": "", "exchange": "", "confidence": 0},
        "financial_highlights": [],
        "summary_source_urls": ["https://example.com/about"],
        "sources": [
            {
                "title": "Company site",
                "url": "https://example.com/about",
                "publisher": "Northvolt",
                "note": "Describes the company's battery plant.",
            }
        ],
        "caveats": [],
    }
    output.update(overrides)
    return output


class FakeResponses:
    def __init__(self, outputs: list[dict[str, Any]] | Callable[[], dict[str, Any]]) -> None:
        self._outputs = outputs
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if callable(self._outputs):
            output = self._outputs()
        else:
            output = self._outputs[min(len(self.calls), len(self._outputs)) - 1]
        citation = SimpleNamespace(type="url_citation", title="Cited", url="https://news.example/item")
        return SimpleNamespace(
            output_text=json.dumps(output),
            output=[SimpleNamespace(content=[SimpleNamespace(annotations=[citation])])],
            usage=SimpleNamespace(input_tokens=100, output_tokens=50),
        )


class FakeOpenAI:
    def __init__(self, outputs: list[dict[str, Any]] | Callable[[], dict[str, Any]]) -> None:
        self.responses = FakeResponses(outputs)


def data_api_client(profiles: dict[str, dict[str, Any]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/recipients/top":
            return httpx.Response(
                200,
                json={
                    "recipients": [
                        {"recipientId": key, "name": value["name"]} for key, value in profiles.items()
                    ]
                },
            )
        recipient_id = request.url.path.rsplit("/", 1)[-1]
        if recipient_id in profiles:
            return httpx.Response(200, json=profiles[recipient_id])
        return httpx.Response(404, json={"detail": "Recipient not found."})

    return httpx.Client(base_url="http://data-api.test", transport=httpx.MockTransport(handler))


@pytest.fixture
def make_beacon(tmp_path: Path) -> Callable[..., tuple[Beacon, FakeOpenAI]]:
    created: list[Beacon] = []

    def factory(
        outputs: list[dict[str, Any]] | Callable[[], dict[str, Any]] | None = None,
        *,
        visitor_daily: int = 10,
        per_client_daily: int = 3,
        enabled: bool = True,
    ) -> tuple[Beacon, FakeOpenAI]:
        fake = FakeOpenAI(outputs or [model_output()])
        generator = (
            InsightGenerator(fake, model="test-model", web_search_tool="web_search", ledger=None)
            if enabled
            else None
        )
        beacon = Beacon(
            store=Store(tmp_path / f"beacon-{len(created)}.sqlite3"),
            generator=generator,
            data_api=data_api_client(
                {
                    "rec-org": ORG_PROFILE,
                    "rec-person": PERSON_PROFILE,
                    "rec-batch": {**ORG_PROFILE, "recipientId": "rec-batch", "isAggregate": True},
                }
            ),
            limits=Limits(
                visitor_daily=visitor_daily,
                per_client_daily=per_client_daily,
                max_age=timedelta(days=180),
            ),
        )
        created.append(beacon)
        return beacon, fake

    return factory
