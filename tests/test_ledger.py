from pathlib import Path

import httpx

from maple_beacon.ledger import Ledger


def _entry(end: str, value: float, *, start: str | None, form: str = "10-K", filed: str = "2025-02-01") -> dict:
    entry = {"end": end, "val": value, "form": form, "filed": filed}
    if start:
        entry["start"] = start
    return entry


FACTS = {
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        _entry("2023-12-31", 90.0, start="2023-01-01", filed="2024-02-01"),
                        _entry("2023-12-31", 95.0, start="2023-01-01", filed="2025-02-01"),
                        _entry("2024-12-31", 120.0, start="2024-01-01"),
                        _entry("2024-09-30", 30.0, start="2024-07-01", form="10-Q"),
                        _entry("2024-12-31", 40.0, start="2024-10-01"),
                    ]
                }
            },
            "Assets": {"units": {"USD": [_entry("2024-12-31", 500.0, start=None)]}},
        },
        "ifrs-full": {
            "ProfitLoss": {"units": {"CAD": [_entry("2024-12-31", 7.0, start="2024-01-01", form="40-F")]}}
        },
    }
}

TICKERS = {"0": {"cik_str": 1234, "ticker": "BRK-B", "title": "Example Holdings"}}


def _ledger(tmp_path: Path, *, user_agent: str | None = "Maple Beacon test@example.test") -> tuple[Ledger, list[str]]:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json=TICKERS)
        if request.url.path.endswith("CIK0000001234.json"):
            return httpx.Response(200, json=FACTS)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Ledger(user_agent=user_agent, cache_dir=tmp_path, client=client), requested


def test_annual_financials_use_latest_filing_and_skip_quarters(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path)

    result = ledger.financials("brk.b")

    assert result is not None
    assert result["cik"] == 1234
    assert result["ticker"] == "BRK-B"
    metrics = {metric["label"]: metric for metric in result["metrics"]}
    assert metrics["Revenue"]["values"] == [
        {"periodEnd": "2023-12-31", "value": 95.0},
        {"periodEnd": "2024-12-31", "value": 120.0},
    ]
    assert metrics["Net income"]["concept"] == "ifrs-full:ProfitLoss"
    assert metrics["Net income"]["unit"] == "CAD"
    assert metrics["Total assets"]["values"] == [{"periodEnd": "2024-12-31", "value": 500.0}]


def test_ticker_list_is_cached(tmp_path: Path) -> None:
    ledger, requested = _ledger(tmp_path)

    ledger.company("BRK-B")
    ledger.company("BRK-B")

    assert sum(url.endswith("company_tickers.json") for url in requested) == 1


def test_unknown_ticker_and_disabled_ledger_return_none(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path)
    disabled, requested = _ledger(tmp_path, user_agent=None)

    assert ledger.financials("NOPE") is None
    assert disabled.financials("BRK-B") is None
    assert requested == []
