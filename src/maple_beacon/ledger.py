"""Structured financials for public companies from SEC EDGAR.

EDGAR's XBRL API is free, official and updated as filings arrive. It covers
companies that file with the SEC, including many Canadian companies listed in
the United States (annual reports on Form 40-F or 20-F, usually under IFRS).
Companies listed only in Canada are not covered; Beacon then relies on the
labelled AI web search instead.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
TICKER_CACHE_SECONDS = 24 * 60 * 60
ANNUAL_FORMS = frozenset({"10-K", "20-F", "40-F", "10-K/A", "20-F/A", "40-F/A"})
YEARS = 5

# (label, (taxonomy, concept) pairs in preference order, is_duration)
METRICS = (
    (
        "Revenue",
        (
            ("us-gaap", "Revenues"),
            ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "SalesRevenueNet"),
            ("ifrs-full", "Revenue"),
        ),
        True,
    ),
    (
        "Net income",
        (("us-gaap", "NetIncomeLoss"), ("ifrs-full", "ProfitLoss")),
        True,
    ),
    (
        "Total assets",
        (("us-gaap", "Assets"), ("ifrs-full", "Assets")),
        False,
    ),
)


@dataclass(frozen=True)
class Company:
    cik: int
    ticker: str
    title: str


class Ledger:
    def __init__(
        self,
        *,
        user_agent: str | None,
        cache_dir: Path,
        client: httpx.Client | None = None,
    ) -> None:
        self.enabled = bool(user_agent)
        self._cache_dir = cache_dir
        self._client = client or httpx.Client(
            headers={"User-Agent": user_agent or "", "Accept-Encoding": "gzip"},
            timeout=20,
        )

    def _tickers(self) -> dict[str, Company]:
        cache = self._cache_dir / "company_tickers.json"
        if cache.is_file() and time.time() - cache.stat().st_mtime < TICKER_CACHE_SECONDS:
            raw = json.loads(cache.read_text(encoding="utf-8"))
        else:
            response = self._client.get(TICKERS_URL)
            response.raise_for_status()
            raw = response.json()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(raw), encoding="utf-8")
        return {
            str(item["ticker"]).upper(): Company(
                cik=int(item["cik_str"]), ticker=str(item["ticker"]).upper(), title=str(item["title"])
            )
            for item in raw.values()
        }

    def company(self, ticker: str) -> Company | None:
        if not self.enabled or not ticker:
            return None
        # EDGAR uses dashes for share classes (BRK-B); exchanges often use dots.
        normalized = ticker.strip().upper().replace(".", "-")
        return self._tickers().get(normalized)

    def financials(self, ticker: str) -> dict[str, Any] | None:
        """Annual figures for the last few fiscal years, or None if unavailable."""
        company = self.company(ticker)
        if company is None:
            return None
        response = self._client.get(FACTS_URL.format(cik=company.cik))
        if response.status_code == 404:
            return None
        response.raise_for_status()
        facts = response.json().get("facts", {})

        metrics = []
        for label, concepts, is_duration in METRICS:
            series = _annual_series(facts, concepts, is_duration=is_duration)
            if series:
                metrics.append({"label": label, **series})
        if not metrics:
            return None
        return {
            "source": "SEC EDGAR",
            "sourceUrl": (
                "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                f"&CIK={company.cik:010d}&type=10-K"
            ),
            "cik": company.cik,
            "ticker": company.ticker,
            "companyName": company.title,
            "metrics": metrics,
        }


def _annual_series(
    facts: dict[str, Any],
    concepts: tuple[tuple[str, str], ...],
    *,
    is_duration: bool,
) -> dict[str, Any] | None:
    for taxonomy, concept in concepts:
        units = facts.get(taxonomy, {}).get(concept, {}).get("units", {})
        for unit, entries in units.items():
            by_end: dict[str, dict[str, Any]] = {}
            for entry in entries:
                if entry.get("form") not in ANNUAL_FORMS or "end" not in entry:
                    continue
                if is_duration:
                    if "start" not in entry:
                        continue
                    days = (
                        date.fromisoformat(entry["end"]) - date.fromisoformat(entry["start"])
                    ).days
                    if not 350 <= days <= 380:
                        continue
                current = by_end.get(entry["end"])
                if current is None or entry.get("filed", "") > current.get("filed", ""):
                    by_end[entry["end"]] = entry
            if by_end:
                latest = sorted(by_end.values(), key=lambda item: item["end"])[-YEARS:]
                return {
                    "concept": f"{taxonomy}:{concept}",
                    "unit": unit,
                    "values": [
                        {"periodEnd": item["end"], "value": float(item["val"])}
                        for item in latest
                    ],
                }
    return None
