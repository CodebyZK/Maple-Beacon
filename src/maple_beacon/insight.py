"""Generate a labelled insight about one grant recipient with OpenAI.

The government data is the ground truth and is passed in as facts. The model
adds web context, and its output is post-processed so the safety rules hold
even when the model ignores the prompt:

* A person gets a web-sourced summary only when the model confirms that a
  cited source matches their name, location and funded activity. Otherwise
  only an estimated category, with a confidence, is kept.
* Organizations never get a person category.
* Financial highlights and a ticker are kept only with sources.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol
from urllib.parse import urlparse

from maple_beacon.ledger import Ledger
from maple_beacon.verify import (
    PageFetcher,
    names_match,
    summary_within_person_limits,
    verify_person,
)

UNVERIFIED_PERSON_EVIDENCE = (
    "No cited page could be verified to name this person together with their "
    "location or institution, so no web summary is shown."
)

PERSON_CATEGORIES = (
    "student",
    "researcher",
    "entrepreneur",
    "artist",
    "farmer",
    "other",
    "not_applicable",
)

_STRING = {"type": "string"}
_SOURCE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "url", "publisher", "note"],
    "properties": {
        "title": _STRING,
        "url": _STRING,
        "publisher": _STRING,
        "note": _STRING,
    },
}

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "identity_confirmed",
        "identity_evidence",
        "summary",
        "summary_source_urls",
        "funding_insights",
        "person_category",
        "public_company",
        "financial_highlights",
        "sources",
        "caveats",
    ],
    "properties": {
        "identity_confirmed": {"type": "boolean"},
        "identity_evidence": _STRING,
        "summary": _STRING,
        "summary_source_urls": {"type": "array", "items": _STRING},
        "funding_insights": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["insight", "basis"],
                "properties": {"insight": _STRING, "basis": _STRING},
            },
        },
        "person_category": {
            "type": "object",
            "additionalProperties": False,
            "required": ["category", "confidence", "reasoning"],
            "properties": {
                "category": {"type": "string", "enum": list(PERSON_CATEGORIES)},
                "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
                "reasoning": _STRING,
            },
        },
        "public_company": {
            "type": "object",
            "additionalProperties": False,
            "required": ["is_public", "ticker", "exchange", "confidence"],
            "properties": {
                "is_public": {"type": "boolean"},
                "ticker": _STRING,
                "exchange": _STRING,
                "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
            },
        },
        "financial_highlights": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "value", "period", "source_url"],
                "properties": {
                    "label": _STRING,
                    "value": _STRING,
                    "period": _STRING,
                    "source_url": _STRING,
                },
            },
        },
        "sources": {"type": "array", "items": _SOURCE},
        "caveats": {"type": "array", "items": _STRING},
    },
}

INSTRUCTIONS = """\
You research recipients of Canadian federal grants and contributions for a
public transparency website. Accuracy matters more than completeness.

You are given FACTS from the Government of Canada's proactive disclosure data.
Treat them as correct. Use web search for context about the recipient.

Rules:
1. Never state anything as fact that neither the FACTS nor a cited source
   supports. Do not speculate about wrongdoing, motives, politics or
   connections between people. Use neutral language.
2. funding_insights explain plausibly why the recipient received this funding,
   based on the programs, departments, agreement titles and descriptions in
   FACTS (for example "The program funds clean-technology manufacturing, which
   matches the company's battery plant"). Say "likely" where it is inference.
   Each basis names the FACT or source it rests on.
3. If the recipient is an ORGANIZATION: write a 2-3 sentence summary (at most
   70 words) of what it is and does. Set identity_confirmed to true only if a cited source
   clearly refers to this organization. person_category.category must be
   "not_applicable" with confidence 0. If it is publicly traded, set
   public_company with its primary ticker and exchange; otherwise is_public
   false and empty strings. financial_highlights may list headline figures
   (revenue, market capitalization, employees) only with a source_url.
4. If the recipient is a PERSON: they are probably a private individual.
   Set identity_confirmed to true ONLY if a cited source matches their name
   AND their city or province AND the funded activity (for example the same
   research field or business). If confirmed, the summary may state only
   their public professional role, institution and field, in 1-2 sentences,
   referring to them by the name in FACTS. If not confirmed, the summary must
   be an empty string and sources must be empty.
   For a person, never name or describe any other individual (supervisors,
   colleagues, family, co-founders), and never include nicknames, preferred
   names, photos, home address, contact details, age, health, family,
   education history beyond the funded program, or social media. Apply the
   same limits to identity_evidence, funding_insights and caveats.
   Always estimate person_category from the FACTS (programs, departments,
   affiliation) with an honest confidence from 0 to 100 and one sentence of
   reasoning. public_company.is_public must be false and
   financial_highlights empty.
5. identity_evidence is one sentence explaining what matched, or why nothing
   matched.
6. caveats list important limitations (for example "Several organizations
   share this name").
7. sources are the articles and pages a reader can open to check the
   summary: each with its exact title, URL, publisher (the site or
   organization, for example "CBC News" or "Government of Canada") and a
   one-sentence note on what that page says. Prefer news articles, official
   announcements and the organization's own site. summary_source_urls lists
   the URLs from sources that support the summary.
8. Write every text field as plain prose: no markdown, no links and no
   inline citations. Put every URL in sources instead.
9. Readers never see the word FACTS. When referring to it, say "the
   Government of Canada data".
10. Be brief: at most 3 funding_insights (each under 30 words, basis under 15
    words), at most 4 sources (notes under 20 words), at most 2 caveats, and
    at most 3 financial_highlights. One web search is usually enough.
"""

# Hard limits applied after the model answers, so a long answer cannot
# inflate what is stored or shown.
MAX_INSIGHTS = 3
MAX_SOURCES = 4
MAX_CAVEATS = 2
MAX_HIGHLIGHTS = 3


# Facts sent per request: enough to explain the funding, small enough to keep
# prompts short.
FACT_AGREEMENTS = 5
FACT_DESCRIPTION_CHARS = 120


class ResponsesClient(Protocol):
    """The subset of ``openai.OpenAI`` that Beacon uses."""

    @property
    def responses(self) -> Any: ...


def _money(value: float) -> str:
    return f"${value:,.0f}"


def facts_for_prompt(profile: dict[str, Any]) -> str:
    """A compact, factual description of the recipient from the Data API."""
    lines = [
        f"Recipient name: {profile['name']}",
        f"Recipient kind: {'PERSON' if profile['isPerson'] else 'ORGANIZATION'}",
    ]
    if profile.get("otherNames"):
        lines.append(f"Also published as: {'; '.join(profile['otherNames'])}")
    if profile.get("recipientTypeLabel"):
        lines.append(f"Government recipient type: {profile['recipientTypeLabel']}")
    if profile.get("affiliation"):
        lines.append(
            "Grants are filed under the business number of: "
            f"{profile['affiliation']['name']}"
        )
    locations = [
        ", ".join(part for part in (item.get("city"), item.get("province")) if part)
        for item in profile.get("locations", [])
    ]
    if locations:
        lines.append(f"Locations: {'; '.join(location for location in locations if location)}")
    lines.append(
        f"Total federal funding: {_money(profile['totalFunding'])} across "
        f"{profile['agreementCount']} agreements"
        + (
            f", {profile['firstAgreementStart']} to {profile['lastAgreementStart']}"
            if profile.get("firstAgreementStart")
            else ""
        )
    )
    for heading, key in (("Departments", "departments"), ("Programs", "programs")):
        items = profile.get(key) or []
        if items:
            lines.append(
                f"{heading}: "
                + "; ".join(f"{item['name']} ({_money(item['value'])})" for item in items)
            )
    lines.append("Largest agreements:")
    for agreement in profile.get("largestAgreements", [])[:FACT_AGREEMENTS]:
        description = (agreement.get("description") or "").strip()
        if len(description) > FACT_DESCRIPTION_CHARS:
            description = description[: FACT_DESCRIPTION_CHARS - 3] + "..."
        lines.append(
            f"- {_money(agreement['agreement_value'])}, "
            f"{agreement.get('agreement_start_date') or 'undated'}: "
            f"{agreement['agreement_title']} "
            f"[{agreement.get('program_name') or 'no program'}; {agreement['department']}]"
            + (f" {description}" if description else "")
        )
    return "\n".join(lines)


def _citations(response: Any) -> list[dict[str, str]]:
    """URL citations attached to the response by the web search tool."""
    found: list[dict[str, str]] = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            for annotation in getattr(content, "annotations", None) or []:
                if getattr(annotation, "type", None) == "url_citation":
                    found.append(
                        {
                            "title": str(getattr(annotation, "title", "") or ""),
                            "url": str(getattr(annotation, "url", "") or ""),
                            "publisher": "",
                            "note": "",
                        }
                    )
    return found


def _publisher_from_url(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host.removeprefix("www.")


def _dedupe_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep http(s) sources once each; the model's own entries come first."""
    unique: dict[str, dict[str, str]] = {}
    for source in sources:
        url = str(source.get("url", "")).strip()
        if not url.startswith(("https://", "http://")):
            continue
        entry = {
            "title": str(source.get("title", "")).strip() or url,
            "url": url,
            "publisher": str(source.get("publisher", "")).strip() or _publisher_from_url(url),
            "note": str(source.get("note", "")).strip(),
        }
        if url not in unique:
            unique[url] = entry
        elif not unique[url]["note"] and entry["note"]:
            unique[url]["note"] = entry["note"]
    return list(unique.values())


_CITATION_IN_PARENTHESES = re.compile(r"\s*\(\s*\[[^\]]*\]\([^)]*\)\s*\)")
_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def plain_text(value: str) -> str:
    """Remove inline markdown links the model sometimes adds to prose.

    Sources are listed separately, and Atlas renders text literally, so
    "([site](url))" would otherwise show as raw brackets.
    """
    text = _CITATION_IN_PARENTHESES.sub("", value)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    # Readers never see the prompt's internal label for the government data.
    text = re.sub(r"\bThe FACTS\b", "The Government of Canada data", text)
    text = re.sub(r"\b(?:the )?FACTS\b", "the Government of Canada data", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _clean_text_fields(result: dict[str, Any]) -> None:
    for key in ("summary", "identity_evidence"):
        result[key] = plain_text(result[key])
    result["caveats"] = [plain_text(item) for item in result["caveats"]]
    result["person_category"]["reasoning"] = plain_text(result["person_category"]["reasoning"])
    for item in result["funding_insights"]:
        item["insight"] = plain_text(item["insight"])
        item["basis"] = plain_text(item["basis"])
    for source in result.get("sources", []):
        source["title"] = plain_text(str(source.get("title", "")))
        source["note"] = plain_text(str(source.get("note", "")))


def apply_rules(raw: dict[str, Any], *, is_person: bool) -> dict[str, Any]:
    """Enforce Beacon's publication rules on model output."""
    result = json.loads(json.dumps(raw))
    _clean_text_fields(result)
    result["sources"] = _dedupe_sources(result.get("sources", []))
    category = result["person_category"]
    known_urls = {source["url"] for source in result["sources"]}
    result["summary_source_urls"] = [
        url for url in dict.fromkeys(result.get("summary_source_urls", [])) if url in known_urls
    ]
    category["confidence"] = max(0, min(100, int(category["confidence"])))

    result["financial_highlights"] = [
        item
        for item in result.get("financial_highlights", [])
        if str(item.get("source_url", "")).strip() in known_urls
    ]

    if is_person:
        confirmed = bool(result["identity_confirmed"]) and bool(result["sources"])
        result["identity_confirmed"] = confirmed
        if not confirmed:
            result["summary"] = ""
            result["sources"] = []
            result["summary_source_urls"] = []
        if category["category"] == "not_applicable":
            category.update(category="other", confidence=min(category["confidence"], 30))
        result["public_company"] = {
            "is_public": False,
            "ticker": "",
            "exchange": "",
            "confidence": 0,
        }
        result["financial_highlights"] = []
    else:
        result["person_category"] = {
            "category": "not_applicable",
            "confidence": 0,
            "reasoning": "",
        }
        if not result["sources"]:
            result["identity_confirmed"] = False
            result["public_company"]["is_public"] = False
            result["financial_highlights"] = []
        if not result["public_company"]["is_public"]:
            result["public_company"].update(ticker="", exchange="", confidence=0)
    _apply_length_limits(result)
    return result


def _apply_length_limits(result: dict[str, Any]) -> None:
    """Keep stored answers short whatever the model returned.

    Sources that support the summary are kept first; highlights stay only if
    their source survives the cut.
    """
    result["funding_insights"] = result["funding_insights"][:MAX_INSIGHTS]
    result["caveats"] = result["caveats"][:MAX_CAVEATS]
    summary_urls = set(result["summary_source_urls"])
    ordered = sorted(result["sources"], key=lambda source: source["url"] not in summary_urls)
    result["sources"] = ordered[:MAX_SOURCES]
    kept = {source["url"] for source in result["sources"]}
    result["summary_source_urls"] = [url for url in result["summary_source_urls"] if url in kept]
    result["financial_highlights"] = [
        item for item in result["financial_highlights"] if item["source_url"].strip() in kept
    ][:MAX_HIGHLIGHTS]


class InsightGenerator:
    def __init__(
        self,
        client: ResponsesClient,
        *,
        model: str,
        web_search_tool: str,
        ledger: Ledger | None,
        fetch_page: PageFetcher | None = None,
        search_context: str = "low",
        reasoning_effort: str = "low",
        max_output_tokens: int = 1600,
        max_searches: int = 2,
    ) -> None:
        self._max_searches = max_searches
        self._search_context = search_context
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens
        self._client = client
        self._model = model
        self._web_search_tool = web_search_tool
        self._ledger = ledger
        # Without a fetcher, person summaries cannot be verified and are
        # never published (fail closed).
        self._fetch_page = fetch_page

    @property
    def model(self) -> str:
        return self._model

    def _verify_person(self, result: dict[str, Any], profile: dict[str, Any]) -> None:
        """Keep a person's summary only if Beacon itself verified a cited page."""
        verified_url = None
        if (
            result["identity_confirmed"]
            and result["summary"]
            and summary_within_person_limits(result["summary"])
            and self._fetch_page is not None
        ):
            candidates = result["summary_source_urls"] or [
                source["url"] for source in result["sources"]
            ]
            verified_url = verify_person(profile, candidates, self._fetch_page)
        if verified_url is None:
            result.update(
                identity_confirmed=False,
                identity_evidence=UNVERIFIED_PERSON_EVIDENCE,
                summary="",
                summary_source_urls=[],
                sources=[],
            )
            return
        supporting = set(result["summary_source_urls"]) | {verified_url}
        result["sources"] = [
            source for source in result["sources"] if source["url"] in supporting
        ]
        result["summary_source_urls"] = [
            source["url"] for source in result["sources"]
        ]

    def generate(self, profile: dict[str, Any]) -> dict[str, Any]:
        tool: dict[str, Any] = {"type": self._web_search_tool}
        if self._search_context:
            tool["search_context_size"] = self._search_context
        options: dict[str, Any] = {"max_output_tokens": self._max_output_tokens}
        if self._max_searches > 0:
            options["max_tool_calls"] = self._max_searches
        if self._reasoning_effort:
            options["reasoning"] = {"effort": self._reasoning_effort}
        # The fixed instructions come first so OpenAI's prompt caching can
        # reuse them across recipients.
        response = self._client.responses.create(
            model=self._model,
            instructions=INSTRUCTIONS,
            input=f"FACTS\n{facts_for_prompt(profile)}",
            tools=[tool],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "beacon_insight",
                    "schema": OUTPUT_SCHEMA,
                    "strict": True,
                }
            },
            **options,
        )
        if getattr(response, "status", "completed") == "incomplete":
            raise RuntimeError(
                "OpenAI stopped before finishing (max_output_tokens reached); "
                "raise BEACON_OPENAI_MAX_OUTPUT_TOKENS"
            )
        raw = json.loads(response.output_text)
        raw["sources"] = [*raw.get("sources", []), *_citations(response)]
        result = apply_rules(raw, is_person=bool(profile["isPerson"]))
        if profile["isPerson"]:
            self._verify_person(result, profile)

        result["structured_financials"] = None
        company = result["public_company"]
        if self._ledger is not None and company["is_public"] and company["ticker"]:
            try:
                financials = self._ledger.financials(company["ticker"])
            except Exception as error:  # noqa: BLE001 - financials are optional
                financials = None
                result["caveats"].append(f"Structured financials unavailable: {error}")
            if financials and names_match(str(profile["name"]), financials["companyName"]):
                result["structured_financials"] = financials
            elif financials:
                result["caveats"].append(
                    f"SEC filings for ticker {company['ticker']} belong to "
                    f"{financials['companyName']}, which does not clearly match this "
                    "recipient, so its figures are not shown."
                )

        usage = getattr(response, "usage", None)
        input_details = getattr(usage, "input_tokens_details", None)
        result["usage"] = {
            "input_tokens": getattr(usage, "input_tokens", None),
            "cached_input_tokens": getattr(input_details, "cached_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "web_searches": sum(
                1
                for item in getattr(response, "output", None) or []
                if getattr(item, "type", "") == "web_search_call"
            ),
        }
        return result
