"""Code-level checks that do not trust the model's own claims.

A person's web summary is published only when Beacon itself fetches one of
the cited pages and finds the person's full name together with their city,
province or institution on it. Anything that cannot be verified fails
closed: no summary and no sources.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

MAX_PAGE_BYTES = 1_500_000
MAX_REDIRECTS = 3
MAX_PAGES = 3
PERSON_SUMMARY_MAX_CHARS = 320
PERSON_SUMMARY_MAX_SENTENCES = 2

PROVINCE_NAMES = {
    "AB": "alberta",
    "BC": "british columbia",
    "MB": "manitoba",
    "NB": "new brunswick",
    "NL": "newfoundland",
    "NS": "nova scotia",
    "NT": "northwest territories",
    "NU": "nunavut",
    "ON": "ontario",
    "PE": "prince edward island",
    "QC": "quebec",
    "SK": "saskatchewan",
    "YT": "yukon",
}

_TAGS = re.compile(r"<(script|style)\b.*?</\1>|<[^>]+>", re.IGNORECASE | re.DOTALL)
_NON_WORD = re.compile(r"[^a-z0-9]+")

PageFetcher = Callable[[str], str | None]


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(character for character in decomposed if not unicodedata.combining(character))
    return " " + _NON_WORD.sub(" ", plain.casefold()).strip() + " "


def _is_public_host(host: str) -> bool:
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, 443)}
    except OSError:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        if not ip.is_global:
            return False
    return bool(addresses)


def fetch_page_text(
    url: str,
    *,
    client: httpx.Client,
    is_public_host: Callable[[str], bool] = _is_public_host,
) -> str | None:
    """Fetch an https page's text, refusing private hosts and large bodies."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlparse(current)
        if parsed.scheme != "https" or not parsed.hostname or not is_public_host(parsed.hostname):
            return None
        try:
            with client.stream("GET", current, follow_redirects=False, timeout=10) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        return None
                    current = urljoin(current, location)
                    continue
                if response.status_code != 200:
                    return None
                content_type = response.headers.get("content-type", "")
                if "html" not in content_type and "text/plain" not in content_type:
                    return None
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_PAGE_BYTES:
                        break
                text = body.decode(response.encoding or "utf-8", errors="replace")
                return _TAGS.sub(" ", text)
        except httpx.HTTPError:
            return None
    return None


def person_name_parts(name: str) -> list[str]:
    """Name tokens to look for: "Hu, Zhiying" -> ["hu", "zhiying"]."""
    return [token for token in normalize(name.replace(",", " ")).split() if len(token) >= 2]


def context_terms(profile: dict[str, Any]) -> list[str]:
    terms: set[str] = set()
    for location in profile.get("locations", []):
        if location.get("city"):
            terms.add(normalize(str(location["city"])).strip())
        province = PROVINCE_NAMES.get(str(location.get("province") or ""))
        if province:
            terms.add(province)
    affiliation = (profile.get("affiliation") or {}).get("name")
    if affiliation:
        terms.add(normalize(str(affiliation)).strip())
    return sorted(term for term in terms if len(term) >= 3)


def page_matches_person(page_text: str, profile: dict[str, Any]) -> bool:
    text = normalize(page_text)
    names = person_name_parts(str(profile["name"]))
    if len(names) < 2 or not all(f" {part} " in text for part in names):
        return False
    return any(f" {term} " in text for term in context_terms(profile))


def summary_within_person_limits(summary: str) -> bool:
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", summary.strip()) if part]
    return (
        len(summary) <= PERSON_SUMMARY_MAX_CHARS
        and len(sentences) <= PERSON_SUMMARY_MAX_SENTENCES
    )


def verify_person(
    profile: dict[str, Any],
    candidate_urls: Iterable[str],
    fetch: PageFetcher,
) -> str | None:
    """Return the first candidate URL whose page matches the person, if any."""
    for url in list(dict.fromkeys(candidate_urls))[:MAX_PAGES]:
        text = fetch(url)
        if text and page_matches_person(text, profile):
            return url
    return None


def names_match(recipient_name: str, company_name: str) -> bool:
    """Loose check that an SEC company is the same organization."""
    stop = {"inc", "ltd", "limited", "corp", "corporation", "co", "company", "plc", "the", "and", "of"}
    left = {token for token in normalize(recipient_name.split("|", 1)[0]).split() if token not in stop}
    right = {token for token in normalize(company_name).split() if token not in stop}
    if not left or not right:
        return False
    return len(left & right) / min(len(left), len(right)) >= 0.6
