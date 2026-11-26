"""Environment configuration for Maple Beacon."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Bump when the prompt or output rules change, so cached insights made under
# older rules can be identified and regenerated.
PROMPT_VERSION = "5"


def _int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    data_api_url: str
    database_path: Path
    openai_model: str
    openai_web_search_tool: str
    daily_generation_limit: int
    per_client_daily_limit: int
    insight_max_age_days: int
    sec_user_agent: str | None
    sec_cache_dir: Path
    trusted_proxies: frozenset[str]

    @classmethod
    def from_environment(cls) -> Settings:
        data_dir = Path(os.environ.get("BEACON_DATA_DIR", "/srv/maple-beacon/data"))
        return cls(
            data_api_url=os.environ.get(
                "BEACON_DATA_API_URL", "http://127.0.0.1:8000"
            ).rstrip("/"),
            database_path=Path(
                os.environ.get("BEACON_DB_PATH", str(data_dir / "beacon.sqlite3"))
            ),
            openai_model=os.environ.get("BEACON_OPENAI_MODEL", "gpt-5-mini"),
            openai_web_search_tool=os.environ.get(
                "BEACON_OPENAI_WEB_SEARCH_TOOL", "web_search"
            ),
            daily_generation_limit=_int("BEACON_DAILY_GENERATION_LIMIT", 50),
            per_client_daily_limit=_int("BEACON_PER_CLIENT_DAILY_LIMIT", 3),
            insight_max_age_days=_int("BEACON_INSIGHT_MAX_AGE_DAYS", 180),
            # SEC EDGAR requires a descriptive User-Agent with contact details.
            # Without one, structured financials are skipped.
            sec_user_agent=os.environ.get("BEACON_SEC_USER_AGENT") or None,
            sec_cache_dir=Path(
                os.environ.get("BEACON_SEC_CACHE_DIR", str(data_dir / "sec-cache"))
            ),
            # Only these peers may set visitor IP headers (Nginx on loopback).
            trusted_proxies=frozenset(
                item.strip()
                for item in os.environ.get(
                    "BEACON_TRUSTED_PROXIES", "127.0.0.1,::1"
                ).split(",")
                if item.strip()
            ),
        )
