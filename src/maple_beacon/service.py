"""Cache-first orchestration: serve cached insights, generate only when needed."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from maple_beacon.config import PROMPT_VERSION
from maple_beacon.insight import InsightGenerator
from maple_beacon.store import InsightRow, Store

LOGGER = logging.getLogger(__name__)

LABEL = (
    "AI-generated with web search. It may be incomplete or wrong; check the "
    "sources. Funding figures come from Government of Canada data."
)


@dataclass(frozen=True)
class Limits:
    visitor_daily: int
    per_client_daily: int
    max_age: timedelta


class Beacon:
    def __init__(
        self,
        *,
        store: Store,
        generator: InsightGenerator | None,
        data_api: httpx.Client,
        limits: Limits,
    ) -> None:
        self.store = store
        self.generator = generator
        self._data_api = data_api
        self._limits = limits

    def profile(self, recipient_id: str) -> dict[str, Any] | None:
        response = self._data_api.get(f"/v1/recipients/{recipient_id}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    def top_recipients(self, *, limit: int, include_people: bool) -> list[dict[str, Any]]:
        response = self._data_api.get(
            "/v1/recipients/top",
            params={"limit": limit, "include_people": include_people},
        )
        response.raise_for_status()
        return response.json()["recipients"]

    def is_fresh(self, row: InsightRow | None, now: datetime | None = None) -> bool:
        return (
            row is not None
            and row.payload is not None
            and row.prompt_version == PROMPT_VERSION
            and row.completed_at is not None
            and (now or datetime.now(UTC)) - row.completed_at <= self._limits.max_age
        )

    def describe(self, recipient_id: str) -> dict[str, Any]:
        row = self.store.get(recipient_id)
        if row is None:
            status = "none"
        elif row.status == "pending" and not row.is_stale_pending():
            status = "pending"
        elif row.payload is not None:
            status = "ready"
        else:
            status = "failed"
        return {
            "recipientId": recipient_id,
            "status": status,
            "insight": row.payload if row else None,
            "generatedAt": (
                row.completed_at.isoformat().replace("+00:00", "Z")
                if row and row.completed_at and row.payload
                else None
            ),
            "model": row.model if row else None,
            "stale": bool(row and row.payload and not self.is_fresh(row)),
            "canGenerate": self.generator is not None
            and status != "pending"
            and not self.is_fresh(row),
            "label": LABEL,
        }

    def request(
        self,
        recipient_id: str,
        *,
        origin: str,
        client_hash: str | None,
        limit: int | None = None,
    ) -> tuple[str, str | None]:
        """Claim a generation: ``(outcome, token)``.

        The outcome is ``fresh`` when the cache already answers.
        """
        if self.generator is None:
            return "disabled", None
        if self.is_fresh(self.store.get(recipient_id)):
            return "fresh", None
        return self.store.try_start(
            recipient_id,
            origin=origin,
            client_hash=client_hash,
            global_limit=limit if limit is not None else self._limits.visitor_daily,
            client_limit=self._limits.per_client_daily if origin == "visitor" else None,
        )

    def run(self, recipient_id: str, profile: dict[str, Any], token: str) -> None:
        """Generate and store an insight for a claimed recipient."""
        assert self.generator is not None
        try:
            payload = self.generator.generate(profile)
        except Exception as error:  # noqa: BLE001 - record any failure
            LOGGER.exception("Insight generation failed for %s", recipient_id)
            self.store.fail(recipient_id, f"{type(error).__name__}: {error}", token=token)
            return
        payload["recipient_name"] = profile["name"]
        payload["is_person"] = bool(profile["isPerson"])
        self.store.complete(
            recipient_id,
            payload,
            token=token,
            model=self.generator.model,
            prompt_version=PROMPT_VERSION,
            dataset_version=str(profile.get("dataset", {}).get("retrievedAt") or ""),
        )
