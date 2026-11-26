"""HTTP API for Maple Beacon.

Runs on 127.0.0.1 behind Nginx, which proxies /api/beacon/ to it. The OpenAI
key stays on the server and is never sent to the browser.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Path as PathParameter, Request
from fastapi.responses import JSONResponse

from maple_beacon.config import Settings
from maple_beacon.insight import InsightGenerator
from maple_beacon.ledger import Ledger
from maple_beacon.service import Beacon, Limits
from maple_beacon.store import Store

LIMIT_MESSAGES = {
    "global_limit": "Beacon has reached today's limit for new summaries. Try again tomorrow.",
    "client_limit": "You have reached today's limit for new summaries. Try again tomorrow.",
}


def _client_secret(directory: Path) -> bytes:
    """A persistent secret so client hashes survive restarts but not the server."""
    path = directory / "client-hash.secret"
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secrets.token_bytes(32))
        os.chmod(path, 0o600)
    return path.read_bytes()


def client_address(request: Request) -> str:
    """The visitor's IP. Cloudflare sets CF-Connecting-IP on every request."""
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get(
        "x-forwarded-for", ""
    ).split(",")[0]
    return forwarded.strip() or (request.client.host if request.client else "unknown")


def client_hash(secret: bytes, address: str) -> str:
    """A daily-rotating, non-reversible visitor key. Raw IPs are never stored."""
    day = datetime.now(UTC).date().isoformat()
    return hashlib.sha256(secret + day.encode() + b"|" + address.encode()).hexdigest()


def build_beacon(settings: Settings) -> Beacon:
    generator = None
    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI

        ledger = Ledger(user_agent=settings.sec_user_agent, cache_dir=settings.sec_cache_dir)
        generator = InsightGenerator(
            OpenAI(),
            model=settings.openai_model,
            web_search_tool=settings.openai_web_search_tool,
            ledger=ledger if ledger.enabled else None,
        )
    return Beacon(
        store=Store(settings.database_path),
        generator=generator,
        data_api=httpx.Client(base_url=settings.data_api_url, timeout=30),
        limits=Limits(
            visitor_daily=settings.daily_generation_limit,
            per_client_daily=settings.per_client_daily_limit,
            max_age=timedelta(days=settings.insight_max_age_days),
        ),
    )


def create_app(beacon: Beacon | None = None, *, secret: bytes | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if beacon is None:
            settings = Settings.from_environment()
            app.state.beacon = build_beacon(settings)
            app.state.secret = _client_secret(settings.database_path.parent)
        else:
            app.state.beacon = beacon
            app.state.secret = secret or b"test-secret"
        yield
        if beacon is None:
            app.state.beacon.store.close()

    app = FastAPI(
        title="Maple Beacon",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        service: Beacon = request.app.state.beacon
        return {
            "status": "ok",
            "generationEnabled": service.generator is not None,
            "visitorGenerationsToday": service.store.generations_today("visitor"),
        }

    @app.get("/v1/insights/{recipient_id}")
    def get_insight(
        request: Request,
        recipient_id: str = PathParameter(max_length=100),
    ) -> dict[str, Any]:
        return request.app.state.beacon.describe(recipient_id)

    @app.post("/v1/insights/{recipient_id}")
    def request_insight(
        request: Request,
        background: BackgroundTasks,
        recipient_id: str = PathParameter(max_length=100),
    ) -> JSONResponse:
        service: Beacon = request.app.state.beacon
        if service.generator is None:
            raise HTTPException(status_code=503, detail="AI summaries are not enabled.")
        current = service.describe(recipient_id)
        if not current["canGenerate"]:
            return JSONResponse(current)
        profile = service.profile(recipient_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Recipient not found.")
        if profile.get("isAggregate"):
            raise HTTPException(
                status_code=422,
                detail="This entry groups many recipients, so it has no summary.",
            )

        outcome = service.request(
            recipient_id,
            origin="visitor",
            client_hash=client_hash(request.app.state.secret, client_address(request)),
        )
        if outcome in LIMIT_MESSAGES:
            raise HTTPException(status_code=429, detail=LIMIT_MESSAGES[outcome])
        if outcome == "started":
            background.add_task(service.run, recipient_id, profile)
        return JSONResponse(
            service.describe(recipient_id),
            status_code=202 if outcome == "started" else 200,
        )

    return app


app = create_app()
