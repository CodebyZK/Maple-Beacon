from datetime import UTC, datetime, timedelta

from conftest import model_output
from fastapi.testclient import TestClient

from maple_beacon.app import client_address, client_hash, create_app


def _client(beacon) -> TestClient:
    return TestClient(create_app(beacon))


def test_generates_once_then_serves_cache_to_everyone(make_beacon) -> None:
    beacon, fake = make_beacon()
    with _client(beacon) as client:
        assert client.get("/v1/insights/rec-org").json()["status"] == "none"

        first = client.post("/v1/insights/rec-org", headers={"CF-Connecting-IP": "1.1.1.1"})
        ready = client.get("/v1/insights/rec-org").json()
        second = client.post("/v1/insights/rec-org", headers={"CF-Connecting-IP": "2.2.2.2"})

    assert first.status_code == 202
    assert ready["status"] == "ready"
    assert ready["insight"]["summary"] == "A battery manufacturer."
    assert ready["insight"]["recipient_name"] == "Northvolt Batteries Inc."
    assert ready["model"] == "test-model"
    assert ready["canGenerate"] is False
    assert ready["label"].startswith("AI-generated")
    assert second.status_code == 200
    assert second.json()["status"] == "ready"
    assert len(fake.responses.calls) == 1


def test_per_client_daily_limit(make_beacon) -> None:
    beacon, fake = make_beacon(per_client_daily=1, outputs=lambda: model_output())
    with _client(beacon) as client:
        allowed = client.post("/v1/insights/rec-org", headers={"CF-Connecting-IP": "1.1.1.1"})
        blocked = client.post("/v1/insights/rec-person", headers={"CF-Connecting-IP": "1.1.1.1"})
        other_visitor = client.post("/v1/insights/rec-person", headers={"CF-Connecting-IP": "3.3.3.3"})

    assert allowed.status_code == 202
    assert blocked.status_code == 429
    assert "You have reached" in blocked.json()["detail"]
    assert other_visitor.status_code == 202


def test_global_daily_limit_ignores_batch_runs(make_beacon) -> None:
    beacon, _ = make_beacon(visitor_daily=1)
    outcome, token = beacon.request("rec-person", origin="batch", client_hash=None, limit=5)
    assert outcome == "started"
    with _client(beacon) as client:
        allowed = client.post("/v1/insights/rec-org", headers={"CF-Connecting-IP": "1.1.1.1"})
        beacon.store.fail("rec-person", "reset for test", token=token)
        blocked = client.post("/v1/insights/rec-person", headers={"CF-Connecting-IP": "4.4.4.4"})

    assert allowed.status_code == 202
    assert blocked.status_code == 429
    assert "Beacon has reached" in blocked.json()["detail"]


def test_unknown_recipient_does_not_use_quota(make_beacon) -> None:
    beacon, fake = make_beacon()
    with _client(beacon) as client:
        response = client.post("/v1/insights/missing")

    assert response.status_code == 404
    assert beacon.store.generations_today() == 0
    assert fake.responses.calls == []


def test_disabled_generation_still_serves_cache(make_beacon) -> None:
    beacon, _ = make_beacon(enabled=False)
    with _client(beacon) as client:
        health = client.get("/health").json()
        response = client.post("/v1/insights/rec-org")
        current = client.get("/v1/insights/rec-org").json()

    assert health["generationEnabled"] is False
    assert response.status_code == 503
    assert current["canGenerate"] is False


def test_failure_is_recorded_and_can_be_retried(make_beacon) -> None:
    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("upstream timeout")
        return model_output()

    beacon, _ = make_beacon(outputs=flaky)
    with _client(beacon) as client:
        client.post("/v1/insights/rec-org")
        failed = client.get("/v1/insights/rec-org").json()
        client.post("/v1/insights/rec-org")
        ready = client.get("/v1/insights/rec-org").json()

    assert failed["status"] == "failed"
    assert failed["canGenerate"] is True
    assert ready["status"] == "ready"


def test_person_insight_without_proof_is_category_only(make_beacon) -> None:
    beacon, _ = make_beacon(
        outputs=[
            model_output(
                identity_confirmed=False,
                summary="Should be removed.",
                person_category={"category": "researcher", "confidence": 64, "reasoning": "University affiliation."},
            )
        ]
    )
    with _client(beacon) as client:
        client.post("/v1/insights/rec-person")
        insight = client.get("/v1/insights/rec-person").json()["insight"]

    assert insight["is_person"] is True
    assert insight["summary"] == ""
    assert insight["sources"] == []
    assert insight["person_category"]["category"] == "researcher"
    assert insight["person_category"]["confidence"] == 64


def test_stale_insight_can_be_regenerated(make_beacon) -> None:
    beacon, fake = make_beacon(outputs=lambda: model_output())
    with _client(beacon) as client:
        client.post("/v1/insights/rec-org")
        row = beacon.store.get("rec-org")
        old = (datetime.now(UTC) - timedelta(days=400)).isoformat().replace("+00:00", "Z")
        with beacon.store._transaction() as connection:  # noqa: SLF001
            connection.execute("UPDATE insights SET completed_at = ? WHERE recipient_id = ?", (old, row.recipient_id))
        stale = client.get("/v1/insights/rec-org").json()
        again = client.post("/v1/insights/rec-org")

    assert stale["stale"] is True
    assert stale["canGenerate"] is True
    assert again.status_code == 202
    assert len(fake.responses.calls) == 2


def test_client_hash_rotates_secretly() -> None:
    assert client_hash(b"a", "1.1.1.1") != client_hash(b"b", "1.1.1.1")
    assert "1.1.1.1" not in client_hash(b"a", "1.1.1.1")


def _request(peer: str):
    class Client:
        host = peer

    class Request:
        headers = {"cf-connecting-ip": "9.9.9.9", "x-forwarded-for": "8.8.8.8, 7.7.7.7"}
        client = Client()

    return Request()


def test_client_address_trusts_headers_only_from_the_local_proxy() -> None:
    trusted = frozenset({"127.0.0.1"})

    assert client_address(_request("127.0.0.1"), trusted) == "9.9.9.9"
    assert client_address(_request("203.0.113.5"), trusted) == "203.0.113.5"


def test_spoofed_headers_from_untrusted_peers_share_one_limit(make_beacon) -> None:
    beacon, _ = make_beacon(per_client_daily=1, outputs=lambda: model_output())
    with TestClient(create_app(beacon, trusted_proxies=frozenset({"127.0.0.1"}))) as client:
        first = client.post("/v1/insights/rec-org", headers={"CF-Connecting-IP": "1.1.1.1"})
        second = client.post("/v1/insights/rec-person", headers={"CF-Connecting-IP": "2.2.2.2"})

    assert first.status_code == 202
    assert second.status_code == 429


def test_timed_out_run_cannot_overwrite_a_newer_run(make_beacon) -> None:
    from datetime import UTC, datetime, timedelta

    beacon, _ = make_beacon()
    _, old_token = beacon.request("rec-org", origin="batch", client_hash=None, limit=5)
    stale = (datetime.now(UTC) - timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    with beacon.store._transaction() as connection:  # noqa: SLF001
        connection.execute("UPDATE insights SET started_at = ? WHERE recipient_id = 'rec-org'", (stale,))
    old_token = stale
    outcome, new_token = beacon.request("rec-org", origin="batch", client_hash=None, limit=5)
    assert outcome == "started"

    beacon.store.complete("rec-org", {"summary": "old run"}, token=old_token, model="m", prompt_version="x", dataset_version=None)
    assert beacon.store.get("rec-org").status == "pending"
    beacon.store.complete("rec-org", {"summary": "new run"}, token=new_token, model="m", prompt_version="x", dataset_version=None)
    assert beacon.store.get("rec-org").payload == {"summary": "new run"}


def test_aggregate_placeholder_is_refused_without_using_quota(make_beacon) -> None:
    beacon, fake = make_beacon()
    with _client(beacon) as client:
        response = client.post("/v1/insights/rec-batch")

    assert response.status_code == 422
    assert beacon.store.generations_today() == 0
    assert fake.responses.calls == []
