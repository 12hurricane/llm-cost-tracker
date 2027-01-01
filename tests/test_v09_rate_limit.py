"""v0.9 DB-backed rate limiting: auth failures + admin key ops."""
import hashlib, json, threading
from fastapi.testclient import TestClient
from sqlalchemy import text
import app.main as main
from app import ratelimit
from app.service import CostTracker
from app.store import make_session_factory

ADMIN = {"X-API-Key": "ops-key"}

def h(k): return hashlib.sha256(k.encode()).hexdigest()

def client(monkeypatch, auth_max="3", admin_max="2"):
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY",
              "LLM_COST_TRACKER_TRUSTED_PROXY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": h("ops-key")}]))
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", auth_max)
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_WINDOW_SECONDS", "60")
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_MAX", admin_max)
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WINDOW_SECONDS", "60")
    main.tracker = CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def test_auth_failures_429_retry_after_valid_key_unaffected(monkeypatch):
    c = client(monkeypatch)
    for _ in range(3):
        assert c.get("/models", headers={"X-API-Key": "wrong-secret"}).status_code == 401
    r = c.get("/models", headers={"X-API-Key": "wrong-secret"})
    assert r.status_code == 429, r.text
    assert 1 <= int(r.headers["Retry-After"]) <= 60
    assert "wrong-secret" not in r.text  # no secret echo, no key existence leak
    # Valid credentials still work from the same client.
    assert c.get("/models", headers=ADMIN).status_code == 200
    # Missing key is also limited (same bucket).
    assert c.get("/models").status_code == 429

def test_forwarded_for_spoofing_and_trusted_proxy(monkeypatch):
    c = client(monkeypatch)
    for _ in range(3):
        c.get("/models", headers={"X-API-Key": "wrong"})
    # Untrusted: spoofed X-Forwarded-For does NOT reset the bucket.
    r = c.get("/models", headers={"X-API-Key": "wrong",
                                  "X-Forwarded-For": "203.0.113.9"})
    assert r.status_code == 429
    # Trusted proxy configured: distinct forwarded clients are distinct.
    monkeypatch.setenv("LLM_COST_TRACKER_TRUSTED_PROXY", "1")
    r = c.get("/models", headers={"X-API-Key": "wrong",
                                  "X-Forwarded-For": "203.0.113.9"})
    assert r.status_code == 401
    r = c.get("/models", headers={"X-API-Key": "wrong",
                                  "X-Forwarded-For": "203.0.113.10, 10.0.0.1"})
    assert r.status_code == 401

def test_admin_key_ops_limited(monkeypatch):
    c = client(monkeypatch, admin_max="2")
    body = {"tenant_id": "acme", "principal_id": "alice", "projects": ["p1"]}
    k1 = c.post("/api-keys", json=body, headers=ADMIN)
    assert k1.status_code == 201, k1.text
    assert c.post("/api-keys", json=body, headers=ADMIN).status_code == 201
    r = c.post("/api-keys", json=body, headers=ADMIN)
    assert r.status_code == 429 and 1 <= int(r.headers["Retry-After"]) <= 60
    # Revoke/rotate share the admin-ops bucket and are blocked too —
    # the operation does not run while limited.
    kid = k1.json()["key_id"]
    assert c.post(f"/api-keys/{kid}/revoke", headers=ADMIN).status_code == 429
    assert c.post(f"/api-keys/{kid}/rotate", headers=ADMIN).status_code == 429
    assert c.get("/models", headers={"X-API-Key": k1.json()["api_key"]}).status_code == 200
    # Normal usage endpoints are not rate-limited by admin ops.
    assert c.get("/models", headers=ADMIN).status_code == 200

def test_window_reset(monkeypatch):
    c = client(monkeypatch)
    for _ in range(4):
        c.get("/models", headers={"X-API-Key": "wrong"})
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 429
    # Move buckets into an expired window: next failure is a fresh 401.
    with main.tracker.session_factory() as s:
        s.execute(text("UPDATE rate_limit_buckets SET window_start = 0"))
        s.commit()
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 401

def test_limiter_unavailable_and_bad_config_fail_closed(monkeypatch):
    c = client(monkeypatch)
    with main.tracker.session_factory() as s:
        s.execute(text("DROP TABLE rate_limit_buckets")); s.commit()
    # Auth failure cannot be counted -> 503, never silently unlimited.
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 503
    c = client(monkeypatch)
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", "banana")
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 503
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", "0")
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 503

def test_concurrent_hits_atomic_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", "1000")
    url = f"sqlite:///{tmp_path}/rl.db"
    factories = [make_session_factory(url) for _ in range(4)]  # "workers"
    counts, errors = [], []
    def worker(i):
        try:
            for _ in range(5):
                counts.append(ratelimit.hit(
                    factories[i % 4], "auth_fail", "198.51.100.7")[0])
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    [t.start() for t in threads]; [t.join(timeout=30) for t in threads]
    assert not errors
    # Every concurrent hit got a distinct count: no lost increments,
    # so no request can slip past the limit uncounted.
    assert sorted(counts) == list(range(1, 21))
    # Subjects are hashed at rest, never raw IPs.
    with factories[0]() as s:
        subjects = [r[0] for r in s.execute(
            text("SELECT subject FROM rate_limit_buckets"))]
    assert subjects and all(len(x) == 64 for x in subjects)
    assert "198.51.100.7" not in subjects
