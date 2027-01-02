# LLM Cost Tracker & Budget Guard

Estimate, monitor and control LLM API spending **before** the unexpected bill:
pre-request cost estimation + provider-reported actual usage + versioned
pricing + soft/hard budgets, exposed over REST and MCP.

Built as a portfolio MVP (OpenAI + Groq, text models only). Seed prices are
manual configuration — verify against the provider's pricing page before
relying on them. Provider-reported usage is not necessarily the final invoice
(discounts, credits and taxes may differ).

## What is implemented (evidence map)

| Capability | Implementation | Evidence |
|---|---|---|
| **Budget reservations** | SDK flow estimate → atomic reserve → provider → settle. Reserve checks spent + active reservations + estimate against the hard limit under lock / PostgreSQL row lock; reservation pins provider/model/`pricing_version`; settlement is atomic and idempotent; only confirmed provider rejection releases the hold, ambiguous failures become `reconciliation_required`. | `app/service.py`, `app/sdk.py`; `tests/test_reservations.py`, `tests/test_sdk_ambiguous_failure.py`, PostgreSQL concurrency tests |
| **Tenant isolation** | `tenant_id` on usage logs, budgets, reservations and alerts; tenant-scoped idempotency and budget uniqueness; composite tenant foreign keys (`alerts→budgets`, `usage_logs↔budget_reservations`) so direct SQL cannot create cross-tenant references. | `app/models.py`, service-layer tenant filters; `tests/test_tenant_isolation.py`, `tests/test_v08_tenant_fk_audit.py`, `tests/test_v081_fk_proof_audit.py` |
| **Tenant-scoped API keys** | DB-backed `lct_<key_id>.<secret>` keys: only SHA-256 hash stored, plaintext shown once, tenant/principal/role/projects/expiry on the row, fresh check every request (revocation effective next request), rotate/revoke/expire, short-lived global admin keys (default 30d, cap 90d) + emergency revoke. Env principals/legacy keys remain as bootstrap/break-glass. Admins are explicit global root — no tenant-scoped admin. | `app/auth.py`, `app/apikeys.py` (see v0.6–v0.9.4 below); `tests/test_v06_api_keys.py`, `tests/test_tenant_auth.py`, `tests/test_v094_admin_key_expiry.py` |
| **Audit + rate limiting** | Append-only API-key audit events with strict metadata allowlist, identity withholding, and a SHA-256 hash chain with verify endpoint (tamper-evidence, needs external anchoring to detect full rewrite). DB-backed fixed-window rate limits per scope (auth failures, admin ops/reads/writes, usage ingest, queries), 429 + `Retry-After`, fail-closed 503. | v0.8–v0.9.5 below; `tests/test_v095_audit_hash_chain.py`, `tests/test_v093_rate_limit_coverage.py` |
| **MCP** | 5 tools, authenticated per call from `LLM_COST_TRACKER_MCP_API_KEY`, tenant from principal never arguments, local stdio only. | `app/mcp_server.py`, `app/tools.py`; `tests/test_v07_mcp_auth.py` |

## Testing evidence (categories, not just counts)

Latest verified CI milestone before this documentation update:
commit `9d56ca7`, GitHub Actions run `53244576016` — **291 SQLite +
28 PostgreSQL = 319 passed**. Test count alone is not a quality claim;
what the suites protect:

- **SQLite suite** (`-m "not postgres"`): cost/pricing math and version
  pinning, reservations/settlement/idempotency, tenant isolation and
  composite-FK rejection, API-key lifecycle, audit allowlist/hash chain,
  rate limits, MCP auth, migration atomicity (incl. SQLite FK/DDL
  rollback), PG test-safety URL validation, cleanup failure injection.
- **PostgreSQL suite** (`-m postgres`, real `postgres:16` in CI,
  least-privilege role): concurrent hard-budget reservations and
  settlement races, idempotency races, same-project cross-tenant
  isolation, multiprocess first-startup migration, SDK ambiguous-failure
  lifecycle, live owner-role-membership rejection, cleanup
  transaction-poisoning regression. SQLite passing does **not** prove
  PostgreSQL correctness — that is why both suites run in CI.
- No coverage percentage is claimed; none is measured in CI.

## Architecture

```
Developer / AI agent
        │
        ├── SDK wrapper (app/sdk.py) ── estimate ──► hard-budget check ──► provider call
        │                                                              │
        │                                                    actual usage from response
        ├── REST API (app/main.py)                                     ▼
        └── MCP server (app/mcp_server.py) ──► CostTracker (app/service.py)
                                                      │
                              Pricing engine (versioned, app/pricing.py)
                              Token estimator (app/tokenizer.py)
                              Cost engine, Decimal money (app/cost.py)
                                                      │
                              SQLAlchemy ──► PostgreSQL (SQLite for demo/tests)
                              usage_logs · budgets · alerts
```

Key decisions: **SDK wrapper first** (a proxy adds security/latency/ops
complexity), **manual pricing** with version history, **soft + hard limits**
(hard enforced before the request is sent). Pricing versions are persisted
in the `pricing_versions` table (append-only, seeded on first use), so manual
price updates survive restarts. Every usage log pins the `pricing_version`
it was calculated with, so price changes never rewrite historical reports.

## Acceptance criteria

| ID | Requirement | Where |
|---|---|---|
| R1 | Model-based cost estimation | `POST /estimate`, `estimate_llm_cost` |
| R2 | Provider-reported usage stored, estimate-vs-actual | `POST /usage`, SDK wrapper |
| R3 | Historical pricing versions preserved | `POST /pricing`, `GET /pricing/{p}/{m}/history` |
| R4 | REST cost/usage endpoints | FastAPI, `/docs` |
| R5 | MCP: agent can query spending | `app/mcp_server.py` (5 tools) |
| R6 | Budget thresholds 50/80/100%, soft + hard | `/budgets`, `/budgets/check` |
| R7 | Automated tests for core calculations | `tests/` (pytest) |

## Run

```bash
pip install -r requirements.txt
python demo.py                      # no API key, synthetic usage, in-memory DB
uvicorn app.main:app --reload       # REST API + Swagger at /docs
python -m pytest -q -m "not postgres"   # SQLite unit tests
# PostgreSQL integration/concurrency tests (real PG, independent engines).
# DESTRUCTIVE: tables are dropped per test. The safety guard
# (tests/pg_test_safety.py) requires explicit opt-in, a loopback /
# allowlisted host, a clearly-named disposable test database, and a
# least-privilege (non-superuser, non-owner) test role — verified
# against the live server before any DROP:
ALLOW_DESTRUCTIVE_PG_TESTS=1 TEST_DATABASE_URL=postgresql+psycopg://lct_test:pass@localhost:5432/llm_cost_tracker_test \
  python -m pytest -q -m postgres
docker compose up --build           # API + PostgreSQL
pip install "mcp[cli]" && python -m app.mcp_server   # MCP tools for agents
```

`DATABASE_URL` selects the database (default SQLite file; PostgreSQL via
`postgresql+psycopg://...`, see `.env.example`).

## SDK wrapper example

```python
from app.service import CostTracker
from app.sdk import TrackedClient

client = TrackedClient(CostTracker(), provider="groq",
                       model="llama-3.3-70b-versatile",
                       project_id="hr-rag", user_id="tariq")
response = client.call(lambda: groq_client.chat.completions.create(...),
                       prompt=prompt_text, expected_output_tokens=300)
print(client.last_log)  # actual cost, pricing version, estimate-vs-actual
```

The wrapper never sees or stores your provider API key.

## MCP tools

`estimate_llm_cost` · `log_llm_usage` · `get_project_spending` ·
`get_user_spending` · `check_budget`

## Honest limits (MVP)

- Text models only; no image/audio/reasoning-token pricing yet.
- Token estimation uses tiktoken when installed, else a documented heuristic —
  estimates are labelled, actual usage is the source of truth.
- Pricing is manual config (no automatic provider price sync yet).
- Alerts are recorded in the DB/API response; no email/Slack delivery yet.
- Tenant-aware API-key auth with per-principal project/user scope and
  composite tenant foreign keys; admins are explicit global root
  credentials (no tenant-scoped admin yet).

## Budget reservations (FR-13) + SRS
Full spec: [docs/SRS.md](docs/SRS.md). SDK flow is estimate → **atomic reserve** (spent + active reservations + estimate ≤ hard limit; lock + PostgreSQL row-lock) → provider call → **settle** with actual usage. The hold is **released only on a confirmed provider rejection** (see v0.9.1); ambiguous failures retain it for reconciliation. Concurrent reservations cannot exceed a hard limit (tested).

Accounting-correctness fixes from technical review:

- **Pricing persistence** — versions live in PostgreSQL/SQLite, not memory;
  `effective_from` is respected (future-dated versions are not current yet).
- **Reservation pricing pin** — a reservation stores provider/model/
  `pricing_version` at reserve time; settlement prices actual usage with
  that exact version even if pricing changes mid-request.
- **Atomic, idempotent settlement** — usage-log insert, reservation
  settled and budget alerts commit in one transaction (no intermediate
  state); re-settling returns the original log, and a unique
  `usage_logs.reservation_id` constraint prevents duplicate spend.
  `POST /usage` also accepts an `idempotency_key`.
- Hard limits are enforced on the reserve/SDK path. Direct `POST /usage`
  and MCP `log_llm_usage` are usage *ingestion* (recording spend that
  already happened), not pre-request enforcement.

## v0.2.0 — P0 accounting fixes

- **Missing usage ≠ free**: if the provider succeeds but usage cannot be
  read, the SDK raises `UsageUnknownError` and retains the reservation as
  `reconciliation_required` (still counts against budgets, not releasable)
  until settled with real usage. (Provider-failure handling was tightened in v0.9.1: only confirmed rejections release.)
- **Negative/non-finite money rejected** at the service layer: pricing
  rates, budget limits (positive, daily|monthly), reservation/estimate
  amounts and token counts.
- **Period-aware alerts**: unique `(budget_id, period_start, threshold_pct)`
  — monthly alerts reset each period; concurrent alerts cannot duplicate.
- **Release row-lock**: `release_reservation` uses `SELECT … FOR UPDATE`
  and only allows `reserved → released`.
- **Scoped idempotency**: keys are unique per `(project_id, user_id, key)`;
  reusing a scoped key with a different payload is a conflict — including
  when the reuse races the original insert. Upgrading a pre-v0.2 database
  removes the old *global* `idempotency_key` unique constraint (SQLite
  table rebuild / PostgreSQL `DROP CONSTRAINT`), not just its index.
- **Settlement validation**: `settle_reservation` enforces the same strict
  token/money validation as usage ingestion (no bools, floats, negative or
  non-finite values).
- Honest limit: a hard limit caps *reserved/estimated* spend pre-request;
  actual output can exceed the estimate, so reserve with a conservative
  `expected_output_tokens`.

## v0.3.0 — auth + stale reservation recovery

- **API-key auth**: set `LLM_COST_TRACKER_API_KEY` (user) and/or
  `LLM_COST_TRACKER_ADMIN_API_KEY` (admin); send `X-API-Key`. Pricing
  updates (`POST /pricing`), budget creation and reservation recovery
  require the **admin** key (403 for user keys, 401 for missing/invalid);
  other endpoints accept either; `/health` is open. Constant-time key
  comparison; keys come from the environment, never stored. With neither
  variable set auth **fails closed** (503 on protected endpoints);
  (An unauthenticated local-dev opt-in existed then; removed in v0.4.3.)
  `docker-compose.yml` requires `POSTGRES_PASSWORD` and both API keys
  from the environment — no default secrets are shipped.
- **Stale reservation recovery**: `GET /reservations/stale` (admin) lists
  unresolved holds older than a threshold; `POST
  /reservations/recovery/sweep` flags stale `reserved` holds as
  `reconciliation_required`. It **never auto-releases** — the provider may
  already have billed, so the hold keeps counting against budgets until
  an operator reconciles it via `POST /reservations/{id}/reconcile`:
  `settle` with real usage, or `release_confirmed_not_billed` only with
  explicit confirmation + reason.
- Honest limit: keys are shared per role, not per project/user ownership;
  MCP server is a local stdio tool and is not behind this auth.

## v0.3.1 — fail-closed auth + recovery pagination

- **Fail-closed auth**: missing API keys no longer disable auth.
  Protected endpoints return 503 until keys are configured.
  (The explicit local-dev opt-in of that version was removed in v0.4.3.)
- **Docker secrets**: compose requires `POSTGRES_PASSWORD`,
  `LLM_COST_TRACKER_API_KEY` and `LLM_COST_TRACKER_ADMIN_API_KEY`
  from the environment (`.env`, never committed); no hardcoded
  database password. API waits for the DB healthcheck; data persists
  in a named volume.
- **Recovery pagination/atomicity**: the sweep selects stale
  `reserved` holds only, in `batch_size` batches, row-locked and
  conditionally transitioned in one transaction — already-flagged
  holds cannot starve later ones, and a concurrent settle cannot
  abort the batch. Repeat while `has_more`; listing supports
  `limit`/`offset`. Still never auto-releases.

## Testing

- **SQLite unit tests** (`-m "not postgres"`): cost math, pricing
  versions/pinning, budgets, reservations, auth, recovery, migration.
- **PostgreSQL integration tests** (`-m postgres`,
  `tests/test_postgres_integration.py`): concurrent hard-budget
  reservations, concurrent settlement, settle-vs-release,
  idempotency races (same/different payload), recovery pagination
  and recovery-vs-settlement, and migration from the legacy
  global-idempotency schema — each worker on its own engine/session,
  so only PostgreSQL row locking (`SELECT ... FOR UPDATE`) can pass.
  They skip without `TEST_DATABASE_URL`, unless
  `POSTGRES_TESTS_REQUIRED=1` (CI sets it: a missing database fails
  instead of silently skipping). Start a local test DB with
  `docker compose up -d db` and create a separate test database.
- **CI** (`.github/workflows/tests.yml`) runs both suites, the
  PostgreSQL one against a `postgres:16` service.

Verified vs expected: both suites are executed in CI on every push
(latest verified milestone: 291 SQLite + 28 PostgreSQL at `9d56ca7`,
see Testing evidence above). The PostgreSQL suite immediately caught a real
bug SQLite hid: `budget_reservations.status` was VARCHAR(20) but
`reconciliation_required` is 23 characters — now VARCHAR(30), with a
migration widening existing PostgreSQL databases.

## v0.4.0 — tenant authorization

API keys now map to a **principal** with explicit **project membership**.
Configure hashed keys (never plaintext) via
`LLM_COST_TRACKER_PRINCIPALS_JSON`:
`[{"id":"alice","role":"user","projects":["hr-rag"],"key_sha256":"<sha256 hex>"}]`
(hash: `python3 -c "import hashlib,getpass;print(hashlib.sha256(getpass.getpass().encode()).hexdigest())"`).
Enforced on `POST/GET /usage`, `/spending/project|user`, `GET /budgets`
(filtered) and `/budgets/check`: a user principal can only log/query its
own projects and its own user_id; admin principals (`projects:["*"]`)
retain pricing/budget/recovery access. Legacy single user key is scoped to
`LLM_COST_TRACKER_USER_PROJECTS` (default `default` project only) and
`LLM_COST_TRACKER_USER_ID` (default `default`). MCP remains a local stdio
tool — do not expose it over a network without equivalent authorization.

## v0.4.1 — strict role/principal validation (fail closed)

Principal config is strictly validated: role must be exactly `user` or
`admin` (unknown/misspelled/`disabled`/empty roles are rejected, never
treated as admin), ids and key hashes must be unique, `key_sha256` must
be 64 hex chars, and `projects` must be a list of unique non-empty
strings. Invalid configuration returns 503 on protected endpoints.
Admin endpoints require an explicit `admin` principal.

## v0.4.2 — wildcard/dev-bypass/readiness hardening

- A **user** principal with `projects:["*"]` is rejected at config load
  (fail closed, 503) — global project access is admin-role only, never a
  wildcard membership. The legacy user key likewise rejects
  `LLM_COST_TRACKER_USER_PROJECTS=*`. Admin principals keep global access.
- Admin endpoints require exactly `role == "admin"`; the then-existing
  local-dev bypass could never pass admin authorization (and was
  removed entirely in v0.4.3).
- Auth configuration is validated at startup (lifespan) and via
  `GET /ready` (200 `{"status":"ready","auth_mode":...}` or 503);
  `GET /health` remains liveness-only. Invalid/unconfigured auth is
  therefore visible to orchestrators instead of reporting healthy.
  Principal parsing is cached by config text.

## v0.4.3 — deployment security hardening (dev bypass removed)

- **No unauthenticated development bypass.** `LLM_COST_TRACKER_AUTH_DISABLED`
  and the `disabled` principal are removed; setting the old variable
  grants nothing. Missing credentials fail closed (503 on protected
  endpoints, `/ready` 503; `/health` is liveness only). Local
  development uses an ordinary user API key with explicit project
  membership (`LLM_COST_TRACKER_USER_PROJECTS`), and admin access
  requires a valid explicitly configured admin credential.
- **Docker**: compose requires both API keys + `POSTGRES_PASSWORD` from
  the environment (no hardcoded secrets, no bypass default) and binds
  the API to `127.0.0.1:8000` only. Loopback binding does not protect a
  deployment behind a reverse proxy or different network config —
  authentication is the boundary there. Authenticated check:
  `curl -H "X-API-Key: $LLM_COST_TRACKER_API_KEY" localhost:8000/models`.
- **PostgreSQL authorization tests** (`-m postgres`): Alice cannot
  read/write Bob's project usage, spending, user spending or budgets,
  nor check unauthorized budgets; admin, missing/invalid-key and
  wildcard-config cases verified against PostgreSQL, under the same
  destructive-test safety guard.
- **MCP**: local stdio only, trusted-local-process functionality with
  no tenant authorization; REST auth does not protect it. Never expose
  it over a network without equivalent authorization.

## v0.4.4 — duplicate legacy credentials rejected

- Identical non-empty `LLM_COST_TRACKER_API_KEY` and
  `LLM_COST_TRACKER_ADMIN_API_KEY` values are invalid configuration:
  auth validation (startup, `GET /ready`, and every protected request)
  fails closed with 503 instead of letting the shared credential
  resolve to admin. A legacy key that duplicates a configured
  principal's key is likewise rejected — each credential must map to
  exactly one identity. Error messages never contain key material.
  Distinct user/admin keys are unaffected.

## v0.5.0 — true tenant isolation

- `tenant_id` is now a column on `usage_logs`, `budgets`,
  `budget_reservations` and `alerts`, and part of the idempotency
  unique scope `(tenant_id, project_id, user_id, idempotency_key)`.
  Two tenants may both use project `production` (and the same
  idempotency key) without seeing, spending against, reserving
  against or alerting on each other's data: every usage/spending/
  budget/reservation/alert query is tenant-filtered in the service
  layer, and settlement inherits the reservation's tenant.
- Principals carry a tenant: `"tenant_id"` in
  `LLM_COST_TRACKER_PRINCIPALS_JSON` (user wildcard `"*"` rejected,
  fail closed). A user is pinned to its tenant — requesting another
  tenant is 403. **Admin remains global** (all tenants, or one tenant
  via `?tenant_id=` / body `tenant_id`). Legacy user key tenant:
  `LLM_COST_TRACKER_TENANT_ID` (default `default`); principals without
  `tenant_id` default to the `default` tenant.
- Migration is in place and rerun-safe: pre-v0.5 rows are backfilled
  to tenant `default`; the old scoped-idempotency index is replaced
  by the tenant-scoped one.
- Honest limits unchanged: principals are env-configured (no DB
  membership tables, key rotation/revocation UI), MCP is trusted
  local stdio only and not tenant-authorized — do not network-expose.

## v0.5.1 — tenant isolation hardening

- **PostgreSQL same-project tenant tests**: identical `project_id`
  (and service-level `user_id`/idempotency key) in two tenants verified
  isolated on PostgreSQL — usage, spending, budgets, alerts,
  reservations/settlement — plus a real v0.5 predecessor-schema
  migration test on PostgreSQL.
- **`tenant_id` NOT NULL everywhere**: migration backfills NULLs to
  `default`, then enforces NOT NULL on upgraded databases too
  (PostgreSQL `SET NOT NULL`; SQLite table rebuild preserving data
  and plain indexes). Fresh databases already had it from the model.
- **Budget uniqueness**: one budget per
  `(tenant_id, scope, scope_id, period)`, unique in the DB.
  `set_budget` / `POST /budgets` now upserts (re-setting updates the
  limit) instead of creating ambiguous duplicates. Migration
  collapses pre-existing duplicates keeping the most recently set
  row and repointing its alerts.
- **No duplicate unique indexes**: migration creates a unique index
  only when no equivalent constraint/index exists, and drops the
  redundant plain indexes v0.5 created beside fresh-DB constraints
  (usage idempotency, reservation, alerts).
- **Migration lock**: `create_all` + migration run under an
  in-process lock and, on PostgreSQL, a session advisory lock, so
  simultaneous workers cannot race DDL. Alert lookup now also
  predicates on `tenant_id`.
- Honest limits unchanged: env-configured principals (no DB
  membership tables, key rotation/revocation), no composite
  tenant foreign keys, MCP trusted local stdio only.

## v0.5.2 — migration and database integrity hardening

- **PostgreSQL first-startup concurrency**: new integration tests race
  6 independent *processes* calling `make_session_factory()` on a
  genuinely fresh schema (and 4 on a legacy predecessor schema),
  released simultaneously. The advisory lock yields exactly one valid
  schema; every process then reads/writes successfully, predecessor
  data is preserved, and cleanup drops only the generated test schema
  inside the validated test database.
- **Narrow budget `IntegrityError` handling**: `set_budget` retries
  only the exact budget-uniqueness race
  (`uq_budgets_tenant_scope_period[_idx]` on PostgreSQL, the exact
  column set on SQLite), bounded to one retry. CHECK/FK/other-unique
  failures propagate unchanged instead of being hidden as upserts.
  Covered on SQLite and PostgreSQL (concurrent same/different budgets,
  unrelated unique, retry exhaustion).
- **SQLite migration preservation**: table rebuilds (tenant
  `NOT NULL`, legacy global-idempotency removal) now start from the
  original `CREATE TABLE` definition and recreate indexes *and
  triggers*, so foreign keys, CHECK/UNIQUE constraints and collations
  survive — previously only columns/defaults/plain indexes did.
  Regression-tested with FK cascade, CHECK enforcement, indexes and
  firing triggers on a predecessor database.
- PostgreSQL constraint lookups during migration are now scoped to
  `current_schema()`, so same-named constraints in other schemas
  cannot be mistaken for this schema's.
- Honest limits unchanged: env-configured principals (no DB
  membership tables / key rotation), no composite tenant foreign
  keys, MCP trusted local stdio only.

## v0.5.3 — SQLite foreign-key-safe migration

- **Reproduced cascade data loss**: with `PRAGMA foreign_keys=ON`,
  rebuilding a parent table (`DROP TABLE budgets`) fired
  `ON DELETE CASCADE` from `alerts.budget_id` and silently deleted
  alert rows; `PRAGMA defer_foreign_keys=ON` does not prevent this,
  and the pragma cannot be toggled inside a transaction.
- **Fix (SQLite's documented rebuild procedure)**: migration now
  disables FK enforcement *before* `BEGIN` (autocommit), runs in one
  transaction, runs `PRAGMA foreign_key_check` before `COMMIT`
  (rolling back if the migration itself introduced violations), and
  restores enforcement `ON` afterwards. `_sqlite_rebuild_table`
  fails closed if called with enforcement still on.
- App SQLite connections now enable `PRAGMA foreign_keys=ON`
  (per-connection, off by default in SQLite).
- Regression-tested: parent/child rows survive rebuilds with
  enforcement on, FK remains defined/enforced/cascading, reruns are
  idempotent. PostgreSQL path unchanged (advisory lock intact).
- Honest limits unchanged: env-configured principals (no DB
  membership tables / key rotation), no composite tenant foreign
  keys, MCP trusted local stdio only.

## v0.5.4 — SQLite migration transaction atomicity

- **Reproduced defect**: `_migrate` set `AUTOCOMMIT` to toggle
  `PRAGMA foreign_keys`, and that isolation level persisted on the
  shared DBAPI connection — so the following `conn.begin()` was not a
  real transaction. An injected mid-migration failure left earlier
  DDL/DML committed (partially migrated database), despite the
  rollback claim in v0.5.3.
- **Fix**: restore `SERIALIZABLE` isolation before `BEGIN`, verify the
  DBAPI connection is not in AUTOCOMMIT inside the transaction, run
  the whole migration + `foreign_key_check` in that one transaction,
  then restore `foreign_keys=ON` (verified) after commit/rollback.
- **Regression test**: failure injected *after* the full real
  migration body runs; original schema/data snapshot must be byte-for-
  byte intact afterwards, and retrying the migration succeeds with FK
  enforcement on.
- Honest limits unchanged: env-configured principals (no DB
  membership tables / key rotation), no composite tenant foreign
  keys, MCP trusted local stdio only.

## v0.5.5 — SQLite DDL atomicity (explicit BEGIN)

- **Reproduced defect**: v0.5.4 restored a transactional isolation
  level, but Python sqlite3 legacy transaction control implicitly
  BEGINs only before DML, not DDL — and SQLAlchemy's pysqlite dialect
  defers to it. On a genuinely old schema (missing the added
  columns), the first `ALTER TABLE ADD COLUMN` ran with
  `dbapi.in_transaction == False` and survived rollback. The v0.5.4
  test missed this because its predecessor already had the tenant
  columns, so migration began with an UPDATE.
- **Fix**: `_migrate` now issues explicit `BEGIN IMMEDIATE` inside
  the SQLAlchemy transaction (after `foreign_keys=OFF`, before any
  migration DDL) and verifies `dbapi.in_transaction` is true,
  failing closed otherwise. All migration DDL/DML and
  `foreign_key_check` run in that one real transaction;
  `foreign_keys=ON` is restored (verified) after commit/rollback.
  PostgreSQL path unchanged.
- **Regression tests** (`tests/test_v055_sqlite_ddl_atomicity.py`):
  predecessor schema missing all added columns; failure injected
  immediately after the 1st and after the 4th successful
  `ALTER TABLE ADD COLUMN` must restore the exact original schema
  (sqlite_master, table_info, index_list/index_info,
  foreign_key_list) and data; retry then succeeds, is idempotent,
  backfills tenant, and FK enforcement/`ON DELETE CASCADE` still work.
- Honest limits unchanged: env-configured principals (no DB
  membership tables / key rotation), no composite tenant foreign
  keys, MCP trusted local stdio only.

## v0.6.0 — DB-backed API key lifecycle

- **Create/list/revoke/rotate/expire** via admin-only endpoints:
  `POST /api-keys` (201, plaintext secret returned **exactly once**),
  `GET /api-keys[?tenant_id=]` (metadata only — never secret or hash),
  `POST /api-keys/{key_id}/revoke` (idempotent), and
  `POST /api-keys/{key_id}/rotate` (201; atomically revokes the old key
  and issues a replacement with the same tenant/principal/role/
  projects/expiry — no overlap window; rotating a revoked/expired key
  is 409). Ordinary users get 403 on all key management.
- **Format/storage**: presented key is `lct_<key_id>.<secret>` where
  `key_id` is a public lookup id and the secret is 256-bit random.
  Only its SHA-256 hash is stored (appropriate for high-entropy random
  secrets, unlike passwords); auth is one indexed lookup plus
  `hmac.compare_digest`. The DB row is the authority for
  tenant/role/projects — client-supplied values are never trusted.
  User keys reject wildcard tenant/project; roles are strictly
  `user|admin` (also DB CHECK constraints). `last_used_at` is tracked.
- **Revocation is immediate**: DB keys are checked fresh on every
  request (no auth cache), so a revoked/expired key fails on the next
  request and never falls back to env keys. Revoke/rotate use a single
  conditional UPDATE as the claim, so concurrent rotations have exactly
  one winner (verified on SQLite file DB and PostgreSQL with
  independent engines).
- **Bootstrap/compatibility**: env principals/legacy keys keep working
  (an env admin creates the first DB keys); once active DB keys exist,
  env config may be removed — DB keys still authenticate and `/ready`
  reports `auth_mode: "database"`. Invalid env config, when present,
  still fails closed. Migration is additive (`api_keys` table via
  `create_all` under the existing migration lock); existing data is
  untouched.
- Honest limits: no DB principal/membership tables beyond the key rows
  themselves, no rate limiting, MCP remains trusted local stdio only
  and is not protected by REST/DB-key auth — do not network-expose it.

## v0.6.1 — Explicit global admin keys, readiness fix, recovery

- **Admin keys are global — now explicitly.** There is no
  tenant-scoped or project-scoped admin. Creating a DB admin key with
  a named `tenant_id` or an explicit project list is rejected (400)
  instead of silently ignoring restrictions that were never enforced;
  admin keys must state `tenant_id: "*"` (the API default, so it may
  be omitted) and `projects: []` or `["*"]`, and metadata reports
  `"scope": "global"` (user keys: `"scope": "tenant"`). The same
  rejection applies to env principals (`LLM_COST_TRACKER_PRINCIPALS_JSON`):
  an admin with a named tenant or explicit projects fails closed
  (503). Rotating a pre-v0.6.1 admin row reissues it as explicit
  global. Any admin can still create another global admin — treat
  admin keys as root credentials.
- **Readiness missing-vs-invalid fix.** `/ready` previously reported
  `auth_mode: "database"` whenever an active DB key existed, even
  with *invalid* env config that made DB-key requests return 503.
  Now: missing env config + active DB key → ready (database mode);
  invalid env config → 503, consistent with request behaviour;
  missing env + no DB keys → 503.
- **Revocation semantics.** A revoked/expired key fails on the next
  authentication check after the revocation commits (no auth cache).
  Revocation does not cancel requests already in flight.
- **Emergency recovery (all admin keys lost/revoked/expired).**
  There is deliberately no unauthenticated recovery endpoint. An
  operator with deployment access sets a fresh
  `LLM_COST_TRACKER_ADMIN_API_KEY` in the environment, restarts the
  service, uses it once to `POST /api-keys` a new global admin DB
  key, then removes the env key and restarts again. Keep the
  temporary env secret out of shell history/logs and treat it as
  compromised if it was ever shared. Direct database edits to
  `api_keys` are a last resort for an authorised operator only.
- Honest limits unchanged: no rate limiting or key-management audit
  trail yet; MCP remains trusted local stdio only.

## v0.6.2 — Whitespace wildcard bypass fix

- **Identifiers are normalised before every wildcard check.**
  Previously a user API key created with `tenant_id: " * "` passed
  the wildcard check, was stored trimmed as `"*"`, and matched every
  tenant. Now tenant/project/principal ids are trimmed first — in DB
  key creation, env principals, legacy env config, REST request ids
  and the service layer — so `" * "` is seen as `"*"` and rejected
  for users (400 / fail-closed 503), while padded ordinary ids
  (`" acme "`) are stored and matched as `acme`.
- **Defence in depth for pre-fix rows:** a stored user key whose
  tenant/project is `"*"` (however it got there) fails authentication
  (401, no env fallback) and cannot be rotated; `Principal`
  checks likewise never treat a user wildcard as access.
- Honest limits unchanged: admins are global root credentials, no
  rate limiting or key-management audit trail yet; MCP remains
  trusted local stdio only.

## v0.7.0 — MCP authentication and tenant isolation

- **MCP tools are authenticated.** Set `LLM_COST_TRACKER_MCP_API_KEY`
  to a DB-backed (`lct_...`) or env-configured API key; every tool
  call resolves the principal fresh (revocation/expiry effective on
  the next call, no cache) and fails closed when the credential is
  missing, invalid, expired or revoked. The server also refuses to
  start without a valid credential.
- **Tenant identity comes from the principal**, never from tool
  arguments: a user key can only log/query its own tenant, projects
  and user id (forged/wildcard tenant or project values are denied);
  admin keys follow the explicit global-admin policy.
- Transport remains **local stdio only** — do not expose MCP over a
  network. Honest limits unchanged: admins are global root
  credentials; no rate limiting or key-management audit trail yet.

## v0.7.1 — MCP env-config validation consistency

- A valid DB-backed MCP key no longer bypasses present-but-invalid
  environment auth configuration: MCP now validates env config when
  it is present, exactly like REST, and fails closed on invalid
  config. Missing env config remains acceptable once DB keys exist.
- PostgreSQL MCP coverage expanded to all five tools, identical
  project/user ids across tenants, cross-tenant write denial, and
  the invalid-env-config case.

## v0.8.0 — Composite tenant FKs + API-key audit events

Steps were implemented and verified sequentially: audit/design,
PostgreSQL constraints, SQLite migration, audit-event design and
implementation, then regression tests.

- **Database-enforced tenant boundary.** Every tenant-owned
  relationship now has a composite foreign key, so direct SQL and
  future code paths that forget a tenant filter still cannot create
  cross-tenant references:
  `alerts(tenant_id, budget_id) → budgets(tenant_id, id)`
  (ON DELETE CASCADE),
  `usage_logs(tenant_id, reservation_id) → budget_reservations(tenant_id, id)`,
  and `budget_reservations(tenant_id, usage_log_id) → usage_logs(tenant_id, id)`
  (NULL reference = unchecked, as usual). Parents carry
  `UNIQUE(tenant_id, id)`. `api_keys`/audit events have no tenants
  table to reference and pricing is global, so no further composite
  FK is feasible without introducing a tenants table.
- **Migration.** Fresh databases get the FKs from the models.
  Upgraded databases gain them in the existing migration
  transaction (PostgreSQL `ADD CONSTRAINT`; SQLite table rebuild
  preserving FKs/CHECKs/indexes/triggers, FK enforcement off only
  around the rebuild, `foreign_key_check` before commit).
  Existing tables are migrated before `create_all` so fresh child
  tables reference already-upgraded parents. Pre-existing
  orphan/cross-tenant rows (only reachable by direct DB edits; the
  application never writes them) fail the migration closed with
  per-constraint counts and roll everything back — fix those rows
  and restart to retry; accounting rows are never silently deleted
  or reassigned.
- **API-key audit trail.** New append-only `api_key_audit_events`
  table (no update/delete endpoint; no FK to `api_keys`, so the
  trail survives key-row deletion). `created`/`revoked`/`rotated`
  are written in the same transaction as the operation they record
  (idempotent re-revoke records nothing; rotation records both
  sides). Auth events are sampled — at most one
  `auth_succeeded`/`auth_failed` per key per minute, failed only
  for a known `key_id` with a safe reason
  (`wrong_secret`/`revoked`/`expired`/`invalid_scope`) — so
  unauthenticated traffic cannot flood the trail. Events never
  contain the secret or its hash. Admins read them via
  `GET /api-keys/audit-events[?tenant_id=&key_id=&event_type=&limit=]`
  (newest first, limit capped at 500).
- Honest limits unchanged: admins are global root credentials, no
  rate limiting, MCP is single-principal local stdio only, and the
  audit trail is append-only by application convention (a database
  operator can still alter it; no hash-chaining).

## v0.8.1 — FK rejection proof + audit hardening

- **The v0.8 FK tests did not prove FK rejection for usage logs:**
  the cross-tenant insert omitted `cached_input_tokens` (NOT NULL
  failure) and referenced a settled reservation (UNIQUE
  `reservation_id` failure) — either error fired before the FK.
  Probes now use complete rows and a fresh unsettled reservation,
  assert the FK specifically (SQLite `FOREIGN KEY constraint
  failed`; PostgreSQL `diag.constraint_name` equals the composite
  constraint), and include same-tenant positive controls for all
  three relationships.
- **Audit hardening:** `_audit` validates event type/role, strips
  actor/ids, and rejects secret-shaped detail keys (`secret`,
  `hash`, `token`, `password`, `api_key`, `credential`) at any
  depth; unknown `event_type` audit filter is HTTP 400.
- **Audit identity CHECKs** (`role IN ('user','admin')`, non-empty
  key/tenant/principal/actor) on fresh DBs from the model and on
  upgraded DBs by migration (PostgreSQL `ADD CONSTRAINT`, SQLite
  rebuild); violating pre-existing rows fail migration closed
  with counts and rollback, never silently rewritten.

## v0.8.2 — Migration/audit transaction integrity

- **Initialisation is one transaction.** Previously startup ran
  migrate → `create_all` → migrate as three separate commits, so a
  failure in the second migration pass left freshly created tables
  and the first pass committed — a partially migrated database.
  Now `create_all` runs inside the migration transaction between
  the two passes (PostgreSQL advisory lock and the SQLite
  `BEGIN IMMEDIATE`/foreign-keys procedure unchanged); any failure
  rolls back everything, and restarting retries cleanly.
- **Key operations and their audit events are atomic** (tested
  with a database trigger that aborts audit inserts): if the audit
  write fails, create/revoke/rotate do not happen — no unaudited
  key, revocation or half-rotation.
- **Sampled auth audit is savepoint-isolated:** a failed
  `auth_succeeded`/`auth_failed` write rolls back only itself, not
  the throttled `last_used_at` update, and never changes the auth
  outcome.

## v0.9.0 — DB-backed rate limiting

- **Shared state, not process memory.** Buckets live in the
  `rate_limit_buckets` table in the same database (PostgreSQL in
  production; created by `create_all` on startup/migration), so all
  workers/instances enforce one limit. Each hit is a single atomic
  upsert (`INSERT ... ON CONFLICT DO UPDATE ... RETURNING`) on a
  fixed window — concurrent requests get distinct counts and cannot
  race past the limit (proven on SQLite and PostgreSQL with
  independent engines). Subjects (client IP, admin principal) are
  stored only as SHA-256 hashes; no key material is recorded.
- **What is limited.** Authentication failures (missing/invalid/
  revoked/expired key, and non-admin attempts on admin endpoints):
  default **20 per 300s per client IP**
  (`LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX` /
  `..._AUTH_FAIL_WINDOW_SECONDS`). API-key create/revoke/rotate:
  default **30 per 300s per admin principal + client**
  (`LLM_COST_TRACKER_RATE_LIMIT_ADMIN_MAX` /
  `..._ADMIN_WINDOW_SECONDS`). Normal usage endpoints are not
  limited, and valid credentials are never blocked by other
  clients' failures.
- **429 + Retry-After** once over the limit (seconds to the window
  boundary); the response reveals nothing about whether a key
  exists. The blocked admin operation does not run.
- **Trusted proxy.** `X-Forwarded-For` is ignored unless
  `LLM_COST_TRACKER_TRUSTED_PROXY=1` — only set that behind a proxy
  that overwrites the header, otherwise clients could spoof a
  fresh bucket per request.
- **Fail closed.** Invalid limiter configuration or an unavailable
  limiter backend returns **503** for the protected operation
  instead of silently disabling limiting. Recovery: fix the
  configuration / restore database connectivity and restart; no
  manual bucket reset is needed (windows expire on their own, and
  expired buckets are cleaned up opportunistically — cleanup is
  scope-aware: a hit only deletes its own scope's expired buckets,
  so scopes with different window durations can never reset each
  other's still-active limit).
- Honest limits: fixed windows allow a burst across a window
  boundary (up to 2× the limit briefly); admins remain global root
  credentials; MCP remains single-principal local stdio (its
  credential is operator-configured, not network-facing).
- **Audit metadata allowlist.** API-key audit `detail` is a strict
  per-event allowlist (`rotated_to`/`rotated_from` public key ids,
  `auth_failed` reason enum; everything else empty). Unknown fields,
  nested values, wrong types and secret/hash/header-shaped values
  are rejected under any field name — never truncated or partially
  sanitised — and stored detail failing the schema is withheld on
  read.


Audit identity validation: detail `rotated_to`/`rotated_from` values must be
exactly the generated public key-id format (16 lowercase hex chars);
arbitrary strings are rejected. Principal, tenant, project and actor ids
must match a safe identifier policy (letters/digits/`._@+-`, max 64 chars),
enforced for database keys, environment principals, legacy keys and
REST/MCP project/user/tenant arguments. A character allowlist alone cannot
stop a raw URL-safe secret component, so the policy also rejects embedded
credential markers (`lct_`, bearer, authorization), embedded 32+ hex runs
(hash material), and long opaque high-entropy token-shaped values, while
word-like ids, emails, UUIDs and long hyphenated names stay valid.
Header-shaped values (e.g. `Authorization: Basic ...`) cannot enter the
audit trail, and pre-policy stored values that fail today's policy are
withheld on read, never returned or copied into new events. This is a
bounded identifier policy, not generic secret detection: a short
low-entropy secret is indistinguishable from an identifier. The same
withholding applies to API-key metadata responses (list/create/revoke/
rotate): unsafe historical tenant/principal/project/created_by values
are returned as `[withheld]`, valid values unchanged, stored rows
never silently modified. Metadata/audit `key_id` values likewise must
be exactly the generated 16-lowercase-hex format (no whitespace
trimming/normalisation — a padded value is not accepted); a historical
or corrupted row with any other key_id is returned as `[withheld]`.

## v0.9.1 — ambiguous provider failures keep the hold

- **Accounting fix**: the SDK previously released the budget reservation
  on *any* provider exception, assuming failure meant not billed. A
  timeout/reset/lost response after the provider accepted the request
  could therefore erase real spend from accounting.
- Now the hold is released **only on a confirmed rejection**:
  `ProviderRejectedError`, or an exception with
  `provider_rejected=True` / `not_billed=True` asserted by your
  provider integration (a trusted integration assertion, not
  arbitrary metadata). A generic HTTP `status_code`/`status` —
  400/401/403/404/422/429 included — never proves not-billed: it may
  come from a proxy/intermediary while the provider still processed
  and billed the request, so it stays ambiguous.
- Every other failure (timeouts, connection resets, any HTTP status,
  generic errors, interrupts) marks the reservation
  `reconciliation_required` — it still counts against budgets and is
  not releasable — and raises `ProviderOutcomeUnknownError` carrying
  `reservation_id` and the original exception. Reconcile by settling
  with real usage, or by `release_confirmed_not_billed` with explicit
  confirmation + reason after verifying with the provider.
- Settlement-recording failures after a successful provider response
  likewise retain the hold (`UsageUnknownError` with `.usage` attached).
- Migration note: callers that relied on generic exceptions freeing the
  hold must now signal confirmed rejections explicitly; unmarked
  failures are treated as possibly billed, by design.
- The full SDK failure lifecycle (ambiguous statuses/timeout/reset
  retain, confirmed rejection releases, settlement failure retains,
  retained hold settles exactly once) is covered on real PostgreSQL
  with persisted-state assertions
  (`test_pg_sdk_provider_failure_lifecycle`), not only on SQLite.

## v0.9.2 — persisted reconciliation metadata

- Reservations now persist safe, structured reconciliation metadata:
  `reconciliation_required_at` (first time the hold entered
  `reconciliation_required`), `reconciliation_reason_code` (latest
  bounded cause), and `reconciliation_attempt_count` (number of mark
  attempts, including stale-sweep flagging).
- Reason codes are a closed set — `provider_timeout`,
  `connection_error`, `provider_server_error`,
  `unknown_provider_outcome`, `settlement_failure`,
  `reconciliation_update_failure` — enforced in the service and by
  database CHECK constraints. Raw exception messages, request
  bodies, prompts, provider responses, authorization headers, and
  API keys are never stored as metadata; legacy free-form `reason`
  text is honoured only when it is exactly a known code, otherwise
  it maps to `unknown_provider_outcome` and is not returned.
- The SDK classifies ambiguous failures into these codes (timeout /
  connection / 5xx / unknown; unreadable usage → unknown outcome;
  settlement-recording failure → `settlement_failure`). Classification
  never affects release behaviour: generic statuses stay ambiguous.
- Status and metadata commit in one transaction; repeated marks
  preserve the first-flag timestamp, update the latest code, and
  increment the count without releasing or corrupting the hold.
  Metadata is preserved as history after settlement or
  confirmed-not-billed release (never cleared).
- Migration (SQLite + PostgreSQL, inside the existing single
  migration transaction): existing reservations gain the columns
  with `NULL` timestamp/reason and attempt count `0` — a historical
  cause is never invented. Pre-existing violating rows fail the
  migration closed with counts and roll back; fix and restart.
- Exposed on stale-reservation listing/sweep, mark/reconcile
  responses, and the settled reservation summary. The reconcile API
  accepts an optional bounded `reason_code` (invalid → 400).

## v0.9.3 — rate-limit coverage expansion

Endpoint coverage matrix (all limits DB-backed/atomic as in v0.9.0,
429 + `Retry-After`, 503 fail-closed on bad config/backend outage,
subjects SHA-256 hashed, `X-Forwarded-For` only behind
`LLM_COST_TRACKER_TRUSTED_PROXY=1`):

| Scope | Endpoints | Subject | Default |
|---|---|---|---|
| `auth_fail` | auth failures, non-admin on admin endpoints | client IP | 20/300s |
| `admin_key_ops` | `POST /api-keys`, revoke, rotate | admin principal + client | 30/300s |
| `admin_write` | `POST /pricing`, `POST /budgets`, recovery sweep, reconcile | tenant (where named) + admin principal + client | 60/300s |
| `admin_read` | `GET /api-keys`, audit-events, stale reservations | tenant (where named) + admin principal + client | 120/300s |
| `usage_ingest` | `POST /usage` | tenant + principal | 600/60s |
| `query` | `POST /estimate`, `GET /usage`, spending, budgets list/check | tenant + principal | 300/300s |

Each scope is configurable via
`LLM_COST_TRACKER_RATE_LIMIT_<SCOPE>_MAX` /
`..._<SCOPE>_WINDOW_SECONDS` (see `.env.example`). Blocked
operations do not run. Per-tenant subjects mean one tenant cannot
exhaust another tenant's ingestion/query quota; admin global reads
bucket under `*` unless a tenant is named. Not limited: `/health`,
`/ready`, `GET /models`, pricing history (cheap reads; auth failures
on them still consume `auth_fail`). MCP is unchanged (local stdio,
operator-configured credential). Remaining gaps: no request-body/
prompt size caps or per-tenant storage quotas yet; fixed-window
boundary bursts as noted in v0.9.0.

## v0.9.4 — short-lived global admin keys + emergency revoke

DB admin keys are global root credentials, so they are now
short-lived by construction: creation and rotation always set an
expiry (default 30 days, `LLM_COST_TRACKER_ADMIN_KEY_DEFAULT_DAYS`)
and reject expiries beyond the hard cap (default 90 days,
`LLM_COST_TRACKER_ADMIN_KEY_MAX_DAYS`; invalid policy fails closed).
Rotate before expiry instead of issuing long-lived root keys.
Existing pre-v0.9.4 admin keys are not silently invalidated — they
keep working until revoked/expired — but rotating one reissues it
under the cap. Rotation copies role/scope from the stored row only,
so it can never escalate a user key to admin. User keys are
unchanged (expiry optional).

Emergency procedure for a leaked admin key:
`POST /api-keys/emergency-revoke-admins` (admin only, rate-limited
as `admin_key_ops`) revokes every DB admin key in one transaction,
auditing each revocation; revoked keys fail on the next request and
user keys are untouched. Recovery: authenticate with the
env-configured break-glass admin credential (unaffected by the
emergency revoke), create a fresh capped DB admin key, then remove
the env credential and restart. Never keep the break-glass
credential configured during normal operation.

## v0.9.5 — audit hash chain (tamper-evidence)

Threat model: ordinary application users cannot modify audit rows
(no update/delete endpoint), but a privileged database operator
could. Each API-key audit event now carries a global `sequence`,
`prev_hash`, and `event_hash` (SHA-256 over a canonical encoding of
every stored field), and a singleton head row
(`api_key_audit_chain_head`) pins the latest sequence/hash. Appends
lock the head row inside the same transaction as the recorded
create/revoke/rotate, so concurrent writers serialise (PostgreSQL
row lock; SQLite write lock + bounded retry) and the chain cannot
fork or reuse a sequence; a failed audit insert rolls the head
advance back with the operation.

Verify with `GET /api-keys/audit-events/verify` (admin only,
`admin_read` rate limit): it recomputes the whole chain and compares
the tip against the head pin, detecting modified, deleted,
reordered, and inserted events and truncation. Audit-event listing
now includes `sequence`/`prev_hash`/`event_hash`. Historical
pre-v0.9.5 rows are chained in id order by the migration (SQLite +
PostgreSQL, inside the existing single migration transaction);
already-chained rows are verified at startup, never re-hashed — a
mismatch fails startup closed instead of blessing tampered rows.
Note the backfill anchors historical rows only from upgrade onward;
it cannot prove they were untampered before.

Limits, stated plainly: this is tamper-EVIDENCE, not
tamper-proofing. An operator who can rewrite every event AND the
head row can recompute a self-consistent chain. To detect that,
anchor the verify endpoint's `head_hash` outside the database
(e.g. periodically record it in a separate system/log you control)
and compare later. No external infrastructure is added by default.
No secrets enter the chain: hashed fields are the same allowlisted
audit metadata as before.

## v0.9.6 — PostgreSQL destructive-test safety hardening

The PostgreSQL integration tests drop every table per test, and a
test-like database name alone does not prove a server is disposable.
`tests/pg_test_safety.py` now requires, before any destructive SQL:

1. Explicit opt-in (`ALLOW_DESTRUCTIVE_PG_TESTS=1`).
2. A strict host allowlist: loopback (`localhost`/`127.0.0.1`/`::1`),
   a Unix socket under `/tmp`, or an exact hostname listed in
   `PG_TEST_ALLOWED_HOSTS` (comma-separated, no wildcards). Unknown
   and private-network hosts are rejected by default; known
   managed/cloud suffixes (RDS, Azure, Neon, Supabase, ...) are
   rejected even if allowlisted. Query parameters that could
   retarget the connection (`hostaddr`, `dbname`, `user`,
   `service`, `options`, ...) and multi-host failover lists are
   rejected, so a misleading URL cannot smuggle in another target.
   Hostnames are canonicalised (lowercase, trailing DNS dot
   stripped) before cloud/allowlist comparisons, and duplicate
   query parameters are rejected outright.
3. A clearly test-named database with no production-like token.
4. A least-privilege login: privileged names (`postgres`, `admin`,
   `rdsadmin`, ...) are rejected in the URL, and the live role is
   verified before the first DROP — not superuser, `CREATEDB`,
   `CREATEROLE`, `REPLICATION` or `BYPASSRLS`, no
   `pg_read_all_data`/`pg_write_all_data`, and not the database
   owner or a member of the owner role (membership alone allows
   `SET ROLE` to the owner). URL validation fails before a connection is opened, so
   no destructive SQL can execute after a validation failure
   (covered by regression tests with malicious/misleading URLs).

CI provisions an isolated `postgres:16` service container per job;
its bootstrap superuser is used only to create the restricted
`lct_test` role (`NOSUPERUSER NOCREATEDB NOCREATEROLE
NOREPLICATION NOBYPASSRLS`, `CONNECT`/`CREATE` on the test database
and `CREATE`/`USAGE` on `public`), and the tests connect only as
that role. Locally, provision the same role in a disposable
instance before running `-m postgres`.

Owner-role membership is also proven live, not just simulated:
`test_pg_live_owner_role_membership_rejected` uses
`PG_TEST_BOOTSTRAP_URL` (CI: the disposable container's bootstrap
superuser, enforced to the same endpoint/database as
`TEST_DATABASE_URL`) only to create a fixed owner role, a member
login and a second `*_test` database, shows the member can
`SET ROLE` to the owner and create objects, then asserts the guard
rejects that login before any DROP and cleans up. The fixed
role/database names it creates (`lct_owner_role_test`,
`lct_owner_member_test`, `llm_cost_tracker_owner_test`) are reserved
for this test and dropped unconditionally — another reason the
bootstrap URL must only ever point at a disposable instance.
Cleanup is best-effort per statement, each on its own
connection/transaction — on PostgreSQL a failed statement aborts
its transaction, so reusing that connection would poison every
later DROP ("current transaction is aborted"); a failed database
drop therefore does not strand the roles. The bootstrap engine is
always disposed, and cleanup failures are reported without
masking a primary test failure. This is covered by
poisoning-model failure-injection tests
(`tests/test_cleanup_failure_injection.py`) and a live PostgreSQL
test (`test_pg_cleanup_failed_drop_does_not_poison_later_drops`). With `POSTGRES_TESTS_REQUIRED=1` a missing bootstrap URL
fails loudly instead of skipping.

The `pg` fixture disposes every engine pool it creates (idle pools
of earlier trackers on each new tracker, and all of them at
teardown): each undisposed engine retains ~2 idle connections, and
long tests creating dozens of independent trackers otherwise
exhaust PostgreSQL's default 100 connection slots mid-suite
(`remaining connection slots are reserved for roles with the
SUPERUSER attribute`). Dispose is not terminal — a tracker used
again reconnects on checkout — so concurrent-worker independence
is unchanged.

## Commit signing policy

New commits to `main` should be SSH-signed and show as **Verified**
on GitHub. CI identifies unsigned/unverified head commits via the
GitHub API (`scripts/check_commit_signatures.py`, warning by default;
set repo variable `REQUIRE_VERIFIED_COMMITS=1` to make it fail).
No private signing key ever goes in this repo or CI. Published
history is not rewritten to fake signatures. Setup, GitHub
branch-protection enforcement, and lost/compromised-key recovery:
[docs/COMMIT_SIGNING.md](docs/COMMIT_SIGNING.md).
