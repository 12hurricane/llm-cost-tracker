# LLM Cost Tracker — Software Requirements Specification v1.0

Objective: estimate, monitor, record and control LLM API cost across providers (OpenAI, Groq), models, users and projects, before unexpected bills.

## Decisions
1. SDK wrapper first (not proxy: security/latency/ops). Non-streaming text first; bypass possible if developers call providers directly — documented limit.
2. Manual versioned pricing; automatic updates later only with admin approval, never silently overwriting history. Every usage log pins `pricing_version`.
3. Soft (50/80/100% alerts) + hard limits (reject pre-request), with atomic budget reservations to prevent concurrent overspend.

## Functional requirements
| ID | Requirement | Status |
|---|---|---|
| FR-01 | Estimate input tokens | Done |
| FR-02 | Estimate request costs | Done |
| FR-03 | Capture actual provider usage | Done (SDK/REST) |
| FR-04 | Calculate actual costs | Done |
| FR-05 | Compare estimated vs actual | Done |
| FR-06 | Versioned pricing | Done: persisted `pricing_versions` table (append-only, survives restart, `effective_from` respected) |
| FR-07 | Manual + automatic pricing updates | Manual done; auto = later, admin-approved |
| FR-08 | Track by user/project | Done |
| FR-09 | REST API | Done |
| FR-10 | MCP tools | Done (5 tools) |
| FR-11 | Soft + hard budgets | Done |
| FR-12 | Budget alerts 50/80/100% | Recorded; delivery later |
| FR-13 | Reserve budget before requests, settle/release | Done: reservation pins provider/model/pricing_version; settlement is one atomic transaction (log + settled + alerts) and idempotent (unique `usage_logs.reservation_id`); SDK reserves, settles on usage, releases on provider failure |
| FR-14 | Usage history | Done |

## Lifecycle
Estimate → reserve (spent + active reservations + estimate ≤ hard limit, atomic; pins pricing_version) → provider call → settle with actual usage priced at the pinned version, in a single transaction with alerts (missing usage: retain hold as reconciliation_required + UsageUnknownError, never invent actual or release as free) → alerts evaluated. Provider failure releases reservation. Re-settling a settled reservation returns the original log (idempotent).

## Non-functional
REST API-key auth (user/admin roles, admin-only pricing/budgets/recovery) fail-closed when keys are missing (503; explicit LLM_COST_TRACKER_AUTH_DISABLED=true local-dev opt-in only); stale reservations are flagged reconciliation_required and never auto-released (provider may have billed), reconciled manually by settle or confirmed-not-billed release; no provider API keys stored; Decimal money; transaction safety (in-process lock + PostgreSQL `SELECT … FOR UPDATE` on budget rows); automated tests; provider-independent core; clear errors.

## Exclusions (v1)
Image/audio/video, payments, full invoice reconciliation, enterprise billing, universal providers, streaming.

## Acceptance R1–R7
Estimation, actual logging, pricing history, REST, MCP spending query, budget thresholds, automated tests — see README table. Concurrency test: parallel reservations cannot exceed a hard limit.
