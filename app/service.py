"""CostTracker service: estimation, actual-usage logging, budgets.

Decisions implemented: SDK-wrapper tracking (see sdk.py), manual versioned
pricing, soft + hard budget limits (hard enforced pre-request).
"""
from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from .cost import calculate_cost
from .pricing import PricingStore
from .store import (RECONCILIATION_REASON_CODES, Alert, Budget,
                    BudgetReservation, UsageLog, make_session_factory)
import threading
from .tokenizer import estimate_tokens

ALERT_THRESHOLDS = (50, 80, 100)

def _norm_id(value):
    """Identifiers are stored/compared trimmed, so " acme " can never
    become a distinct tenant/project/user from "acme" (and " * " is
    seen as the wildcard it is, never as a name)."""
    return value.strip() if isinstance(value, str) else value


def _reconciliation_reason_code(reason="", reason_code=None):
    """Resolve a bounded reason code; never persist free text.

    An explicit reason_code must be one of RECONCILIATION_REASON_CODES
    (invalid values raise). Legacy free-form `reason` text is only
    honoured when it IS a known code; anything else (raw exception
    messages, prompts, headers, secrets) maps to
    unknown_provider_outcome and is neither stored nor returned."""
    if reason_code is not None:
        if reason_code not in RECONCILIATION_REASON_CODES:
            raise ValueError(
                "reason_code must be one of: "
                + ", ".join(RECONCILIATION_REASON_CODES))
        return reason_code
    if reason in RECONCILIATION_REASON_CODES:
        return reason
    return "unknown_provider_outcome"


def _reconciliation_metadata(r) -> dict:
    at = r.reconciliation_required_at
    if at is not None and at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)  # SQLite drops tzinfo
    return {
        "reconciliation_required_at": at.isoformat() if at else None,
        "reconciliation_reason_code": r.reconciliation_reason_code,
        "reconciliation_attempt_count":
            r.reconciliation_attempt_count or 0,
    }


class BudgetExceededError(RuntimeError):
    pass


def validate_money(value, name, allow_zero=True) -> Decimal:
    """Finite Decimal; negative/NaN/Infinity can never bypass a budget."""
    try:
        amount = Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number.")
    if not amount.is_finite() or amount < 0 or (not allow_zero and amount == 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}.")
    return amount


def validate_tokens(*counts):
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in counts):
        raise ValueError("Token counts must be non-negative integers.")


_BUDGET_UNIQUE_NAMES = {"uq_budgets_tenant_scope_period",
                        "uq_budgets_tenant_scope_period_idx"}
_BUDGET_UNIQUE_COLS = {"budgets.tenant_id", "budgets.scope",
                       "budgets.scope_id", "budgets.period"}


def _is_budget_unique_conflict(exc: IntegrityError) -> bool:
    """True only for the expected budget uniqueness race
    (tenant+scope+period). Any other integrity failure — CHECK, FK,
    a different unique — must propagate, not be retried as an upsert.
    PostgreSQL: match the constraint name (diag). SQLite: match the
    exact column set in 'UNIQUE constraint failed: ...'."""
    orig = getattr(exc, "orig", None)
    diag = getattr(orig, "diag", None)
    name = getattr(diag, "constraint_name", None) if diag else None
    if name:
        return name in _BUDGET_UNIQUE_NAMES
    msg = str(orig or exc)
    if "UNIQUE constraint failed:" in msg:
        cols = {c.strip() for c in
                msg.split("UNIQUE constraint failed:", 1)[1].split(",")}
        return cols == _BUDGET_UNIQUE_COLS
    return any(n in msg for n in _BUDGET_UNIQUE_NAMES)


class CostTracker:
    def __init__(self, session_factory=None, pricing: PricingStore | None = None):
        self._sessions = session_factory or make_session_factory()
        # DB-backed pricing: manually added versions survive restarts.
        self.pricing = pricing or PricingStore(session_factory=self._sessions)
        self._reserve_lock = threading.Lock()  # serialises reserve check+insert; Postgres also row-locks budgets

    @property
    def session_factory(self):
        return self._sessions

    # ---- R1: estimation -------------------------------------------------
    def estimate(self, provider, model, prompt="", expected_output_tokens=0,
                 input_tokens=None) -> dict:
        validate_tokens(expected_output_tokens,
                        *( () if input_tokens is None else (input_tokens,)))
        price = self.pricing.current(provider, model)
        if input_tokens is None:
            est = estimate_tokens(prompt, model)
            input_tokens, method = est["tokens"], est["method"]
        else:
            method = "provided"
        cost = calculate_cost(price, input_tokens, expected_output_tokens)
        return {
            "provider": provider, "model": model, "pricing_version": price.version,
            "estimated_input_tokens": input_tokens,
            "estimated_output_tokens": expected_output_tokens,
            "estimated_cost_usd": str(cost), "tokenizer_method": method,
            "note": "Estimate only; provider-reported usage is logged after the call.",
        }

    # ---- R2: actual usage logging + estimate-vs-actual ------------------
    def log_usage(self, provider, model, input_tokens, output_tokens,
                  cached_input_tokens=0, project_id="default", user_id="default",
                  tenant_id="default",
                  estimated_input_tokens=None, estimated_cost=None,
                  idempotency_key=None) -> dict:
        """Record provider-reported usage. This is usage *ingestion*: hard
        budget enforcement happens pre-request via reserve_budget/SDK, a
        direct log records spend that already happened. With an
        idempotency_key, a retry returns the original log, never a copy."""
        project_id, user_id, tenant_id = (_norm_id(project_id),
                                          _norm_id(user_id), _norm_id(tenant_id))
        validate_tokens(input_tokens, output_tokens, cached_input_tokens,
                        *( () if estimated_input_tokens is None
                           else (estimated_input_tokens,)))
        if estimated_cost is not None:
            estimated_cost = validate_money(estimated_cost, "estimated_cost")
        price = self.pricing.current(provider, model)
        actual = calculate_cost(price, input_tokens, output_tokens, cached_input_tokens)
        try:
            with self._sessions() as s:
                if idempotency_key is not None:
                    existing = s.scalar(select(UsageLog).where(
                        UsageLog.tenant_id == tenant_id,
                        UsageLog.project_id == project_id,
                        UsageLog.user_id == user_id,
                        UsageLog.idempotency_key == idempotency_key))
                    if existing is not None:
                        self._check_idempotent_payload(
                            existing, provider, model, input_tokens, output_tokens,
                            cached_input_tokens)
                        return self._finish_log(self._log_dict(existing),
                                                existing.actual_cost, estimated_cost)
                row = UsageLog(
                    provider=provider, model=model, tenant_id=tenant_id,
                    project_id=project_id, user_id=user_id,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    cached_input_tokens=cached_input_tokens, actual_cost=actual,
                    estimated_input_tokens=estimated_input_tokens,
                    estimated_cost=Decimal(str(estimated_cost)) if estimated_cost is not None else None,
                    pricing_version=price.version, idempotency_key=idempotency_key)
                s.add(row)
                s.flush()  # assign id; alerts see this row in the same txn
                alerts = self._evaluate_budgets(s, project_id, user_id, tenant_id)
                result = self._log_dict(row)
                s.commit()  # usage log + alerts: one transaction
        except IntegrityError:
            # Concurrent retry with the same key won; return its log —
            # but only if it is the same payload. A raced key reused for
            # different usage is a conflict, exactly as sequentially.
            if idempotency_key is None:
                raise
            with self._sessions() as s:
                existing = s.scalar(select(UsageLog).where(
                    UsageLog.tenant_id == tenant_id,
                    UsageLog.project_id == project_id,
                    UsageLog.user_id == user_id,
                    UsageLog.idempotency_key == idempotency_key))
                if existing is None:
                    raise
                self._check_idempotent_payload(
                    existing, provider, model, input_tokens, output_tokens,
                    cached_input_tokens)
                return self._finish_log(self._log_dict(existing),
                                        existing.actual_cost, estimated_cost)
        result["alerts_triggered"] = alerts
        return self._finish_log(result, actual, estimated_cost)

    @staticmethod
    def _check_idempotent_payload(existing, provider, model, input_tokens,
                                  output_tokens, cached_input_tokens):
        """Same scoped key + different payload = conflict, not silent reuse."""
        if (existing.provider, existing.model, existing.input_tokens,
                existing.output_tokens, existing.cached_input_tokens) != (
                provider, model, input_tokens, output_tokens, cached_input_tokens):
            raise ValueError(
                "idempotency_key already used for a different usage record.")

    @staticmethod
    def _finish_log(result, actual, estimated_cost):
        result.setdefault("alerts_triggered", [])
        if estimated_cost is not None:
            result["estimate_vs_actual_usd"] = str(
                Decimal(str(actual)) - Decimal(str(estimated_cost)))
        return result

    def list_usage(self, project_id=None, user_id=None, limit=100, project_ids=None,
                   tenant_id="default"):
        # tenant_id=None is the explicit admin/global view; callers for
        # a user principal must pass that principal's tenant.
        project_id, user_id, tenant_id = (_norm_id(project_id),
                                          _norm_id(user_id), _norm_id(tenant_id))
        if project_ids is not None:
            project_ids = [_norm_id(x) for x in project_ids]
        with self._sessions() as s:
            q = select(UsageLog).order_by(UsageLog.id.desc()).limit(limit)
            if tenant_id is not None:
                q = q.where(UsageLog.tenant_id == tenant_id)
            if project_ids is not None:
                q = q.where(UsageLog.project_id.in_(project_ids))
            if project_id:
                q = q.where(UsageLog.project_id == project_id)
            if user_id:
                q = q.where(UsageLog.user_id == user_id)
            return [self._log_dict(r) for r in s.scalars(q)]

    @staticmethod
    def _log_dict(r: UsageLog) -> dict:
        return {
            "id": r.id, "provider": r.provider, "model": r.model,
            "tenant_id": r.tenant_id,
            "project_id": r.project_id, "user_id": r.user_id,
            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "cached_input_tokens": r.cached_input_tokens,
            "actual_cost_usd": str(r.actual_cost),
            "estimated_cost_usd": str(r.estimated_cost) if r.estimated_cost is not None else None,
            "pricing_version": r.pricing_version,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }

    # ---- spending --------------------------------------------------------
    def spending(self, scope: str, scope_id: str, tenant_id="default") -> dict:
        scope_id, tenant_id = _norm_id(scope_id), _norm_id(tenant_id)
        col = UsageLog.project_id if scope == "project" else UsageLog.user_id
        with self._sessions() as s:
            total, requests, inp, out = s.execute(
                select(func.coalesce(func.sum(UsageLog.actual_cost), 0),
                       func.count(UsageLog.id),
                       func.coalesce(func.sum(UsageLog.input_tokens), 0),
                       func.coalesce(func.sum(UsageLog.output_tokens), 0))
                .where(col == scope_id,
                       *(() if tenant_id is None
                         else (UsageLog.tenant_id == tenant_id,)))).one()
        return {"tenant_id": tenant_id, "scope": scope, "scope_id": scope_id, "total_cost_usd": str(Decimal(str(total))),
                "requests": requests, "input_tokens": int(inp), "output_tokens": int(out)}

    # ---- R6: budgets, soft + hard ---------------------------------------
    def set_budget(self, scope, scope_id, limit_usd, period="monthly", hard_limit=False,
                   tenant_id="default") -> dict:
        scope_id, tenant_id = _norm_id(scope_id), _norm_id(tenant_id)
        if scope not in ("project", "user"):
            raise ValueError("scope must be 'project' or 'user'")
        if period not in ("daily", "monthly"):
            raise ValueError("period must be 'daily' or 'monthly'")
        limit_usd = validate_money(limit_usd, "limit_usd", allow_zero=False)
        # Upsert: one budget per tenant+scope+period (unique in DB);
        # setting it again updates the limit instead of duplicating.
        for _attempt in range(2):
            try:
                with self._sessions() as s:
                    b = s.scalar(select(Budget).where(
                        Budget.tenant_id == tenant_id, Budget.scope == scope,
                        Budget.scope_id == scope_id,
                        Budget.period == period).with_for_update())
                    if b is None:
                        b = Budget(tenant_id=tenant_id, scope=scope,
                                   scope_id=scope_id, period=period,
                                   limit_usd=limit_usd, hard_limit=hard_limit)
                        s.add(b)
                    else:
                        b.limit_usd = limit_usd; b.hard_limit = hard_limit
                    s.commit()
                    return self._budget_dict(b)
            except IntegrityError as exc:
                if not _is_budget_unique_conflict(exc):
                    raise  # unrelated integrity failure: never hide it
                if _attempt == 1:
                    raise RuntimeError(
                        "set_budget conflicted twice; retry") from exc
                continue  # concurrent insert won; retry as update

    def list_budgets(self, tenant_id="default"):
        tenant_id = _norm_id(tenant_id)
        # tenant_id=None: explicit admin/global view.
        with self._sessions() as s:
            q = select(Budget)
            if tenant_id is not None:
                q = q.where(Budget.tenant_id == tenant_id)
            return [self._budget_dict(b) for b in s.scalars(q)]

    @staticmethod
    def _budget_dict(b: Budget) -> dict:
        return {"id": b.id, "tenant_id": b.tenant_id, "scope": b.scope, "scope_id": b.scope_id, "period": b.period,
                "limit_usd": str(b.limit_usd), "hard_limit": b.hard_limit}

    @staticmethod
    def _period_start(budget: Budget, now=None) -> date:
        today = (now or datetime.now(timezone.utc)).date()
        return today.replace(day=1) if budget.period == "monthly" else today

    def _spent_in_period(self, s, budget: Budget) -> Decimal:
        col = UsageLog.project_id if budget.scope == "project" else UsageLog.user_id
        start = datetime.combine(self._period_start(budget),
                                 datetime.min.time(), tzinfo=timezone.utc)
        total = s.scalar(select(func.coalesce(func.sum(UsageLog.actual_cost), 0))
                         .where(col == budget.scope_id,
                                UsageLog.tenant_id == budget.tenant_id,
                                UsageLog.created_at >= start))
        return Decimal(str(total))

    def _reserved_in_period(self, s, budget):
        col = BudgetReservation.project_id if budget.scope=="project" else BudgetReservation.user_id
        start = datetime.combine(self._period_start(budget),
                                 datetime.min.time(), tzinfo=timezone.utc)
        # reconciliation_required holds still count: provider may have billed.
        total=s.scalar(select(func.coalesce(func.sum(BudgetReservation.amount_usd),0)).where(col==budget.scope_id,BudgetReservation.tenant_id==budget.tenant_id,BudgetReservation.status.in_(("reserved","reconciliation_required")),BudgetReservation.created_at>=start))
        return Decimal(str(total))

    def reserve_budget(self, project_id="default", user_id="default", estimated_cost=0,
                       tenant_id="default",
                       provider=None, model=None, pricing_version=None) -> dict:
        """Atomic hold: spent + active reservations + estimate must fit hard limits.
        Lock makes check+insert atomic in-process; SELECT..FOR UPDATE locks budget
        rows on PostgreSQL for multi-process safety (SQLite ignores FOR UPDATE).
        Pins provider/model/pricing_version: settlement prices actual usage
        with exactly that version, even if pricing changes mid-request."""
        project_id, user_id, tenant_id = (_norm_id(project_id),
                                          _norm_id(user_id), _norm_id(tenant_id))
        est = validate_money(estimated_cost, "estimated_cost")
        if provider is not None and model is not None and pricing_version is None:
            pricing_version = self.pricing.current(provider, model).version
        if pricing_version is not None:
            if provider is None or model is None:
                raise ValueError("pricing_version pin requires provider and model")
            self.pricing.get_version(provider, model, pricing_version)  # must exist
        with self._reserve_lock, self._sessions() as s:
            budgets = list(s.scalars(select(Budget).where(
                Budget.tenant_id == tenant_id,
                ((Budget.scope == "project") & (Budget.scope_id == project_id)) |
                ((Budget.scope == "user") & (Budget.scope_id == user_id))).with_for_update()))
            for b in budgets:
                if b.hard_limit and self._spent_in_period(s, b) + self._reserved_in_period(s, b) + est > b.limit_usd:
                    raise BudgetExceededError(f"Hard budget limit would be exceeded (incl. reservations) for {b.scope}={b.scope_id}")
            r = BudgetReservation(tenant_id=tenant_id, project_id=project_id,
                                  user_id=user_id, amount_usd=est,
                                  provider=provider, model=model,
                                  pricing_version=pricing_version)
            s.add(r); s.commit()
            return {"id": r.id, "tenant_id": tenant_id, "project_id": project_id, "user_id": user_id,
                    "amount_usd": str(est), "status": r.status,
                    "provider": provider, "model": model,
                    "pricing_version": pricing_version,
                    **_reconciliation_metadata(r)}

    def release_reservation(self, reservation_id) -> dict:
        """reserved -> released only, row-locked (SELECT..FOR UPDATE on
        PostgreSQL) so release cannot race settlement in another process.
        A reconciliation_required hold is NOT releasable here: the provider
        may have billed; settle it once usage is known."""
        with self._reserve_lock, self._sessions() as s:
            r = s.scalar(select(BudgetReservation).where(
                BudgetReservation.id == reservation_id).with_for_update())
            if r is None: raise ValueError("reservation not found")
            if r.status == "reserved":
                r.status = "released"; s.commit()
            elif r.status != "released":
                raise ValueError(
                    f"reservation is {r.status}; only a reserved hold can be released")
            return {"id": r.id, "status": r.status,
                    "amount_usd": str(r.amount_usd),
                    **_reconciliation_metadata(r)}

    def mark_reconciliation_required(self, reservation_id, reason="",
                                     reason_code=None) -> dict:
        """Retain the hold (it still counts against budgets) until
        settled with real usage. Never release it as if the request
        were free.

        Status + metadata commit in ONE transaction: the first
        transition stamps reconciliation_required_at, every attempt
        increments reconciliation_attempt_count, and the latest
        bounded reason_code is kept (required_at stays the first
        flag time). Repeated marks on an already-flagged hold are
        safe and never release or corrupt it. Free-form reason text
        is never persisted (see _reconciliation_reason_code)."""
        code = _reconciliation_reason_code(reason, reason_code)
        with self._reserve_lock, self._sessions() as s:
            r = s.scalar(select(BudgetReservation).where(
                BudgetReservation.id == reservation_id).with_for_update())
            if r is None: raise ValueError("reservation not found")
            if r.status not in ("reserved", "reconciliation_required"):
                raise ValueError(f"reservation already {r.status}")
            r.status = "reconciliation_required"
            if r.reconciliation_required_at is None:
                r.reconciliation_required_at = datetime.now(timezone.utc)
            r.reconciliation_reason_code = code
            r.reconciliation_attempt_count = (
                r.reconciliation_attempt_count or 0) + 1
            s.commit()
            return {"id": r.id, "status": r.status,
                    "amount_usd": str(r.amount_usd), "reason": code,
                    **_reconciliation_metadata(r)}

    # ---- stale reservation recovery (never auto-release) -----------------
    @staticmethod
    def _reservation_dict(r, now=None) -> dict:
        created = r.created_at
        age = None
        if created is not None:
            ref = now or datetime.now(timezone.utc)
            c = created if created.tzinfo else created.replace(tzinfo=timezone.utc)
            age = max(0.0, (ref - c).total_seconds())
        return {"id": r.id, "tenant_id": r.tenant_id, "project_id": r.project_id, "user_id": r.user_id,
                "amount_usd": str(r.amount_usd), "status": r.status,
                "provider": r.provider, "model": r.model,
                "pricing_version": r.pricing_version,
                "created_at": created.isoformat() if created else None,
                "age_seconds": age, **_reconciliation_metadata(r)}

    @staticmethod
    def _validate_stale_args(older_than_seconds, limit=None, offset=0):
        import math
        if (not isinstance(older_than_seconds, (int, float))
                or isinstance(older_than_seconds, bool)
                or not math.isfinite(older_than_seconds)
                or older_than_seconds < 0):
            raise ValueError("older_than_seconds must be finite and non-negative")
        if limit is not None and (not isinstance(limit, int)
                                  or isinstance(limit, bool)
                                  or not 1 <= limit <= 1000):
            raise ValueError("limit/batch_size must be an integer in 1..1000")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer")

    def list_stale_reservations(self, older_than_seconds=3600, limit=100,
                                offset=0, now=None) -> list:
        """Unresolved holds (reserved / reconciliation_required) older
        than the threshold, oldest first, paginated by limit/offset.
        Listing never changes state."""
        self._validate_stale_args(older_than_seconds, limit, offset)
        ref = now or datetime.now(timezone.utc)
        from datetime import timedelta
        cutoff = ref - timedelta(seconds=older_than_seconds)
        with self._sessions() as s:
            rows = list(s.scalars(select(BudgetReservation).where(
                BudgetReservation.status.in_(
                    ("reserved", "reconciliation_required")),
                BudgetReservation.created_at <= cutoff)
                .order_by(BudgetReservation.created_at, BudgetReservation.id)
                .limit(limit).offset(offset)))
            return [self._reservation_dict(r, ref) for r in rows]

    def flag_stale_reservations(self, older_than_seconds=3600, batch_size=100,
                                now=None) -> dict:
        """Recovery sweep, one ATOMIC batch: select stale `reserved`
        holds only (already-flagged reconciliation_required holds never
        occupy the batch, so repeated sweeps cannot starve later holds),
        row-lock them, flag them, and commit once. A concurrent settle
        either commits first (row no longer reserved, skipped by the
        conditional update) or waits on the lock — it cannot abort the
        batch halfway. Repeat while `has_more` is true.
        NEVER auto-releases: the provider may already have billed."""
        self._validate_stale_args(older_than_seconds, batch_size)
        ref = now or datetime.now(timezone.utc)
        from datetime import timedelta
        cutoff = ref - timedelta(seconds=older_than_seconds)
        with self._reserve_lock, self._sessions() as s:
            rows = list(s.scalars(select(BudgetReservation).where(
                BudgetReservation.status == "reserved",
                BudgetReservation.created_at <= cutoff)
                .order_by(BudgetReservation.created_at, BudgetReservation.id)
                .limit(batch_size)
                .with_for_update(skip_locked=True)))
            ids = [r.id for r in rows]
            snapshots = {r.id: self._reservation_dict(r, ref)
                         for r in rows}
            flagged_ids = []
            if ids:
                # Conditional transition: only rows still `reserved` move.
                result = s.execute(update(BudgetReservation).where(
                    BudgetReservation.id.in_(ids),
                    BudgetReservation.status == "reserved")
                    .values(
                        status="reconciliation_required",
                        reconciliation_required_at=func.coalesce(
                            BudgetReservation.reconciliation_required_at,
                            ref),
                        reconciliation_reason_code=
                            "unknown_provider_outcome",
                        reconciliation_attempt_count=
                            func.coalesce(
                                BudgetReservation
                                .reconciliation_attempt_count, 0) + 1))
                if result.rowcount == len(ids):
                    flagged_ids = ids
                else:  # some raced away; report only those that moved
                    s.flush()
                    flagged_ids = list(s.scalars(select(BudgetReservation.id).where(
                        BudgetReservation.id.in_(ids),
                        BudgetReservation.status == "reconciliation_required")))
            remaining = s.scalar(select(func.count(BudgetReservation.id)).where(
                BudgetReservation.status == "reserved",
                BudgetReservation.created_at <= cutoff)) or 0
            stale = [snapshots[rid] for rid in flagged_ids]
            for item in stale:
                item["status"] = "reconciliation_required"
                if not item["reconciliation_required_at"]:
                    item["reconciliation_required_at"] = ref.isoformat()
                item["reconciliation_reason_code"] = (
                    "unknown_provider_outcome")
                item["reconciliation_attempt_count"] += 1
            s.commit()  # whole batch: one transaction
        return {"flagged_ids": flagged_ids, "stale": stale,
                "auto_released": 0, "batch_size": batch_size,
                "remaining_reserved_stale": int(remaining),
                "has_more": int(remaining) > 0}

    def _get_reservation(self, reservation_id, now=None) -> dict:
        with self._sessions() as s:
            r = s.get(BudgetReservation, reservation_id)
            if r is None:
                raise ValueError("reservation not found")
            return self._reservation_dict(r, now)

    def reconcile_reservation(self, reservation_id, action, provider=None,
                              model=None, input_tokens=None,
                              output_tokens=None, cached_input_tokens=0,
                              reason="", confirm_not_billed=False,
                              reason_code=None) -> dict:
        """Operator reconciliation of an unresolved hold.

        - action="settle": real provider usage is now known (required);
          settles at the pinned pricing version.
        - action="mark_reconciliation_required": retain the hold;
          optional bounded reason_code is persisted (free-form
          reason text never is).
        - action="release_confirmed_not_billed": manual release ONLY
          with confirm_not_billed=True and a reason (operator verified
          with the provider that nothing was charged). There is no
          automatic/time-based release path.
        """
        if action == "settle":
            if provider is None or model is None or input_tokens is None \
                    or output_tokens is None:
                raise ValueError(
                    "settle requires provider, model, input_tokens, output_tokens")
            return self.settle_reservation(
                reservation_id, provider, model, input_tokens, output_tokens,
                cached_input_tokens=cached_input_tokens)
        if action == "mark_reconciliation_required":
            return self.mark_reconciliation_required(
                reservation_id, reason, reason_code=reason_code)
        if action == "release_confirmed_not_billed":
            if confirm_not_billed is not True or not str(reason).strip():
                raise ValueError(
                    "manual release requires confirm_not_billed=True and a "
                    "reason: verify with the provider that nothing was billed")
            with self._reserve_lock, self._sessions() as s:
                r = s.scalar(select(BudgetReservation).where(
                    BudgetReservation.id == reservation_id).with_for_update())
                if r is None:
                    raise ValueError("reservation not found")
                if r.status in ("reserved", "reconciliation_required"):
                    r.status = "released"; s.commit()
                elif r.status != "released":
                    raise ValueError(f"reservation already {r.status}")
                return {"id": r.id, "status": r.status,
                        "amount_usd": str(r.amount_usd), "reason": reason,
                        **_reconciliation_metadata(r)}
        raise ValueError(f"unknown reconcile action: {action!r}")

    def settle_reservation(self, reservation_id, provider, model, input_tokens,
                           output_tokens, cached_input_tokens=0,
                           estimated_input_tokens=None, estimated_cost=None) -> dict:
        """Settle a hold with actual usage in ONE transaction: usage-log
        insert + reservation settled + budget alerts commit together or not
        at all (no intermediate 'settling' state, no crash window leaving a
        log without a settled reservation or vice versa).

        Also settles a reconciliation_required hold once usage is known.
        Idempotent: settling an already-settled reservation returns the
        original log and records nothing new; the unique
        usage_logs.reservation_id constraint enforces this in the DB too.
        Actual cost uses the pricing version pinned at reserve time."""
        # Same strict validation as log_usage: bools/floats/negative or
        # non-finite values must not slip in via the settlement path.
        validate_tokens(input_tokens, output_tokens, cached_input_tokens,
                        *( () if estimated_input_tokens is None
                           else (estimated_input_tokens,)))
        if estimated_cost is not None:
            estimated_cost = validate_money(estimated_cost, "estimated_cost")
        try:
            with self._reserve_lock, self._sessions() as s:
                r = s.scalar(select(BudgetReservation).where(
                    BudgetReservation.id == reservation_id).with_for_update())
                if r is None: raise ValueError("reservation not found")
                if r.status == "settled":
                    log = s.get(UsageLog, r.usage_log_id) if r.usage_log_id else s.scalar(
                        select(UsageLog).where(UsageLog.reservation_id == r.id))
                    if log is None: raise ValueError("settled reservation has no usage log")
                    result = self._log_dict(log)
                    result["reservation"] = {
                        "id": r.id, "status": "settled",
                        **_reconciliation_metadata(r)}
                    return self._finish_log(result, log.actual_cost, estimated_cost)
                if r.status not in ("reserved", "reconciliation_required"):
                    raise ValueError(f"reservation already {r.status}")
                if r.provider is not None and (r.provider, r.model) != (provider, model):
                    raise ValueError(
                        f"reservation pinned to {r.provider}/{r.model}, "
                        f"cannot settle as {provider}/{model}")
                price = (self.pricing.get_version(provider, model, r.pricing_version)
                         if r.pricing_version is not None
                         else self.pricing.current(provider, model))
                actual = calculate_cost(price, input_tokens, output_tokens,
                                        cached_input_tokens)
                row = UsageLog(
                    provider=provider, model=model, tenant_id=r.tenant_id,
                    project_id=r.project_id, user_id=r.user_id,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    cached_input_tokens=cached_input_tokens, actual_cost=actual,
                    estimated_input_tokens=estimated_input_tokens,
                    estimated_cost=(Decimal(str(estimated_cost))
                                    if estimated_cost is not None else None),
                    pricing_version=price.version, reservation_id=r.id)
                s.add(row)
                s.flush()  # id assigned; unique reservation_id checked here
                r.status = "settled"
                r.usage_log_id = row.id
                r.settled_at = datetime.now(timezone.utc)
                alerts = self._evaluate_budgets(s, r.project_id, r.user_id, r.tenant_id)
                result = self._log_dict(row)
                s.commit()  # log + settled + alerts: single atomic commit
        except IntegrityError:
            # A concurrent settlement won the unique constraint; its log is
            # the one true record — return it (idempotent retry semantics).
            with self._sessions() as s:
                log = s.scalar(select(UsageLog).where(
                    UsageLog.reservation_id == reservation_id))
                if log is None: raise
                result = self._log_dict(log)
                r = s.get(BudgetReservation, reservation_id)
                result["reservation"] = {
                    "id": reservation_id, "status": "settled",
                    **(_reconciliation_metadata(r) if r else {
                        "reconciliation_required_at": None,
                        "reconciliation_reason_code": None,
                        "reconciliation_attempt_count": 0})}
                return self._finish_log(result, log.actual_cost, estimated_cost)
        result["alerts_triggered"] = alerts
        result["reservation"] = {"id": reservation_id, "status": "settled",
                                 **_reconciliation_metadata(r)}
        return self._finish_log(result, actual, estimated_cost)

    def check_budget(self, project_id="default", user_id="default",
                     estimated_cost=None, tenant_id="default") -> dict:
        """Pre-request check. Hard limit + estimate over limit => blocked."""
        project_id, user_id, tenant_id = (_norm_id(project_id),
                                          _norm_id(user_id), _norm_id(tenant_id))
        est = validate_money(estimated_cost, "estimated_cost") if estimated_cost is not None else Decimal(0)
        checks = []
        with self._sessions() as s:
            budgets = list(s.scalars(select(Budget).where(
                Budget.tenant_id == tenant_id,
                ((Budget.scope == "project") & (Budget.scope_id == project_id)) |
                ((Budget.scope == "user") & (Budget.scope_id == user_id)))))
            for b in budgets:
                spent = self._spent_in_period(s, b)
                reserved = self._reserved_in_period(s, b)
                projected = spent + reserved + est
                pct = float(projected / b.limit_usd * 100) if b.limit_usd else 100.0
                blocked = bool(b.hard_limit and projected > b.limit_usd)
                checks.append({**self._budget_dict(b), "spent_usd": str(spent), "reserved_usd": str(reserved),
                               "projected_usd": str(projected),
                               "percent_used": round(pct, 2), "blocked": blocked,
                               "thresholds_crossed": [t for t in ALERT_THRESHOLDS if pct >= t]})
        return {"allowed": not any(c["blocked"] for c in checks), "checks": checks}

    def enforce_budget(self, project_id="default", user_id="default", estimated_cost=None,
                       tenant_id="default"):
        result = self.check_budget(project_id, user_id, estimated_cost, tenant_id=tenant_id)
        if not result["allowed"]:
            raise BudgetExceededError(
                f"Hard budget limit would be exceeded for project={project_id} user={user_id}: "
                f"{result['checks']}")
        return result

    def _evaluate_budgets(self, s, project_id, user_id, tenant_id="default"):
        """Record 50/80/100% alerts once per budget+period+threshold."""
        triggered = []
        budgets = list(s.scalars(select(Budget).where(
            Budget.tenant_id == tenant_id,
            ((Budget.scope == "project") & (Budget.scope_id == project_id)) |
            ((Budget.scope == "user") & (Budget.scope_id == user_id)))))
        for b in budgets:
            spent = self._spent_in_period(s, b)
            if not b.limit_usd:
                continue
            pct = float(spent / b.limit_usd * 100)
            period_start = self._period_start(b)
            for t in ALERT_THRESHOLDS:
                if pct < t or s.scalar(select(Alert).where(
                        Alert.tenant_id == b.tenant_id,
                        Alert.budget_id == b.id,
                        Alert.period_start == period_start,
                        Alert.threshold_pct == t)):
                    continue
                try:  # savepoint: a concurrent alert must not abort settlement
                    with s.begin_nested():
                        s.add(Alert(tenant_id=b.tenant_id, budget_id=b.id, period_start=period_start,
                                    threshold_pct=t, spent_usd=spent))
                        s.flush()
                except IntegrityError:
                    continue
                triggered.append({"budget_id": b.id, "tenant_id": b.tenant_id, "scope": b.scope,
                                  "scope_id": b.scope_id, "threshold_pct": t,
                                  "period_start": period_start.isoformat(),
                                  "spent_usd": str(spent), "limit_usd": str(b.limit_usd)})
        s.flush()  # caller commits: alerts are atomic with the usage log
        return triggered
