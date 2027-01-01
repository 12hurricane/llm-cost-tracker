import threading
from decimal import Decimal
import pytest
from app.service import BudgetExceededError, CostTracker
from app.sdk import ProviderRejectedError, TrackedClient
from app.store import make_session_factory

def tracker(limit="1.00"):
    t=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    t.set_budget("project","p",limit,hard_limit=True); return t

def test_reserve_blocks_second_and_release_frees():
    t=tracker(); r=t.reserve_budget("p","u","0.80")
    with pytest.raises(BudgetExceededError): t.reserve_budget("p","u","0.30")
    assert t.check_budget("p","u")["checks"][0]["reserved_usd"]=="0.80000000"
    t.release_reservation(r["id"]); t.reserve_budget("p","u","0.30")

def test_settle_logs_actual_and_double_settle_is_idempotent():
    t=tracker("10"); r=t.reserve_budget("p","u","0.01")
    log=t.settle_reservation(r["id"],"groq","llama-3.3-70b-versatile",1000,100)
    assert log["reservation"]["status"]=="settled" and Decimal(log["actual_cost_usd"])>0
    again=t.settle_reservation(r["id"],"groq","llama-3.3-70b-versatile",1,1)
    assert again["id"]==log["id"]  # retry returns original, no duplicate spend
    assert t.spending("project","p")["requests"]==1

def test_concurrent_reservations_never_exceed_hard_limit():
    t=tracker("1.00"); ok=[]
    def go():
        try: ok.append(t.reserve_budget("p","u","0.40"))
        except BudgetExceededError: pass
    threads=[threading.Thread(target=go) for _ in range(10)]
    [x.start() for x in threads]; [x.join() for x in threads]
    assert len(ok)==2  # 2x0.40 fits, third would exceed

def test_sdk_releases_on_confirmed_provider_rejection():
    t=tracker("10"); c=TrackedClient(t,"groq","llama-3.3-70b-versatile",project_id="p",user_id="u")
    with pytest.raises(ProviderRejectedError): c.call(lambda: (_ for _ in ()).throw(ProviderRejectedError("invalid request")),prompt="hi")
    assert Decimal(t.check_budget("p","u")["checks"][0]["reserved_usd"])==0
