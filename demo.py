"""Demo: estimate -> budget check -> log actual -> spending. No API key needed.
Run: python demo.py   (uses in-memory DB, synthetic usage numbers)
"""
from app.service import CostTracker
from app.store import make_session_factory

tracker = CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
tracker.set_budget("project", "hr-rag", "50.00", period="monthly", hard_limit=True)

est = tracker.estimate("groq", "llama-3.3-70b-versatile",
                       prompt="How many leave days can I carry over?",
                       expected_output_tokens=150)
print("Estimate:", est)
print("Budget check:", tracker.check_budget("hr-rag", estimated_cost=est["estimated_cost_usd"]))

log = tracker.log_usage("groq", "llama-3.3-70b-versatile", input_tokens=820,
                        output_tokens=140, project_id="hr-rag", user_id="tariq",
                        estimated_input_tokens=est["estimated_input_tokens"],
                        estimated_cost=est["estimated_cost_usd"])
print("Logged actual:", log)
print("Project spending:", tracker.spending("project", "hr-rag"))
