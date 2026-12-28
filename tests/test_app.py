"""python -m pytest"""
import numpy as np
from fastapi.testclient import TestClient
from app import language
from app.agents import T_NAME
from app.planner import MAX_SHARE, make_plan
from app.server import TODAY, app, desk
from pipeline.features import snapshot

web = TestClient(app)
GOAL = "We are launching a sunscreen for college students and we have ₹10 lakh."


def start():
    return web.post("/api/plan", json={"text": GOAL}).json()


def test_budget_formats():
    for text, want in {"₹10 lakh": 1_000_000, "₹6,00,000": 600_000, "10L": 1_000_000, "1.5 crore": 15_000_000, "Rs 50000": 50_000}.items():
        assert language.read_budget(text) == want
    assert language.read_budget("no money mentioned") is None


def test_plan_stays_in_budget():
    r = start()
    assert r["plan"]["lines"] and r["plan"]["spent"] <= 1_000_000
    assert all(l["spend"] <= MAX_SHARE * 1_000_000 for l in r["plan"]["lines"])
    r = web.post("/api/change", json={"text": "Cut the budget to ₹6,00,000", "brief": r["brief"]}).json()
    assert r["plan"]["spent"] <= 600_000


def test_remove_and_why_not():
    r = start()
    name = r["plan"]["lines"][0]["creator"]
    r2 = web.post("/api/change", json={"text": f"remove {name}", "brief": r["brief"]}).json()
    assert name not in [l["creator"] for l in r2["plan"]["lines"]]
    r3 = web.post("/api/change", json={"text": f"why not {name}?", "brief": r2["brief"]}).json()
    assert name in r3["note"]


def test_unclear_goal_gets_a_question():
    assert "need" in web.post("/api/plan", json={"text": "help me please"}).json()


def test_plan_follows_the_model():
    """If the prediction for a pick collapses, the plan must change."""
    b = start()["brief"]
    before = make_plan(desk, TODAY, b)
    p = desk.look(TODAY, b["topics"])["people"][before["lines"][0]["creator"]]
    keep = p["views"], p["low"], p["high"]
    p["views"], p["low"], p["high"] = 1.0, 1.0, 1.0
    after = make_plan(desk, TODAY, b)
    p["views"], p["low"], p["high"] = keep
    assert before["lines"][0]["creator"] not in [l["creator"] for l in after["lines"]]


def test_no_peeking():
    """Changing the future must not change what we knew on the day."""
    c = {k: v.copy() for k, v in next(iter(desk.data.creators.values())).items()}
    a = snapshot(c, TODAY)
    c["logv"][c["date"] >= TODAY - np.timedelta64(14, "D")] = 99
    c["subs"][c["week"] >= TODAY] = 1e9
    b = snapshot(c, TODAY)
    assert a["usual"] == b["usual"] and a["log_subs"] == b["log_subs"] and np.allclose(a["topic_fx"], b["topic_fx"])
