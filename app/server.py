"""The web app.   uvicorn app.server:app"""
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app import language
from app.planner import Desk, make_plan, rupees, what_happened, why_not
from pipeline.features import Data
from pipeline.train import Model
from pipeline.topics import TOPICS

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Spend It Right")
data, model = Data(ROOT / "data"), Model(ROOT / "models")
desk = Desk(data, model)
TODAY = np.datetime64(model.info["test_from"], "D")     # the app's "today": the model has seen nothing after this


class Brief(BaseModel):
    goal: str = Field("", max_length=300)
    topics: list[str] = Field(min_length=1, max_length=6)
    budget: int = Field(ge=20_000, le=100_000_000)
    metric: str = Field("views", pattern="^(views|likes)$")
    risk: str = Field("balanced", pattern="^(safer|balanced|bolder)$")
    max_creators: int = Field(6, ge=1, le=10)
    include: list[str] = Field([], max_length=10)
    exclude: list[str] = Field([], max_length=50)
    assumed: list[str] = Field([], max_length=5)


class Ask(BaseModel):
    text: str = Field(min_length=2, max_length=600)
    brief: Brief | None = None


def check(brief):
    if any(t not in TOPICS for t in brief["topics"]):
        raise HTTPException(422, "Unknown topic")
    return brief


def question(brief, plan):
    """Asks views-or-likes only if the answer would really change who gets the money."""
    if "like" in brief["goal"].lower() or "view" in brief["goal"].lower() or brief["include"] or brief["exclude"]:
        return None
    other = "likes" if brief["metric"] == "views" else "views"
    now = {l["creator"] for l in plan["lines"]}
    alt = {l["creator"] for l in make_plan(desk, TODAY, {**brief, "metric": other})["lines"]}
    n = len(now - alt)
    if n < 2:
        return None
    return {"text": f"Do you care more about views or likes? I assumed {brief['metric']}. Choosing {other} would change {n} of your {len(now)} creators.",
            "say": f"I care more about {other}", "label": f"Switch to {other}"}


def answer(brief, note=None, offer=None, first=False):
    plan = make_plan(desk, TODAY, brief)
    return dict(brief=brief, plan=plan, note=note, offer=offer, question=question(brief, plan) if first else None)


@app.get("/")
def home():
    return FileResponse(ROOT / "app/static/index.html")


@app.get("/api/info")
def info():
    return dict(source=data.source, today=str(TODAY), creators=len(data.creators))


@app.post("/api/plan")
def plan(ask: Ask):
    b = language.read_brief(ask.text)
    if b is None:
        return dict(need="What are you selling? One word is enough, like sunscreen, shoes or snacks.")
    if not 20_000 <= b["budget"] <= 100_000_000:
        return dict(need="I can plan budgets from ₹20,000 to ₹10,00,00,000. What would you like to spend?")
    return answer(b, first=True)


@app.post("/api/change")
def change(ask: Ask):
    if ask.brief is None:
        raise HTTPException(422, "Missing plan")
    b, c = check(ask.brief.model_dump()), language.read_change(ask.text)
    a, who, old = c["action"], c["creator"], make_plan(desk, TODAY, ask.brief.model_dump())
    if a in ("why_not", "remove", "add") and not who:
        return answer(b, "Which creator do you mean? Use their number, like Creator 0042.")
    if a in ("remove", "add", "why_not") and who not in data.creators:
        return answer(b, f"I can't find {who} in the data.")
    if a == "why_not":
        offer, text = why_not(desk, TODAY, b, old, who)
        return answer(b, text, offer)
    if a == "budget":
        if not 20_000 <= c["budget"] <= 100_000_000:
            return answer(b, "I can plan budgets from ₹20,000 to ₹10,00,00,000.")
        b["budget"], b["assumed"] = c["budget"], []
    elif a == "remove":
        b["exclude"] = [*b["exclude"], who][-50:]; b["include"] = [x for x in b["include"] if x != who]
    elif a == "add":
        trial = {**b, "include": [*b["include"], who][-10:], "exclude": [x for x in b["exclude"] if x != who]}
        if who not in [l["creator"] for l in make_plan(desk, TODAY, trial)["lines"]]:
            return answer(b, why_not(desk, TODAY, b, old, who)[1])
        b = trial
    elif a == "fewer": b["max_creators"] = max(1, min(b["max_creators"], len(old["lines"])) - 2)
    elif a == "more": b["max_creators"] = min(10, b["max_creators"] + 2)
    elif a in ("safer", "bolder"): b["risk"] = a
    elif a in ("likes", "views"): b["metric"] = a
    elif a == "topic" and c["topics"]: b["topics"] = c["topics"][:3]
    else:
        return answer(b, "I didn't follow that. You can change the budget, ask about a creator, remove one, or ask for a safer plan.")
    out = answer(b)
    out["note"] = describe(old, out["plan"], ask.brief.budget, b)
    return out


def describe(old, new, old_budget, b):
    was, now = {l["creator"] for l in old["lines"]}, {l["creator"] for l in new["lines"]}
    if not now:
        return "Nobody fits that. Try a bigger budget or a wider topic."
    bits = []
    if b["budget"] != old_budget: bits.append(f"The budget is now {rupees(b['budget'])}.")
    if was - now: bits.append("Out: " + ", ".join(sorted(was - now)) + ".")
    if now - was: bits.append("In: " + ", ".join(sorted(now - was)) + ".")
    if was == now: bits.append("The same creators still come out on top.")
    if was == now and old["total"] == new["total"]: return " ".join(bits)
    bits.append(f"The middle estimate moves from {old['total'][1]:,} to {new['total'][1]:,} views.")
    return " ".join(bits)


@app.post("/api/reveal")
def reveal(brief: Brief):
    b = check(brief.model_dump())
    return what_happened(desk, make_plan(desk, TODAY, b), b["topics"])
