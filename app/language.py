"""Reads what the manager writes. A language model is used if a key is set; simple rules are the fallback.

The model only fills in fields. It never supplies a number: budgets are read by the
rules below, and every other figure comes from the planner.
"""
import json, os, re
import httpx
from pipeline.topics import TOPICS

HINTS = {
    "suncare": ["sunscreen", "sun screen", "spf", "sunblock", "tan"], "skincare": ["skin", "face wash", "serum", "acne", "moistur", "cream"],
    "makeup": ["makeup", "lipstick", "kajal", "foundation", "cosmetic", "beauty"], "hair": ["hair", "shampoo", "conditioner"],
    "nails": ["nail"], "fashion": ["cloth", "fashion", "shoes", "sneaker", "kurta", "outfit", "jewel", "wear"],
    "wellness": ["fitness", "gym", "protein", "yoga", "health", "supplement"], "student life": ["college", "student", "campus", "school"],
    "home and diy": ["home", "decor", "diy", "craft", "furniture", "cleaning"], "food": ["food", "snack", "spice", "recipe", "kitchen", "drink", "tea", "coffee"],
}
RELATED = {"suncare": ["skincare"], "skincare": ["suncare"], "nails": ["makeup"]}


def read_budget(text):
    t = text.lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|l|thousand|k)\b", t)
    if m:
        u = m.group(2)
        return int(float(m.group(1)) * (1e7 if u.startswith("cr") else 1e5 if u[0] == "l" else 1e3))
    m = re.search(r"(?:₹|rs\.?|inr)\s*(\d{4,})", t) or re.search(r"\b(\d{5,})\b", t)
    return int(m.group(1)) if m else None


def read_topics(text):
    t = text.lower()
    return [k for k, ws in HINTS.items() if any(re.search(r"\b" + w, t) for w in ws)]


def read_creator(text):
    m = re.search(r"creator\s*#?\s*(\d{1,4})", text.lower())
    return f"Creator {int(m.group(1)):04d}" if m else None


def ask_model(system, text):
    url, key, name = (os.getenv(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
    if not (url and key and name):
        return None
    try:
        r = httpx.post(url.rstrip("/") + "/chat/completions", timeout=12, headers={"Authorization": f"Bearer {key}"},
                       json={"model": name, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": text[:1500]}]})
        r.raise_for_status()
        return json.loads(re.search(r"\{.*\}", r.json()["choices"][0]["message"]["content"], re.S).group(0))
    except Exception:
        return None          # the rules below take over


BRIEF_PROMPT = ("Read a brand manager's campaign goal. Reply with JSON only: "
                '{"topics": [1-3 of ' + json.dumps(list(TOPICS)) + '], "metric": "views" or "likes", "risk": "safer"|"balanced"|"bolder"}. '
                "Choose the content topics whose creators would suit the product and audience. Never output a number.")
CHANGE_PROMPT = ("A brand manager is talking about a creator spending plan. Reply with JSON only: "
                 '{"action": one of "why_not","remove","add","budget","fewer","more","safer","bolder","likes","views","topic","undo","unknown", '
                 '"topics": [any of ' + json.dumps(list(TOPICS)) + "]}. Never output a number.")


def read_brief(text):
    found, guess = read_topics(text), ask_model(BRIEF_PROMPT, text) or {}
    picked = [t for t in guess.get("topics", []) if t in TOPICS] if isinstance(guess.get("topics"), list) else []
    topics, assumed = (picked or found)[:3], []
    for t in list(topics):
        topics += [r for r in RELATED.get(t, []) if r not in topics]
    if not topics:
        return None
    budget = read_budget(text)
    if not budget:
        budget = 1_000_000
        assumed.append("You didn't mention a budget, so I used ₹10,00,000.")
    metric = guess.get("metric") if guess.get("metric") in ("views", "likes") else "likes" if re.search(r"\b(likes|engagement)\b", text.lower()) else "views"
    risk = guess.get("risk") if guess.get("risk") in ("safer", "balanced", "bolder") else "balanced"
    return dict(goal=text.strip()[:300], topics=topics, budget=budget, metric=metric, risk=risk,
                max_creators=6, include=[], exclude=[], assumed=assumed)


RULES = [("why_not", r"\bwhy (not|isn'?t|is not|didn'?t|did you (skip|leave|drop))|what about"), ("undo", r"\bundo|go back|previous plan"),
         ("remove", r"\b(remove|drop|exclude|without|skip|don'?t (want|like|use))\b"), ("add", r"\b(add|include|bring in|keep)\b.*creator"),
         ("fewer", r"\bfewer|less creators|too many"), ("more", r"\bmore creators|spread"), ("safer", r"\bsafe|less risk|careful|certain"),
         ("bolder", r"\bbold|more risk|aggressive|bigger reach"), ("likes", r"\blikes|engagement"), ("views", r"\bviews|reach")]


def read_change(text):
    budget, who, t = read_budget(re.sub(r"creator\s*#?\s*\d+", "", text, flags=re.I)), read_creator(text), text.lower()
    action = "budget" if budget else next((a for a, rx in RULES if re.search(rx, t)), None)
    topics = read_topics(text)
    if not action:
        guess = ask_model(CHANGE_PROMPT, text) or {}
        action = guess.get("action") or ("topic" if topics else "why_not" if who else "unknown")
        if isinstance(guess.get("topics"), list):
            topics = topics or [x for x in guess["topics"] if x in TOPICS]
    return dict(action=action, creator=who, budget=budget, topics=topics)
