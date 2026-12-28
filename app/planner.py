"""Turns the three specialists' answers into one spending plan."""
import numpy as np
from pipeline.features import T_IDX
from app.agents import audit_facts, campaign_auditor, influencer_intel, trend_scout

UNIT = 1000                       # budget is split in steps of Rs 1,000
REPEAT = [1.0, .85, .7]           # assumption: a 2nd and 3rd post for the same brand earn a bit less
MAX_SHARE, CHECK_SHARE = .35, .15 # most of the budget one creator can get; less if numbers need checking
RISK = {"safer": .8, "balanced": .3, "bolder": 0.0}   # weight on the low end of the range


class Desk:
    """Loads once and remembers the specialists' answers per day and topic set."""
    def __init__(self, data, model):
        self.data, self.model, self.memo = data, model, {}

    def look(self, day, topics):
        key = (str(day), tuple(sorted(topics)))
        if key not in self.memo:
            trends = trend_scout(self.data, day)
            keep = [t for t in topics if trends.get(t, {}).get("direction") != "falling"] or list(topics)
            people, seen = influencer_intel(self.data, self.model, day, keep)
            facts = {n: audit_facts(self.data.creators[n], day) for n in seen}
            rates = np.array([f["like_rate"] for f in facts.values()])
            for n, p in people.items():
                p["audit"] = campaign_auditor(facts[n], rates)
                p["like_rate"], p["trend"] = facts[n]["like_rate"], trends[p["topic"]]
            self.memo[key] = dict(trends=trends, people=people, seen=set(seen), dropped=[t for t in topics if t not in keep])
        return self.memo[key]


def mean_views(p):
    """Average result to expect, from the low, middle and high guesses (Swanson's 30-40-30 rule).

    The middle guess ignores the chance of a big hit; the average counts it.
    """
    return .3 * p["low"] + .4 * p["views"] + .3 * p["high"]


def worth(p, brief, value=mean_views):
    """What one post is worth to this brief: views (or likes), leaning on the low end when asked to be safe."""
    w = RISK[brief["risk"]]
    if p["audit"]["status"] == "check":
        w = min(1, w + .3)        # numbers in question: trust the optimistic side less
    v = (1 - w) * value(p) + w * p["low"]
    return v * (p["like_rate"] if brief["metric"] == "likes" else 1) * (.7 + .3 * p["fit"])


def options(p, brief, value=mean_views):
    share = CHECK_SHARE if p["audit"]["status"] == "check" else MAX_SHARE
    most = 1 if p["audit"]["status"] == "check" else 3
    out = []
    for k in range(1, most + 1):
        if k * p["price"] <= share * brief["budget"]:
            out.append((k, -(-k * p["price"] // UNIT), worth(p, brief, value) * sum(REPEAT[:k])))
    return out


def solve(people, brief, value=mean_views):
    """Exact knapsack: best total worth within the budget and the number of creators."""
    forced = [n for n in brief["include"] if n in people]
    picks, budget, slots = {}, brief["budget"] // UNIT, brief["max_creators"]
    for n in forced:
        cost = -(-people[n]["price"] // UNIT)
        if cost <= budget and slots:
            picks[n] = 1; budget -= cost; slots -= 1
    pool = [(n, options(p, brief, value)) for n, p in people.items()
            if n not in forced and n not in brief["exclude"] and p["audit"]["status"] != "hold"]
    pool = [(n, o) for n, o in pool if o]
    best = np.zeros((slots + 1, budget + 1))
    took = np.zeros((len(pool), slots + 1, budget + 1), np.int8)
    for i, (_, opts) in enumerate(pool):
        new = best.copy()
        for k, cost, value in opts:
            if cost > budget:
                continue
            cand = np.full_like(best, -1.0)
            cand[1:, cost:] = best[:-1, :budget + 1 - cost] + value
            better = cand > new
            new[better] = cand[better]; took[i][better] = k
        best = new
    s, b = slots, budget
    for i in range(len(pool) - 1, -1, -1):
        k = int(took[i, s, b])
        if k:
            n, opts = pool[i]
            picks[n] = k
            b -= next(c for kk, c, _ in opts if kk == k); s -= 1
    return picks


def total_range(lines):
    """80% range for the whole plan. Assumes creators do well or badly independently."""
    rng, total = np.random.default_rng(0), np.zeros(8000)
    for p in lines:
        z = rng.standard_normal(8000)
        up, down = np.log(p["high"] / p["views"]) / 1.2816, np.log(p["views"] / max(p["low"], 1)) / 1.2816
        total += p["views"] * np.exp(np.where(z > 0, z * up, z * down)) * sum(REPEAT[:p["posts"]])
    return [int(q) for q in np.quantile(total, [.1, .5, .9])]


def make_plan(desk, day, brief):
    look = desk.look(day, brief["topics"])
    people = look["people"]
    picks = solve(people, brief)
    lines = []
    for n, k in sorted(picks.items(), key=lambda x: -x[1] * people[x[0]]["price"]):
        p = people[n]
        lines.append({**p, "posts": k, "spend": k * p["price"], "expected": int(p["views"] * sum(REPEAT[:k])),
                      "expected_likes": int(p["views"] * p["like_rate"] * sum(REPEAT[:k]))})
    spent = sum(l["spend"] for l in lines)
    plan = dict(day=str(day), lines=lines, spent=spent, left=brief["budget"] - spent,
                total=total_range(lines) if lines else [0, 0, 0], likes=sum(l["expected_likes"] for l in lines),
                trends={t: look["trends"].get(t) for t in brief["topics"]}, dropped_topics=look["dropped"],
                considered=len(people), seen=len(look["seen"]))
    plan["passed_over"] = passed_over(people, picks, brief)
    plan["risks"] = risks(lines)
    return plan


def passed_over(people, picks, brief):
    """What we gave up: the biggest fitting name, and the best creator held back by the auditor."""
    rest = [p for n, p in people.items() if n not in picks and n not in brief["exclude"]]
    out = []
    big = max(rest, key=lambda p: p["followers"], default=None)
    if big:
        out.append({"creator": big["creator"], "kind": "most followed", "why": reason_against(big, brief)})
    held = [p for p in rest if p["audit"]["status"] != "ok" and p is not big]
    if held:
        h = max(held, key=lambda p: p["views"] / p["price"])
        out.append({"creator": h["creator"], "kind": "numbers need checking", "why": reason_against(h, brief)})
    return out


def per_thousand(p):
    return p["price"] / max(p["views"], 1) * 1000


def reason_against(p, brief):
    if p["audit"]["status"] == "hold":
        return "Two things look unusual: " + " and ".join(p["audit"]["why"]) + "."
    if not options(p, brief):
        return f"One post costs about {rupees(p['price'])}, more than the share of the budget I allow for one creator."
    text = f"Each 1,000 expected views would cost {rupees(round(per_thousand(p)))}, and the money goes further elsewhere."
    return text + (f" Also, this creator {p['audit']['why'][0]}." if p["audit"]["why"] else "")


def risks(lines):
    out = []
    if not lines:
        return out
    top = lines[0]
    out.append(f"{top['creator']} gets the most money. If they land near {top['low']:,.0f} views a post, the whole plan suffers.")
    thin = min(lines, key=lambda l: l["topic_posts"])
    if thin["topic_posts"] < 8:
        out.append(f"{thin['creator']} has only {thin['topic_posts']} recent {thin['topic']} posts, so I am less sure about them.")
    for l in lines:
        if l["audit"]["status"] == "check":
            out.append(f"{l['creator']} {l['audit']['why'][0]}. Ask for their audience report before paying.")
    return out[:3]


def why_not(desk, day, brief, plan, name):
    """Answers 'why not them?' by actually building the plan with them in it."""
    if name not in desk.data.creators:
        return None, f"I can't find {name} in the data."
    if name in [l["creator"] for l in plan["lines"]]:
        return None, f"{name} is already in the plan."
    look = desk.look(day, brief["topics"])
    p = look["people"].get(name)
    if p is None:
        if name not in look["seen"]:
            return None, f"{name} has too little recent activity for me to predict anything honest."
        return None, f"{name} rarely posts about {' or '.join(brief['topics'])}, so they are a poor fit for this brand."
    trial = make_plan(desk, day, {**brief, "include": brief["include"] + [name], "exclude": [e for e in brief["exclude"] if e != name]})
    if name not in [l["creator"] for l in trial["lines"]]:
        return None, f"{name} costs {rupees(p['price'])} for one post, which doesn't fit the budget that is left."
    gap = plan["total"][1] - trial["total"][1]
    text = f"{reason_against(p, brief)} With {name} in, the plan's middle estimate goes from {plan['total'][1]:,} to {trial['total'][1]:,} views."
    return {"creator": name, "text": f"Add {name}"}, text + (" It's a small difference, so if you like them, it's a fair choice." if gap < .05 * max(plan["total"][1], 1) else "")


def rupees(n):
    s = str(int(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while head:
            parts.insert(0, head[-2:]); head = head[:-2]
        s = ",".join(parts) + "," + tail
    return "₹" + s


def real_posts(c, day, topics, window=60):
    """Views of the posts a creator really made on these topics in the 60 days after `day`."""
    i, j = np.searchsorted(c["date"], [day, day + np.timedelta64(window, "D")])
    return c["views"][i:j][np.isin(c["topic"][i:j], [T_IDX[t] for t in topics])]


def what_happened(desk, plan, topics):
    """Real views of each pick's next posts. Only possible because the plan is dated in the past."""
    day, out = np.datetime64(plan["day"], "D"), []
    for l in plan["lines"]:
        v = real_posts(desk.data.creators[l["creator"]], day, topics)[:l["posts"]]
        out.append({"creator": l["creator"], "low": l["low"], "views": l["views"], "high": l["high"],
                    "actual": float(v.mean()) if len(v) else None})
    return out
