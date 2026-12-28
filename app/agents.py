"""The three specialists. Each answers one question about a creator or a topic on a given day."""
import zlib
import numpy as np
from pipeline.features import F_IDX, FEATURES, T_IDX, row, snapshot

MIN_FIT = .10      # at least 1 in 10 recent posts must be on the brand's topics
T_NAME, F_NAME = {v: k for k, v in T_IDX.items()}, {v: k for k, v in F_IDX.items()}
DAY = np.timedelta64(1, "D")


# ---------- Trend Scout ----------
def damped_forecast(y, weeks=4, a=.35, b=.1, phi=.85):
    """Smooths the past, carries the current direction forward, and lets it fade."""
    level, slope = y[0], 0.0
    for v in y[1:]:
        new = a * v + (1 - a) * (level + phi * slope)
        slope = b * (new - level) + (1 - b) * phi * slope
        level = new
    return np.array([level + slope * sum(phi ** j for j in range(1, h + 1)) for h in range(1, weeks + 1)])


def trend_scout(data, day):
    """Expected change in each topic's share of posts: next 4 weeks against the last 4."""
    s = data.topic_share(day)
    out = {}
    for t, i in T_IDX.items():
        if t == "other" or len(s) < 12:
            continue
        growth = float(np.exp(damped_forecast(np.log(s[-52:, i])).mean()) / s[-4:, i].mean() - 1)
        out[t] = {"growth": growth, "direction": "rising" if growth > .05 else "falling" if growth < -.05 else "steady"}
    return out


# ---------- Campaign Auditor ----------
def audit_facts(c, day):
    """Plain measurements the auditor compares across creators."""
    w = np.searchsorted(c["week"], np.datetime64(day, "D"))
    n = np.searchsorted(c["date"], np.datetime64(day, "D") - 14 * DAY)
    gain, views, subs = c["dsubs"][max(0, w - 26):w], c["dviews"][max(0, w - 26):w], c["subs"][max(0, w - 26):w]
    jump = jump_views = 0.0
    if len(gain) >= 8 and subs[0] > 0:
        k = int(np.nanargmax(gain))
        jump = float(gain[k] / max(subs[k], 1))
        jump_views = float(views[k] / max(np.nanmedian(views), 1))
    v, l = c["views"][max(0, n - 20):n], c["likes"][max(0, n - 20):n]
    return {"jump": jump, "jump_views": jump_views, "like_rate": float(l.sum() / max(v.sum(), 1))}


def campaign_auditor(facts, all_like_rates):
    """'check' means look closer. It is a question to ask, not an accusation."""
    logs = np.log(all_like_rates[all_like_rates > 0])
    mid = np.median(logs)
    # Zero likes on every video means the creator hides them, which is not a warning sign
    z = (np.log(facts["like_rate"]) - mid) / (1.4826 * np.median(np.abs(logs - mid)) + 1e-9) if facts["like_rate"] > 0 else 0
    why = []
    if facts["jump"] > .08 and facts["jump_views"] < 1.6:
        why.append(f"gained {facts['jump']:.0%} of their followers in one week without a matching rise in views")
    if z < -2.5:
        why.append(f"gets likes from only {facts['like_rate']:.1%} of viewers, far fewer than similar creators")
    return {"status": ["ok", "check", "hold"][len(why)], "why": why}


# ---------- Influencer Intel ----------
def simulated_price(name, subs):
    """Invented price for one post. Grows with followers, with a fixed +/-25% per creator."""
    wobble = .75 + .5 * (zlib.crc32(name.encode()) % 1000) / 1000
    return int(round(10.67 * subs ** .75 * wobble / 500) * 500)


def influencer_intel(data, model, day, topics):
    """Finds each creator's best topic for this brief and predicts one post's views."""
    mom = data.momentum(day)
    wanted = [T_IDX[t] for t in topics]
    rows, tags, people = [], [], {}
    for name, c in data.creators.items():
        s = snapshot(c, day)
        if s is None or np.isnan(s["log_subs"]) or s["days_since_post"] > 45:
            continue
        people[name] = s
        if s["topic_n"][wanted].sum() < MIN_FIT * s["topic_n"].sum():
            continue
        for t in wanted:
            if s["topic_n"][t] < 2:           # must have made this kind of content before
                continue
            for f in F_NAME:
                if s["format_n"][f] >= 2:
                    rows.append(row(s, t, f, mom)); tags.append((name, t, f, s["format_n"][f]))
    if not rows:
        return {}, people
    guess = {}
    for (name, t, f, n), l, m, h in zip(tags, *model.predict(rows)):
        guess.setdefault((name, t), []).append((n, f, l, m, h))
    best = {}
    for (name, t), g in guess.items():
        # The numbers cover the creator's usual mix of formats. Quoting only the best-looking
        # format would promise too much; it is given as advice instead.
        w = np.array([x[0] for x in g], float)
        l, m, h = (float(np.average([x[i] for x in g], weights=w)) for i in (2, 3, 4))
        if name in best and m <= best[name]["lift_log"]:
            continue
        s, top = people[name], max((x for x in g if x[1] != F_IDX["other"]), key=lambda x: x[3], default=None)
        best[name] = dict(
            creator=name, topic=T_NAME[t], format=F_NAME[top[1]] if top else None, lift_log=m, lift=float(np.expm1(m)),
            low=float(np.expm1(s["usual"] + l)), views=float(np.expm1(s["usual"] + m)), high=float(np.expm1(s["usual"] + h)),
            usual=float(np.expm1(s["usual"])), average=float(np.expm1(s["average"])),
            topic_posts=int(s["topic_n"][t]), followers=int(round(np.exp(s["log_subs"]))),
            fit=float(s["topic_n"][wanted].sum() / s["topic_n"].sum()))
        best[name]["price"] = simulated_price(name, best[name]["followers"])
    return best, people
