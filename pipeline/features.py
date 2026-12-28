"""What we knew about a creator on a given day.

Training, testing and the live app all call snapshot(), so the model never
sees something in training that the app could not know when making a plan.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pipeline.topics import TOPICS, FORMATS

DAY = np.timedelta64(1, "D")
SETTLE = 14          # posts younger than this are ignored: their views are still climbing
MIN_HISTORY = 8
T_IDX = {t: i for i, t in enumerate([*TOPICS, "other"])}
F_IDX = {f: i for i, f in enumerate([*FORMATS, "other"])}
FEATURES = ["recent_vs_usual", "average_vs_usual", "spread", "usual_views", "days_since_post", "posts_per_month",
            "log_subs", "subs_growth", "views_per_sub", "topic", "topic_count", "topic_lift",
            "format", "format_count", "format_lift", "topic_momentum"]


class Data:
    def __init__(self, folder="data"):
        folder = Path(folder)
        self.source = json.load(open(folder / "source.json"))
        posts = pd.read_parquet(folder / "posts.parquet").sort_values(["creator", "date"])
        weekly = pd.read_parquet(folder / "weekly.parquet").sort_values(["creator", "week"])
        self.start, self.end = posts.date.min(), posts.date.max()
        self.creators = {}
        wk = {c: g for c, g in weekly.groupby("creator")}
        for c, g in posts.groupby("creator"):
            w = wk.get(c)
            self.creators[c] = {
                "date": g.date.values.astype("datetime64[D]"),
                "topic": g.topic.map(T_IDX).fillna(T_IDX["other"]).values.astype(int),
                "format": g.format.map(F_IDX).fillna(F_IDX["other"]).values.astype(int),
                "logv": np.log1p(g.views.values.astype(float)),
                "views": g.views.values.astype(float), "likes": g.likes.values.astype(float),
                "week": w.week.values.astype("datetime64[D]") if w is not None else np.array([], "datetime64[D]"),
                "subs": w.subs.values.astype(float) if w is not None else np.array([]),
                "dsubs": w.delta_subs.values.astype(float) if w is not None else np.array([]),
                "dviews": w.delta_views.values.astype(float) if w is not None else np.array([]),
            }
        # weekly number of posts per topic, across everyone
        self.week0 = np.datetime64(self.start, "D")
        wi = (posts.date.values.astype("datetime64[D]") - self.week0) // np.timedelta64(7, "D")
        self.topic_weeks = np.zeros((int(wi.max()) + 1, len(T_IDX)))
        np.add.at(self.topic_weeks, (wi.astype(int), posts.topic.map(T_IDX).fillna(T_IDX["other"]).values.astype(int)), 1)

    def topic_share(self, day):
        """Weekly share of posts per topic, using complete weeks before `day` only."""
        n = int((np.datetime64(day, "D") - self.week0) / np.timedelta64(7, "D"))
        w = self.topic_weeks[:max(n, 0)]
        return (w + .5) / (w + .5).sum(1, keepdims=True)

    def momentum(self, day):
        s = self.topic_share(day)
        if len(s) < 12:
            return np.zeros(len(T_IDX))
        return np.log(s[-4:].mean(0) / s[-12:-4].mean(0))


def snapshot(c, day):
    """Everything known about creator `c` at the start of `day`, or None if there is too little history."""
    day = np.datetime64(day, "D")
    before = np.searchsorted(c["date"], day)                 # posts already live
    n = np.searchsorted(c["date"], day - SETTLE * DAY)       # posts with settled views
    if n < MIN_HISTORY:
        return None
    last = c["logv"][max(0, n - 20):n]
    usual = float(np.median(last))
    lo = max(0, n - 60)
    resid = c["logv"][lo:n] - np.median(c["logv"][lo:n])
    tc, fc = c["topic"][lo:n], c["format"][lo:n]
    tn, fn = np.bincount(tc, minlength=len(T_IDX)), np.bincount(fc, minlength=len(F_IDX))
    w = np.searchsorted(c["week"], day)
    subs = c["subs"][w - 1] if w else np.nan
    old = c["subs"][w - 5] if w >= 5 else np.nan
    return {
        "usual": usual, "average": float(np.log1p(np.expm1(last).mean())),
        "recent_vs_usual": float(last[-5:].mean() - usual),
        "average_vs_usual": float(np.log1p(np.expm1(last).mean()) - usual),
        "spread": float(last.std()), "usual_views": usual,
        "days_since_post": float((day - c["date"][before - 1]) / DAY),
        "posts_per_month": float(before - np.searchsorted(c["date"], day - 30 * DAY)),
        "log_subs": float(np.log(subs)) if subs > 0 else np.nan,
        "subs_growth": float(subs / old - 1) if old > 0 else np.nan,
        "views_per_sub": float(usual - np.log(subs)) if subs > 0 else np.nan,
        "topic_n": tn, "topic_fx": np.bincount(tc, resid, len(T_IDX)) / (tn + 5),   # small samples are pulled toward zero
        "format_n": fn, "format_fx": np.bincount(fc, resid, len(F_IDX)) / (fn + 5),
        "history_end": n, "live": before,
    }


def row(s, topic, fmt, momentum):
    """Model inputs for one possible post."""
    known = [s[k] for k in FEATURES[:9]]
    return known + [topic, s["topic_n"][topic], s["topic_fx"][topic],
                    fmt, s["format_n"][fmt], s["format_fx"][fmt], momentum[topic]]


def training_table(data):
    """One row per real post. Target: how it did against the creator's usual, on a log scale."""
    X, meta, cache = [], [], {}
    for name, c in data.creators.items():
        for i in range(len(c["date"])):
            d = c["date"][i]
            s = snapshot(c, d)
            if s is None:
                continue
            if d not in cache:
                cache[d] = data.momentum(d)
            X.append(row(s, c["topic"][i], c["format"][i], cache[d]))
            meta.append((name, d, c["logv"][i], s["usual"], s["average"], s["log_subs"], s["topic_n"][c["topic"][i]]))
    X = pd.DataFrame(X, columns=FEATURES)
    m = pd.DataFrame(meta, columns=["creator", "date", "logv", "usual", "average", "log_subs", "topic_n"])
    return X, m


def split_dates(data):
    """Oldest posts train, the next 90 days set the ranges, the last 90 days are the test."""
    test = np.datetime64(data.end, "D") - 90 * DAY
    return test - 90 * DAY, test
