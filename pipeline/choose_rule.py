"""Picks how the planner values a post, using April-June 2019 only.   python -m pipeline.choose_rule

The final test starts in July, so this choice never sees the test results.
"""
import numpy as np
from app.planner import Desk, mean_views, real_posts, solve
from pipeline.evaluate import BRIEFS
from pipeline.features import Data
from pipeline.train import Model

if __name__ == "__main__":
    data, model = Data(), Model()
    desk, start = Desk(data, model), np.datetime64(model.info["trained_before"], "D")
    total = {"middle guess": 0.0, "expected average": 0.0}
    for step in (0, 14, 28):
        day = start + np.timedelta64(step, "D")
        for topics in BRIEFS:
            people = desk.look(day, topics)["people"]
            brief = dict(topics=topics, budget=1_000_000, metric="views", risk="balanced", max_creators=6, include=[], exclude=[])
            for name, rule in (("middle guess", lambda p: p["views"]), ("expected average", mean_views)):
                total[name] += sum(float(real_posts(data.creators[n], day, topics)[:k].sum()) for n, k in solve(people, brief, rule).items())
    for name, views in total.items():
        print(f"{name}: {views:,.0f} real views over 12 plans")
