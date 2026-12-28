"""Invents creators and posts so the app can be run and tested before the real data is ready.

Nothing here is real. Scores from this data only show that the code works.
  python -m pipeline.make_practice_data
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pipeline.topics import TOPICS, FORMATS


def main(out="data", creators=260, seed=7):
    rng, out = np.random.default_rng(seed), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2018-01-01", "2019-09-30")
    topics, formats = list(TOPICS), list(FORMATS)
    wave = {t: 0.35 * np.sin(np.arange(len(days)) / rng.uniform(35, 70) + rng.uniform(0, 6)) for t in topics}
    posts, weekly = [], []
    for i in range(creators):
        name = f"Creator {i+1:04d}"
        subs0 = 10 ** rng.uniform(4, 6.1)
        level = np.log(subs0 * 10 ** rng.normal(-1.0, 0.35))
        fav = rng.choice(topics, 3, replace=False, p=np.array([2, 3, 3, 2, 1, 2, 1, 2, 1, 1]) / 18)
        t_fx = {t: rng.normal(0, .45) for t in topics}
        f_fx = {f: rng.normal(0, .3) for f in formats}
        walk = np.cumsum(rng.normal(0, .02, len(days)))
        odd = rng.random() < .1
        spike = rng.integers(480, 545) if odd else -1
        like = rng.uniform(.02, .07) * (.25 if odd else 1)
        d = int(rng.integers(0, 10))
        while d < len(days):
            t = rng.choice(fav, p=[.5, .3, .2]) if rng.random() < .85 else "other"
            f = rng.choice(formats + ["other"])
            y = level + walk[d] + t_fx.get(t, 0) + f_fx.get(f, 0) + (wave[t][d] if t in wave else 0) + rng.normal(0, .55)
            v = int(np.exp(y)) + 20
            posts.append((name, days[d], t, f, int(rng.lognormal(6.2, .4)), v, int(v * like * rng.lognormal(0, .2))))
            d += int(rng.integers(3, 14))
        subs, g = subs0, rng.uniform(.0005, .006)
        for w, day in enumerate(pd.date_range("2017-10-02", "2019-09-30", freq="7D")):
            gain = subs * g * rng.lognormal(0, .4)
            if odd and abs((day - days[spike]).days) < 7:
                gain += subs * rng.uniform(.15, .35)
            subs += gain
            weekly.append((name, day, np.exp(level) * rng.lognormal(.3, .3), round(subs), round(gain)))
    pd.DataFrame(posts, columns=["creator", "date", "topic", "format", "duration", "views", "likes"]).to_parquet(out / "posts.parquet", index=False)
    pd.DataFrame(weekly, columns=["creator", "week", "delta_views", "subs", "delta_subs"]).to_parquet(out / "weekly.parquet", index=False)
    json.dump({"kind": "practice", "name": "Practice data (invented)", "url": ""}, open(out / "source.json", "w"), indent=1)
    print(f"Wrote {len(posts):,} invented posts from {creators} invented creators")


if __name__ == "__main__":
    main()
