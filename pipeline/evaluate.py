"""Runs the four checks from the problem statement.   python -m pipeline.evaluate

Writes reports/results.json and reports/results.md. Set the LLM_* variables to include the language-model baseline.
"""
import json
from pathlib import Path
import numpy as np
from app.agents import F_NAME, T_NAME
from app.language import ask_model
from app.planner import Desk, make_plan, real_posts, solve
from pipeline.features import Data, training_table
from pipeline.train import Model

BRIEFS = [["skincare", "suncare"], ["makeup"], ["hair"], ["fashion"]]


def wrong_by(pred, real):
    """Typical error as a multiple: 1.5 means usually within 1.5x of the real views."""
    return float(np.exp(np.median(np.abs(pred - real))))


def plan_test(data, model, test_from):
    """Same money, same prices, three ways of choosing."""
    desk, rows = Desk(data, model), []
    for step in range(3):
        day = test_from + np.timedelta64(28 * step, "D")
        for topics in BRIEFS:
            brief = dict(topics=topics, budget=1_000_000, metric="views", risk="balanced", max_creators=6, include=[], exclude=[])
            ours = make_plan(desk, day, brief)["lines"]
            people = desk.look(day, topics)["people"]
            simple = {n: {**p, "views": p["average"], "low": p["average"]} for n, p in people.items()}
            avg = solve(simple, brief)
            left, famous = 1_000_000, {}
            for p in sorted(people.values(), key=lambda p: -p["followers"]):
                if p["price"] <= left and len(famous) < 6:
                    famous[p["creator"]] = 1; left -= p["price"]
            # A creator who never posts on the topic scores zero
            real = lambda picks: sum(float(real_posts(data.creators[n], day, topics)[:k].sum()) for n, k in picks.items())
            rows.append(dict(day=str(day), topics=topics, ours=real({l["creator"]: l["posts"] for l in ours}),
                             recent_average=real(avg), most_followed=real(famous)))
    return rows


def llm_guesses(X, m, idx):
    out = {}
    for i in idx:
        r = X.iloc[i]
        facts = dict(usual_views=int(np.expm1(m.usual[i])), recent_average=int(np.expm1(m.average[i])),
                     followers=None if np.isnan(r.log_subs) else int(np.exp(r.log_subs)), posts_last_30_days=int(r.posts_per_month),
                     topic=T_NAME[int(r.topic)], format=F_NAME[int(r.format)], past_posts_on_topic=int(r.topic_count),
                     topic_effect=round(float(r.topic_lift), 2), recent_change=round(float(r.recent_vs_usual), 2))
        g = ask_model('Guess the views of this creator\'s next YouTube video. Reply with JSON only: {"views": number}', json.dumps(facts))
        try:
            out[i] = np.log1p(float(g["views"]))
        except (TypeError, KeyError, ValueError):
            pass
    return out


def main(data_dir="data", models="models", out="reports"):
    data, model = Data(data_dir), Model(models)
    X, m = training_table(data)
    test_from = np.datetime64(model.info["test_from"], "D")
    keep = (m.date.values.astype("datetime64[D]") >= test_from)
    X, m = X[keep].reset_index(drop=True), m[keep].reset_index(drop=True)
    lo, mid, hi = (m.usual.values + v for v in model.predict(X))
    raw_lo, _, raw_hi = (m.usual.values + v for v in model.predict(X, raw=True))
    real = m.logv.values
    inside = (real >= lo) & (real <= hi)

    # How sure are we that the gain is real? Resample whole creators, not single posts.
    err_m, err_a = np.abs(mid - real), np.abs(m.average.values - real)
    groups, rng = list(m.groupby("creator").indices.values()), np.random.default_rng(0)
    gains = []
    for _ in range(500):
        ix = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        gains.append(1 - err_m[ix].mean() / err_a[ix].mean())
    big = m.log_subs.values > np.nanmedian(m.log_subs.values)
    slices = {"smaller creators": ~big, "bigger creators": big,
              "new to the topic (under 3 posts)": m.topic_n.values < 3, "experienced in the topic (10+ posts)": m.topic_n.values >= 10}
    plans = plan_test(data, model, test_from)
    tot = {k: sum(r[k] for r in plans) for k in ("ours", "recent_average", "most_followed")}
    res = dict(
        data=data.source, test_posts=len(m), test_from=str(test_from),
        typical_error=dict(model=wrong_by(mid, real), creator_recent_average=wrong_by(m.average.values, real), creator_usual=wrong_by(m.usual.values, real)),
        error_cut_vs_average=dict(value=float(1 - err_m.mean() / err_a.mean()), low=float(np.quantile(gains, .025)), high=float(np.quantile(gains, .975))),
        range_80=dict(holds=float(inside.mean()), before_adjusting=float(((real >= raw_lo) & (real <= raw_hi)).mean())),
        by_group={k: dict(posts=int(s.sum()), typical_error=wrong_by(mid[s], real[s]), average_error=wrong_by(m.average.values[s], real[s]), range_holds=float(inside[s].mean()))
                  for k, s in slices.items() if s.sum()},
        plans=dict(total_views=tot, wins_vs_most_followed=sum(r["ours"] > r["most_followed"] for r in plans),
                   wins_vs_recent_average=sum(r["ours"] > r["recent_average"] for r in plans), runs=len(plans), detail=plans))
    idx = np.random.default_rng(1).choice(len(m), min(200, len(m)), replace=False)
    g = llm_guesses(X, m, idx[:1]) and llm_guesses(X, m, idx)
    if g:
        k = np.array(list(g))
        res["language_model"] = dict(posts=len(k), language_model=wrong_by(np.array(list(g.values())), real[k]), our_model=wrong_by(mid[k], real[k]))
    Path(out).mkdir(exist_ok=True)
    json.dump(res, open(Path(out) / "results.json", "w"), indent=1)
    Path(out, "results.md").write_text(write_up(res))
    print(write_up(res))


def write_up(r):
    e, p, g = r["typical_error"], r["plans"], r["error_cut_vs_average"]
    t = p["total_views"]
    warn = "" if r["data"]["kind"] == "real" else "> **These numbers come from invented practice data. They show that the code runs, not that the idea works. Do not submit them as results.**\n\n"
    lm = r.get("language_model")
    lines = [f"# Results\n\n{warn}Data: {r['data']['name']}. Tested on {r['test_posts']:,} posts from {r['test_from']} onwards.\n",
             "## 1 and 2. Later posts, against simple guesses\n", "| Guess | Typical error |\n|---|---|",
             f"| Our model | {e['model']:.2f}x |", f"| Creator's recent average | {e['creator_recent_average']:.2f}x |", f"| Creator's middle (median) post | {e['creator_usual']:.2f}x |",
             (f"| Language model, {lm['posts']} posts | {lm['language_model']:.2f}x (ours on the same posts: {lm['our_model']:.2f}x) |" if lm else "| Language model | not run yet, needs an API key |"),
             f"\n1.50x means the guess is usually within 1.5 times the real views. Average error is {g['value']:.1%} lower than the recent average (95% range {g['low']:.1%} to {g['high']:.1%}).\n",
             "## 3. Is the 80% range honest?\n", f"{r['range_80']['holds']:.1%} of real results fell inside it (before adjusting: {r['range_80']['before_adjusting']:.1%}).\n",
             "| Group | Posts | Our error | Recent average | Range holds |\n|---|---|---|---|---|"]
    lines += [f"| {k} | {v['posts']:,} | {v['typical_error']:.2f}x | {v['average_error']:.2f}x | {v['range_holds']:.0%} |" for k, v in r["by_group"].items()]
    lines += ["\n## 4. Did the plans work?\n", f"{p['runs']} plans of ₹10,00,000 with the same assumed prices. Views are what those creators' next posts on the topic really got within 60 days.\n",
              "| Way of choosing | Total real views |\n|---|---|", f"| Our plan | {t['ours']:,.0f} |", f"| Same planner, using recent averages | {t['recent_average']:,.0f} |", f"| Most followed first | {t['most_followed']:,.0f} |",
              f"\nOur plan beat most-followed in {p['wins_vs_most_followed']} of {p['runs']} runs, and beat recent averages in {p['wins_vs_recent_average']} of {p['runs']}.\n"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
