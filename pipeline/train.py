"""Trains the Influencer Intel model.   python -m pipeline.train"""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
from pipeline.features import Data, FEATURES, split_dates, training_table

QUANTILES = {"low": .1, "mid": .5, "high": .9}


class Model:
    def __init__(self, folder="models"):
        folder = Path(folder)
        self.info = json.load(open(folder / "model.json"))
        self.boosters = {k: lgb.Booster(model_file=str(folder / f"{k}.txt")) for k in QUANTILES}

    def predict(self, X, raw=False):
        """Low, middle and high, as log views relative to the creator's usual."""
        X = np.asarray(X, float)
        lo, mid, hi = (self.boosters[k].predict(X) for k in QUANTILES)
        if not raw:
            lo, hi = lo - self.info["widen"], hi + self.info["widen"]
        return np.minimum(lo, mid), mid, np.maximum(hi, mid)


def main(data_dir="data", out="models"):
    data, out = Data(data_dir), Path(out)
    out.mkdir(exist_ok=True)
    X, m = training_table(data)
    y = (m.logv - m.usual).values
    calib_from, test_from = split_dates(data)
    d = m.date.values.astype("datetime64[D]")
    tr, ca = d < calib_from, (d >= calib_from) & (d < test_from)
    if tr.sum() < 500 or ca.sum() < 100:
        raise SystemExit("Not enough posts to train on")
    cats = ["topic", "format"]
    for name, q in QUANTILES.items():
        booster = lgb.train(
            dict(objective="quantile", alpha=q, learning_rate=.04, num_leaves=15, min_data_in_leaf=80,
                 feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, seed=7,
                 deterministic=True, force_row_wise=True, num_threads=2, verbose=-1),
            lgb.Dataset(X[tr], y[tr], categorical_feature=cats), num_boost_round=250)
        booster.save_model(str(out / f"{name}.txt"))
    # Conformal step: widen (or tighten) the range until it holds 80% of the 90 days after training
    json.dump({"widen": 0.0}, open(out / "model.json", "w"))
    lo, _, hi = Model(out).predict(X[ca], raw=True)
    miss = np.maximum(lo - y[ca], y[ca] - hi)
    widen = float(np.quantile(miss, min(1, .8 * (1 + 1 / ca.sum()))))
    json.dump({"widen": widen, "features": FEATURES, "train_posts": int(tr.sum()), "calibration_posts": int(ca.sum()),
               "trained_before": str(calib_from), "test_from": str(test_from), "data": data.source},
              open(out / "model.json", "w"), indent=1)
    print(f"Trained on {tr.sum():,} posts before {calib_from}; range adjusted by {widen:+.3f}")


if __name__ == "__main__":
    main()
