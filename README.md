# Spend It Right

You tell it what you're launching and how much you can spend. It tells you which creators to back, how much to give each one, and what views to expect. Then you argue with it.

> "We are launching a sunscreen for college students and we have ₹10 lakh."

I built this for EnCode 2027 at IIT Guwahati, on the problem statement from Live2.ai.

It learned from 85,240 real YouTube posts and was tested on 16,755 newer ones.

## Does it work?

| Check | Result |
|---|---|
| Typical error of the model | **1.70x**, meaning half of its guesses are within 1.7 times the real views |
| Guessing the creator's recent average | 2.19x |
| Guessing the creator's middle (median) post | 1.73x |
| The 80% range | held 79.1% of real results |
| 12 plans against the most-followed creators | 1.57 crore views against 29 lakh, better in 11 of 12 |
| 12 plans against a planner using recent averages | 1.57 crore against 1.53 crore, better in only 4 of 12 |

So the model clearly beats a plain average, and choosing by fame is a poor way to spend. But it's only slightly better than the middle post, and the plans are about level with a planner that uses averages. It's weakest for creators who are new to a topic, where the range held only 70% of results. The comparison with a language model's guess still has to be run.

The most-followed creators cost so much that ₹10 lakh buys very few of their posts, and prices here are made up. That's part of why they do so badly. Full numbers are in [reports/results.md](reports/results.md).

## Run it

You need Python 3.11 or newer.

```bash
pip install -r requirements.txt
uvicorn app.server:app
```

Open http://localhost:8000. Things to try once you have a plan:

- `Cut the budget to ₹6,00,000`
- `Why not Creator 0805?`
- `Remove Creator 0844`
- `Make it safer`

Approve the plan, then press **See what really happened**. The app pretends it's an older date, so it can check its own predictions against what those creators' next posts really got.

## How it decides

| Part | Question it answers | How |
|---|---|---|
| Trend Scout | Is this topic growing? | A small forecast of each topic's share of new posts |
| Influencer Intel | How will this creator's next post do? | LightGBM trained on past posts, with a low-to-high range |
| Campaign Auditor | Do the numbers look right? | Looks for sudden follower jumps and unusually low likes |
| Planner | Who gets the money? | Finds the best split that fits the budget |

When they disagree, the planner has a fixed rule. One warning sign means a creator can get one post and at most 15% of the budget, and the manager is told why. Two warning signs means no money until someone checks. A warning is a question to ask, not an accusation.

The language model is optional and only reads what the manager types. It never supplies a number. Without an API key, simple keyword rules do the reading. To use one, set the three values in `.env.example` as environment variables.

More detail is in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

## Reproduce the results

```bash
python -m pipeline.train
python -m pipeline.evaluate      # writes reports/results.md
python -m pipeline.choose_rule   # how I picked the planner's rule, on earlier months only
python -m pytest
```

The small, anonymous dataset is already in `data/`. To rebuild it from the original files, run `notebooks/train_quick.ipynb` in Google Colab. That uses the first 1.2 GB of the video file, which is what these results come from. `notebooks/train_on_colab.ipynb` uses all of it and takes hours. `python -m pipeline.make_practice_data` makes invented data for trying the code; it replaces what's in `data/`.

## Data

- **Real posts:** [YouNiverse](https://zenodo.org/records/4650046) by Manoel Horta Ribeiro and Robert West (ICWSM 2021), public YouTube metadata up to 2019. I used 1,023 Howto & Style channels from the first part of the file, so they aren't a random sample of YouTube.
- **Made up:** creator prices, the brand and the campaign. The app says so wherever it shows them.
- **Privacy:** creators appear only as numbers. Titles are used to find the topic and then deleted. The list that links numbers to real channels stays on my machine.

## What it can't do yet

- View counts were collected once, in late 2019. Follower counts are from the right week, but a creator's *past* views include some that came in later.
- The four checks measure ordinary posts. A sponsored post may do worse.
- Topics come from keywords, so some videos are labelled wrong.
- The total range assumes creators do well or badly independently. A bad week for all of YouTube would break that.
