# System design

```
manager's sentence
      |
 language.py      reads topics, budget, views or likes
      |
 agents.py        Trend Scout -> drops topics that are fading
      |           Influencer Intel -> predicts views, low to high
      |           Campaign Auditor -> ok / check / hold
      |
 planner.py       best split of the budget, plus reasons, risks and "why not?"
      |
 index.html       one plan the manager can change and approve
```

## Choices, and why

**Predict against the creator's own usual.** The model doesn't guess raw views. It guesses how far above or below their recent middle post the next one will land. That stops it from simply learning "big channels get more views".

**One function for the past.** Training, testing and the app all call `snapshot()` in `pipeline/features.py`. It uses only posts at least 14 days old, and follower counts from before that day. A test changes the future and checks that the answer stays the same.

**Three time periods.** Oldest posts train the model. The next 90 days set the width of the range. The last 90 days are only for testing. The app's "today" is the first day of the test period.

**An honest range.** The model predicts a low, middle and high value. The gap is then widened until it would have held 80% of the real results in the middle period (conformal calibration).

**No over-promising.** An early version quoted each creator's best-looking format. On practice data its plans lost to simple averages, because picking the highest guess picks the luckiest one. The numbers now cover a creator's usual mix of formats, and the best format is only given as advice.

**Counting the big hits.** The planner values a post by its expected average (30% low, 40% middle, 30% high), not the middle guess, because a few videos get far more views than the rest. I chose this using April to June 2019 only, where it got 1.85 crore real views against 1.02 crore. The final test starts in July. `pipeline/choose_rule.py` repeats the comparison.

**Fit comes first.** At least 1 in 10 of a creator's recent posts must be on the brand's topics. I added this after the first real plan picked creators who had made only two student videos. My first test run, without this rule or the one above, got 1.38 crore views for my plans and 1.29 crore for the average-based ones. I had seen those test results before making these changes, so treat the plan comparison as a guide, not a perfect blind test.

**Exact planning.** The planner checks every way to split the budget in ₹1,000 steps, with up to three posts per creator and a limit on how many creators. No creator gets more than 35%.

**It only asks when it matters.** The app quietly builds the plan for likes as well as views. It asks which one you want only if at least two creators would change.

## Set by hand, not learned

Second and third posts count for 85% and 70% of the first. The 35% and 15% spending limits, the auditor's cut-offs and the price formula are also my own choices. They're all at the top of `app/planner.py` or in `app/agents.py`.
