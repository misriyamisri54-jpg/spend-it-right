# Results

Data: YouNiverse (YouTube, 2018-2019), first part of the file only. Tested on 16,755 posts from 2019-07-02 onwards.

## 1 and 2. Later posts, against simple guesses

| Guess | Typical error |
|---|---|
| Our model | 1.70x |
| Creator's recent average | 2.19x |
| Creator's middle (median) post | 1.73x |
| Language model | not run yet, needs an API key |

1.50x means half of the guesses are within 1.5 times the real views. Average error is 31.8% lower than the recent average (95% range 29.0% to 34.2%).

## 3. Is the 80% range honest?

79.1% of real results fell inside it (before adjusting: 78.1%).

| Group | Posts | Our error | Recent average | Range holds |
|---|---|---|---|---|
| smaller creators | 8,586 | 1.68x | 2.15x | 80% |
| bigger creators | 8,169 | 1.72x | 2.25x | 78% |
| new to the topic (under 3 posts) | 1,311 | 1.98x | 2.75x | 70% |
| experienced in the topic (10+ posts) | 14,142 | 1.68x | 2.13x | 80% |

## 4. Did the plans work?

12 plans of ₹10,00,000 with the same assumed prices. Views are what those creators' next posts on the topic really got within 60 days.

| Way of choosing | Total real views |
|---|---|
| Our plan | 15,698,911 |
| Same planner, using recent averages | 15,328,741 |
| Most followed first | 2,868,244 |

Our plan beat most-followed in 11 of 12 runs, and beat recent averages in 4 of 12.
