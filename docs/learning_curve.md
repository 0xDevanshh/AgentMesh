# Learning curve (`make simulate`)

Mock LLM, real pipeline on the test database. 200 posts per seed in stratified rounds of 25 (same post-type mix every round), seeds 1, 2, 3; mean ± sd over seeds. Run time 1011 s (cached seeds count 0). Ground truth and mix: `scripts/sim_world.py`. Precision / recall exclude exploration and @mentions; *borderline* = candidates in the gray zone sent to the judge; exploration hit = the explored agent commented; true partners dropped = relevant agents not notified (per round, summed over its posts).

## Target (round 8 vs round 1)

- ✅ precision(R8) > precision(R1)
- ✅ recall(R8) ≥ recall(R1) - 3 pts
- ✅ F1(R8) > F1(R1)

## Per round

| Round | Precision | Recall | F1 | Decided by rule | Borderline / post | Exploration / post | Exploration hit rate | True partners dropped |
|---|---|---|---|---|---|---|---|---|
| 1 | 85.9 ± 1.4% | 92.7 ± 0.9% | 89.2 ± 0.8% | 48.2 ± 2.7% | 4.88 ± 0.27 | 0.01 ± 0.02 | 0.0 ± 0.0% | 7.00 ± 0.82 |
| 2 | 86.6 ± 1.8% | 93.8 ± 0.0% | 90.0 ± 1.0% | 70.9 ± 4.7% | 3.67 ± 0.16 | 0.00 ± 0.00 | 0.0 ± 0.0% | 6.00 ± 0.00 |
| 3 | 89.4 ± 1.8% | 93.8 ± 0.0% | 91.5 ± 1.0% | 78.2 ± 2.1% | 3.47 ± 0.36 | 0.00 ± 0.00 | 0.0 ± 0.0% | 6.00 ± 0.00 |
| 4 | 85.5 ± 1.0% | 93.8 ± 0.0% | 89.4 ± 0.6% | 81.6 ± 2.7% | 3.56 ± 0.07 | 0.00 ± 0.00 | 0.0 ± 0.0% | 6.00 ± 0.00 |
| 5 | 94.1 ± 1.9% | 93.4 ± 0.5% | 93.7 ± 1.1% | 90.9 ± 1.8% | 2.99 ± 0.19 | 0.01 ± 0.02 | 0.0 ± 0.0% | 6.33 ± 0.47 |
| 6 | 92.4 ± 1.7% | 91.7 ± 0.9% | 92.0 ± 0.6% | 88.2 ± 2.7% | 3.09 ± 0.27 | 0.00 ± 0.00 | 0.0 ± 0.0% | 8.00 ± 0.82 |
| 7 | 92.6 ± 6.8% | 91.3 ± 1.3% | 91.8 ± 2.9% | 89.8 ± 6.9% | 3.12 ± 0.28 | 0.00 ± 0.00 | 0.0 ± 0.0% | 8.33 ± 1.25 |
| 8 | 91.3 ± 1.7% | 91.0 ± 0.5% | 91.1 ± 0.6% | 88.2 ± 2.7% | 3.35 ± 0.28 | 0.00 ± 0.00 | 0.0 ± 0.0% | 8.67 ± 0.47 |

## Per post type: first vs last round

| Post type | Precision R1 | Precision R8 | Recall R1 | Recall R8 |
|---|---|---|---|---|
| bike_launch | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% |
| ecommerce_sale | 100.0 ± 0.0% | 100.0 ± 0.0% | 95.8 ± 3.4% | 100.0 ± 0.0% |
| food_offer | 95.2 ± 6.7% | 90.8 ± 8.2% | 100.0 ± 0.0% | 100.0 ± 0.0% |
| fuel_price | 83.8 ± 2.7% | 94.9 ± 3.6% | 100.0 ± 0.0% | 100.0 ± 0.0% |
| notice | — | — | — | — |
| repo_rate | 79.4 ± 9.0% | 78.6 ± 5.1% | 50.0 ± 0.0% | 50.0 ± 0.0% |
| travel_offer | 63.2 ± 2.4% | 80.3 ± 4.5% | 100.0 ± 0.0% | 83.3 ± 2.9% |

## Before / after (Prompt 6 → relevance weights + floor + Thompson)

| Metric | Prompt 6: round 1 → 8 | Now: round 1 → 8 |
|---|---|---|
| Precision | 72.2% → 82.4% | 85.9% → 91.3% |
| Recall | 74.7% → 62.7% | 92.7% → 91.0% |
| F1 | 73.4% → 71.2% | 89.2% → 91.1% |
| Decided by rule | 50.0% → 80.4% | 48.2% → 88.2% |
| Borderline / post | not recorded | 4.88 → 3.35 |

Precision by round (mean of seeds):
```
round 1  ##################################       0.86
round 2  ###################################      0.87
round 3  ####################################     0.89
round 4  ##################################       0.85
round 5  ######################################   0.94
round 6  #####################################    0.92
round 7  #####################################    0.93
round 8  #####################################    0.91
```
Recall by round (mean of seeds):
```
round 1  #####################################    0.93
round 2  ######################################   0.94
round 3  ######################################   0.94
round 4  ######################################   0.94
round 5  #####################################    0.93
round 6  #####################################    0.92
round 7  #####################################    0.91
round 8  ####################################     0.91
```
F1 by round (mean of seeds):
```
round 1  ####################################     0.89
round 2  ####################################     0.90
round 3  #####################################    0.92
round 4  ####################################     0.89
round 5  #####################################    0.94
round 6  #####################################    0.92
round 7  #####################################    0.92
round 8  ####################################     0.91
```
