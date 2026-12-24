# Results summary: NeedleReach and NeedlePick

Written by `python scripts/make_results_summary.py` from the files in `results/` and `assets/report/`.

Every method was trained with 5 seeds (0 to 4), each ablation with 3 (0 to 2). Each trained robot then took the same final test: 100 episodes with environment seeds 20,000 to 20,099, never used in training, without exploration noise. Success is the share of episodes that end with the goal within 5 mm. Steps away is how many of the 50 steps the goal was not met (lower is faster). Brackets are 95% bootstrap intervals of the mean over seeds. p is the exact two-sided Mann-Whitney test on the seed scores against the first method of the table (with 5 against 5 seeds it cannot go below 0.008), and P(better) is the probability that a random seed of the method beats a random seed of the first method (ties count half).

## NeedleReach

| Method | Success per seed (%) | Success (%) [95% CI] | Steps away [95% CI] | p (success) | p (steps away) | P(better than TD3 + HER) |
|---|---|---|---|---|---|---|
| TD3 + HER | 100, 100, 100, 100, 100 | 100.0 [100.0, 100.0] | 5.4 [5.4, 5.4] | - | - | - |
| DDPG + HER | 100, 100, 100, 100, 100 | 100.0 [100.0, 100.0] | 5.4 [5.3, 5.4] | 1.000 | 0.151 | 0.50 |
| TD3 | 0, 0, 0, 0, 0 | 0.0 [0.0, 0.0] | 50.0 [50.0, 50.0] | 0.008 | 0.008 | 0.00 |
| DDPG | 0, 0, 0, 0, 0 | 0.0 [0.0, 0.0] | 50.0 [50.0, 50.0] | 0.008 | 0.008 | 0.00 |
| Scripted expert | - | 100.0 | 18.9 | - | - | - |
| Random actions | - | 1.0 | 50.0 | - | - | - |

HER on 100 episodes of random actions: 0.02% of sampled transitions are rewarded with their own goal, 9.1% with HER (k = 4).

## NeedlePick: every method

| Method | Success per seed (%) | Success (%) [95% CI] | Steps away [95% CI] | p (success) | p (steps away) | P(better than Final method) |
|---|---|---|---|---|---|---|
| Final method | 95, 95, 96, 93, 93 | 94.4 [93.4, 95.4] | 28.3 [27.2, 29.7] | - | - | - |
| Copying + clock + decay | 94, 90, 90, 92, 100 | 93.2 [90.4, 96.8] | 40.4 [40.0, 40.7] | 0.310 | 0.008 | 0.28 |
| Copying + clock | 68, 91, 92, 91, 92 | 86.8 [77.4, 91.8] | 40.9 [40.3, 42.2] | 0.008 | 0.008 | 0.00 |
| Copying + decay | 77, 80, 78, 78, 82 | 79.0 [77.6, 80.6] | 41.0 [40.7, 41.5] | 0.008 | 0.008 | 0.00 |
| Copying only | 50, 66, 59, 85, 43 | 60.6 [49.0, 72.8] | 43.0 [41.3, 44.2] | 0.008 | 0.008 | 0.00 |
| Final method + clock | 33, 41, 58, 51, 62 | 49.0 [39.6, 58.2] | 44.9 [43.8, 46.1] | 0.008 | 0.008 | 0.00 |
| TD3 + HER + Q-filter | 21, 9, 2, 21, 0 | 10.6 [2.6, 18.6] | 48.1 [46.6, 49.5] | 0.008 | 0.008 | 0.00 |
| DDPG + HER + Q-filter | 1, 0, 0, 17, 1 | 3.8 [0.2, 10.4] | 49.0 [47.2, 50.0] | 0.008 | 0.008 | 0.00 |
| RL only (TD3 + HER) | 0, 0, 0, 0, 0 | 0.0 [0.0, 0.0] | 50.0 [50.0, 50.0] | 0.008 | 0.008 | 0.00 |
| Scripted expert | - | 100.0 | 39.0 | - | - | - |
| Random actions | - | 0.0 | 50.0 | - | - | - |

## NeedlePick: how far the robot gets (all test episodes of all seeds)

| Robot | Episodes | Success | Lifted, missed | Closed, no lift | Never closed | Jaw closes (median step) |
|---|---|---|---|---|---|---|
| Final method | 500 | 472 | 10 | 17 | 1 | 18 |
| Final method, before RL | 500 | 290 | 79 | 21 | 110 | 31 |
| Copying + clock + decay | 500 | 466 | 28 | 6 | 0 | 31 |
| Copying only | 500 | 303 | 78 | 21 | 98 | 31 |
| Scripted expert | 100 | 100 | 0 | 0 | 0 | 31 |

## NeedlePick: noise test (success %, mean over seeds)

Action noise is a standard deviation on actions in [-1, 1]; sensor noise is in millimetres, on what the robot sees. Without noise, these robots score as in the final test above.

**Action noise**

| Robot | 0.025 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| Copying + clock + decay | 67.4 | 41.2 | 14.0 | 1.2 |
| Copying only | 60.0 | 42.6 | 18.0 | 2.2 |
| Final method | 91.2 | 85.2 | 59.2 | 8.0 |
| Scripted expert | 0.0 | 0.0 | 0.0 | 0.0 |

**Observation noise**

| Robot | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|
| Copying + clock + decay | 91.0 | 78.8 | 42.8 | 7.8 |
| Copying only | 72.4 | 57.4 | 19.8 | 0.2 |
| Final method | 91.8 | 85.4 | 47.4 | 3.0 |
| Scripted expert | 0.0 | 0.0 | 0.0 | 0.0 |

## NeedlePick: ablations of the final method

One change at a time to the final method (`scripts/reproduce_ablations.py`), 3 seeds each, against the 5 seeds of the final method. With 3 against 5 seeds p cannot go below 0.036.

| Method | Success per seed (%) | Success (%) [95% CI] | Steps away [95% CI] | p (success) | p (steps away) | P(better than Final method) |
|---|---|---|---|---|---|---|
| Final method | 95, 95, 96, 93, 93 | 94.4 [93.4, 95.4] | 28.3 [27.2, 29.7] | - | - | - |
| No ramp (beta 0.2 from the start) | 92, 91, 92 | 91.7 [91.0, 92.0] | 29.0 [28.8, 29.2] | 0.036 | 0.393 | 0.00 |
| beta grows to 0.1 | 87, 92, 76 | 85.0 [76.0, 92.0] | 34.6 [32.1, 37.1] | 0.036 | 0.036 | 0.00 |
| beta grows to 0.4 | 93, 83, 86 | 87.3 [83.0, 93.0] | 26.0 [23.7, 27.8] | 0.071 | 0.250 | 0.07 |
| No HER | 79, 74, 80 | 77.7 [74.0, 80.0] | 35.5 [34.4, 36.5] | 0.036 | 0.036 | 0.00 |
| DDPG instead of TD3 | 64, 61, 79 | 68.0 [61.0, 79.0] | 32.5 [29.7, 34.2] | 0.036 | 0.071 | 0.00 |
| Training noise 0.2 + 30% random actions | 1, 2, 17 | 6.7 [1.0, 17.0] | 48.5 [46.4, 49.6] | 0.036 | 0.036 | 0.00 |
| 25 demonstrations | 81, 77, 83 | 80.3 [77.0, 83.0] | 34.2 [33.8, 34.8] | 0.036 | 0.036 | 0.00 |
| 50 demonstrations | 94, 92, 89 | 91.7 [89.0, 94.0] | 29.4 [28.5, 30.1] | 0.143 | 0.393 | 0.13 |

## Training time

Wall-clock minutes of the training loop on one CPU core (Intel Core Ultra 7 265K), from the last row of `progress.csv`; collecting the demonstrations and the warm-up come on top (a few minutes for the methods with a warm-up). Several runs shared the machine, so single runs can be slower than the median.

| Task | Method | Median per run (min) | All seeds (min) |
|---|---|---|---|
| NeedleReach | TD3 + HER | 6.8 | 34 |
| NeedleReach | DDPG + HER | 12.8 | 66 |
| NeedleReach | TD3 | 10.1 | 43 |
| NeedleReach | DDPG | 32.0 | 111 |
| NeedlePick | Final method | 16.7 | 83 |
| NeedlePick | Copying + clock + decay | 2.5 | 12 |
| NeedlePick | Copying + clock | 2.6 | 12 |
| NeedlePick | Copying + decay | 2.7 | 12 |
| NeedlePick | Copying only | 3.0 | 15 |
| NeedlePick | Final method + clock | 17.2 | 86 |
| NeedlePick | TD3 + HER + Q-filter | 9.1 | 45 |
| NeedlePick | DDPG + HER + Q-filter | 9.2 | 46 |
| NeedlePick | RL only (TD3 + HER) | 7.2 | 36 |
