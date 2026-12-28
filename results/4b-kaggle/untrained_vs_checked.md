# Base vs tuned

- Base: `untrained`
- Tuned: `checked`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 25.7% (47/183) | 32.2% (59/183) |
| Validates (reached plan) | 38.8% | 36.6% |
| Plans (reached policy) | 32.8% | 35.5% |

## Pass-rate difference (tuned minus base)

- Difference: +6.6 points
- 95% paired bootstrap interval: [+0.0, +13.1] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 0.073 (base-only passes 13, tuned-only passes 25)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 13/41 | 23/41 |
| 2 | 14/42 | 21/42 |
| 3 | 17/52 | 12/52 |
| 4 | 2/22 | 2/22 |
| 5 | 1/9 | 1/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 12 | 3 |
| validate | 100 | 113 |
| plan | 11 | 2 |
| policy | 13 | 6 |

