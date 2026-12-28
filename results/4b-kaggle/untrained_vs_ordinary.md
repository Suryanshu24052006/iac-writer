# Base vs tuned

- Base: `untrained`
- Tuned: `ordinary`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 25.7% (47/183) | 10.9% (20/183) |
| Validates (reached plan) | 38.8% | 13.7% |
| Plans (reached policy) | 32.8% | 13.1% |

## Pass-rate difference (tuned minus base)

- Difference: -14.8 points
- 95% paired bootstrap interval: [-21.9, -7.7] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 9.85e-05 (base-only passes 37, tuned-only passes 10)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 13/41 | 6/41 |
| 2 | 14/42 | 9/42 |
| 3 | 17/52 | 5/52 |
| 4 | 2/22 | 0/22 |
| 5 | 1/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 12 | 3 |
| validate | 100 | 155 |
| plan | 11 | 1 |
| policy | 13 | 4 |

