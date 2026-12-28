# Base vs tuned

- Base: `untrained`
- Tuned: `ordinary`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 14.8% (27/183) | 10.9% (20/183) |
| Validates (reached plan) | 18.6% | 13.1% |
| Plans (reached policy) | 15.8% | 12.6% |

## Pass-rate difference (tuned minus base)

- Difference: -3.8 points
- 95% paired bootstrap interval: [-8.7, +0.5] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 0.167 (base-only passes 13, tuned-only passes 6)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 10/41 | 6/41 |
| 2 | 8/42 | 5/42 |
| 3 | 6/52 | 7/52 |
| 4 | 3/22 | 2/22 |
| 5 | 0/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 52 | 6 |
| validate | 97 | 153 |
| plan | 5 | 1 |
| policy | 2 | 3 |

