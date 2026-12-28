# Base vs tuned

- Base: `untrained`
- Tuned: `ordinary`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 12.6% (23/183) | 9.8% (18/183) |
| Validates (reached plan) | 16.9% | 12.6% |
| Plans (reached policy) | 14.2% | 12.0% |

## Pass-rate difference (tuned minus base)

- Difference: -2.7 points
- 95% paired bootstrap interval: [-7.7, +1.6] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 0.359 (base-only passes 12, tuned-only passes 7)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 8/41 | 6/41 |
| 2 | 8/42 | 7/42 |
| 3 | 5/52 | 5/52 |
| 4 | 2/22 | 0/22 |
| 5 | 0/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 48 | 5 |
| validate | 104 | 155 |
| plan | 5 | 1 |
| policy | 3 | 4 |

