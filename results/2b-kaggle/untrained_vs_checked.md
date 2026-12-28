# Base vs tuned

- Base: `untrained`
- Tuned: `checked`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 12.6% (23/183) | 24.6% (45/183) |
| Validates (reached plan) | 16.9% | 35.5% |
| Plans (reached policy) | 14.2% | 33.3% |

## Pass-rate difference (tuned minus base)

- Difference: +12.0 points
- 95% paired bootstrap interval: [+6.0, +18.0] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 0.000313 (base-only passes 7, tuned-only passes 29)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 8/41 | 19/41 |
| 2 | 8/42 | 15/42 |
| 3 | 5/52 | 10/52 |
| 4 | 2/22 | 1/22 |
| 5 | 0/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 48 | 3 |
| validate | 104 | 115 |
| plan | 5 | 4 |
| policy | 3 | 16 |

