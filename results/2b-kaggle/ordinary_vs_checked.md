# Base vs tuned

- Base: `ordinary`
- Tuned: `checked`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 9.8% (18/183) | 24.6% (45/183) |
| Validates (reached plan) | 12.6% | 35.5% |
| Plans (reached policy) | 12.0% | 33.3% |

## Pass-rate difference (tuned minus base)

- Difference: +14.8 points
- 95% paired bootstrap interval: [+9.8, +20.2] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 1.12e-07 (base-only passes 1, tuned-only passes 28)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 6/41 | 19/41 |
| 2 | 7/42 | 15/42 |
| 3 | 5/52 | 10/52 |
| 4 | 0/22 | 1/22 |
| 5 | 0/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 5 | 3 |
| validate | 155 | 115 |
| plan | 1 | 4 |
| policy | 4 | 16 |

