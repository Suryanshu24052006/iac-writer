# Base vs tuned

- Base: `ordinary`
- Tuned: `checked`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 10.9% (20/183) | 21.3% (39/183) |
| Validates (reached plan) | 13.1% | 30.6% |
| Plans (reached policy) | 12.6% | 27.3% |

## Pass-rate difference (tuned minus base)

- Difference: +10.4 points
- 95% paired bootstrap interval: [+4.9, +16.4] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 0.000878 (base-only passes 6, tuned-only passes 25)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 6/41 | 16/41 |
| 2 | 5/42 | 13/42 |
| 3 | 7/52 | 10/52 |
| 4 | 2/22 | 0/22 |
| 5 | 0/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 6 | 3 |
| validate | 153 | 124 |
| plan | 1 | 6 |
| policy | 3 | 11 |

