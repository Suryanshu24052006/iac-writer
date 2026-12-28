# Base vs tuned

- Base: `ordinary`
- Tuned: `checked`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 10.9% (20/183) | 32.2% (59/183) |
| Validates (reached plan) | 13.7% | 36.6% |
| Plans (reached policy) | 13.1% | 35.5% |

## Pass-rate difference (tuned minus base)

- Difference: +21.3 points
- 95% paired bootstrap interval: [+15.3, +27.9] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 3.82e-11 (base-only passes 1, tuned-only passes 40)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 6/41 | 23/41 |
| 2 | 9/42 | 21/42 |
| 3 | 5/52 | 12/52 |
| 4 | 0/22 | 2/22 |
| 5 | 0/9 | 1/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 3 | 3 |
| validate | 155 | 113 |
| plan | 1 | 2 |
| policy | 4 | 6 |

