# Base vs tuned

- Base: `untrained`
- Tuned: `checked`
- Tasks: 183 (paired by task_id)

## Rates

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Pass rate | 14.8% (27/183) | 21.3% (39/183) |
| Validates (reached plan) | 18.6% | 30.6% |
| Plans (reached policy) | 15.8% | 27.3% |

## Pass-rate difference (tuned minus base)

- Difference: +6.6 points
- 95% paired bootstrap interval: [+1.1, +12.6] points (10,000 resamples, seed 0)
- McNemar exact two-sided p: 0.0428 (base-only passes 9, tuned-only passes 21)

## Passes by difficulty

| Difficulty | Base | Tuned |
| ---: | ---: | ---: |
| 1 | 10/41 | 16/41 |
| 2 | 8/42 | 13/42 |
| 3 | 6/52 | 10/52 |
| 4 | 3/22 | 0/22 |
| 5 | 0/9 | 0/9 |
| 6 | 0/17 | 0/17 |

## Failures by stage

| Failed stage | Base | Tuned |
| --- | ---: | ---: |
| init | 52 | 3 |
| validate | 97 | 124 |
| plan | 5 | 6 |
| policy | 2 | 11 |

