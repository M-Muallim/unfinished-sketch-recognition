## Test top-1 accuracy (%) by completion stage, mean ± std over 3 seeds

| Configuration | 25% | 50% | 75% | 100% | Mean |
|---|---|---|---|---|---|
| CNN, complete only | 61.2 ± 0.1 | 80.1 ± 0.4 | 95.9 ± 0.1 | 97.6 ± 0.1 | 83.7 |
| CNN, partial training | 81.3 ± 0.3 | 92.6 ± 0.1 | 97.0 ± 0.1 | 97.2 ± 0.2 | 92.0 |
| GRU, complete only | 56.2 ± 0.9 | 76.4 ± 0.3 | 94.8 ± 0.1 | 97.5 ± 0.2 | 81.2 |
| GRU, partial training | 83.9 ± 0.1 | 92.1 ± 0.1 | 96.5 ± 0.1 | 97.0 ± 0.2 | 92.4 |

## Recognised by halfway and stable until the last stroke (%)

| Configuration | Stable by 50% |
|---|---|
| CNN, complete only | 78.4 ± 0.4 |
| CNN, partial training | 90.4 ± 0.2 |
| GRU, complete only | 75.4 ± 0.2 |
| GRU, partial training | 90.8 ± 0.1 |

## GRU stroke-order probe: test accuracy (%) original vs shuffled strokes

| Configuration | Order | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| GRU, complete only | original | 56.2 ± 0.9 | 76.4 ± 0.3 | 94.8 ± 0.1 | 97.5 ± 0.2 |
| GRU, complete only | shuffled | 52.0 ± 0.9 | 67.3 ± 0.9 | 85.5 ± 0.7 | 89.1 ± 0.6 |
| GRU, partial training | original | 83.9 ± 0.1 | 92.1 ± 0.1 | 96.5 ± 0.1 | 97.0 ± 0.2 |
| GRU, partial training | shuffled | 81.0 ± 0.2 | 87.3 ± 0.2 | 91.4 ± 0.2 | 92.2 ± 0.3 |

Only sketches with at least 2 visible strokes (shuffling cannot change a 1-stroke sketch):

| Configuration | Order | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| GRU, complete only | original | 50.3 | 76.6 | 94.5 | 97.6 |
| GRU, complete only | shuffled | 38.9 | 63.8 | 84.1 | 88.1 |
| GRU, partial training | original | 83.6 | 92.8 | 96.4 | 96.9 |
| GRU, partial training | shuffled | 75.8 | 86.2 | 90.7 | 91.5 |

Share of test sketches with >= 2 visible strokes: 25% 37%, 50% 72%, 75% 89%, 100% 89%
