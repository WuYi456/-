# Error analysis (rho=100, main experiment)

The matrices use true classes as rows and predicted classes as columns. Test support is taken directly from each matrix.

| Method | Group | Support | Errors | Macro class error rate | Error share | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline CE | Head | 3000 | 265 | 8.8% | 6.5% | 0.640 |
| Baseline CE | Mid | 4000 | 1813 | 45.3% | 44.6% | 0.607 |
| Baseline CE | Tail | 3000 | 1991 | 66.4% | 48.9% | 0.489 |
| Label smoothing (eps=0.1) | Head | 3000 | 210 | 7.0% | 5.3% | 0.653 |
| Label smoothing (eps=0.1) | Mid | 4000 | 1831 | 45.8% | 45.9% | 0.613 |
| Label smoothing (eps=0.1) | Tail | 3000 | 1945 | 64.8% | 48.8% | 0.492 |
| Dropout CE (p=0.3) | Head | 3000 | 292 | 9.7% | 8.3% | 0.724 |
| Dropout CE (p=0.3) | Mid | 4000 | 1446 | 36.1% | 41.1% | 0.634 |
| Dropout CE (p=0.3) | Tail | 3000 | 1782 | 59.4% | 50.6% | 0.563 |
| R-Drop (alpha=1, p=0.3) | Head | 3000 | 363 | 12.1% | 10.1% | 0.694 |
| R-Drop (alpha=1, p=0.3) | Mid | 4000 | 1587 | 39.7% | 44.3% | 0.626 |
| R-Drop (alpha=1, p=0.3) | Tail | 3000 | 1633 | 54.4% | 45.6% | 0.581 |

## Largest directed confusions

These are category-pair counts, not individual image examples.

| Method | True class | Predicted class | Errors | Fraction of true class |
| --- | --- | --- | ---: | ---: |
| Baseline CE | ship | airplane | 495 | 49.5% |
| Baseline CE | truck | automobile | 330 | 33.0% |
| Baseline CE | horse | bird | 285 | 28.5% |
| Baseline CE | deer | bird | 234 | 23.4% |
| Baseline CE | cat | bird | 224 | 22.4% |
| Label smoothing (eps=0.1) | ship | airplane | 589 | 58.9% |
| Label smoothing (eps=0.1) | deer | bird | 314 | 31.4% |
| Label smoothing (eps=0.1) | frog | bird | 274 | 27.4% |
| Label smoothing (eps=0.1) | dog | bird | 239 | 23.9% |
| Label smoothing (eps=0.1) | horse | bird | 237 | 23.7% |
| Dropout CE (p=0.3) | ship | airplane | 361 | 36.1% |
| Dropout CE (p=0.3) | horse | dog | 269 | 26.9% |
| Dropout CE (p=0.3) | truck | automobile | 235 | 23.5% |
| Dropout CE (p=0.3) | truck | airplane | 211 | 21.1% |
| Dropout CE (p=0.3) | cat | dog | 172 | 17.2% |
| R-Drop (alpha=1, p=0.3) | ship | airplane | 536 | 53.6% |
| R-Drop (alpha=1, p=0.3) | truck | airplane | 267 | 26.7% |
| R-Drop (alpha=1, p=0.3) | cat | dog | 216 | 21.6% |
| R-Drop (alpha=1, p=0.3) | truck | automobile | 151 | 15.1% |
| R-Drop (alpha=1, p=0.3) | frog | bird | 141 | 14.1% |

## Image-level limitation

The saved experiment JSONs contain confusion matrices and class-level metrics, but no test-image IDs, per-image predictions, or model checkpoints. Therefore these results cannot identify or display real misclassified images. The pair counts above are the representative error evidence available from the saved data; image grids require rerunning evaluation while recording image IDs and predictions.
