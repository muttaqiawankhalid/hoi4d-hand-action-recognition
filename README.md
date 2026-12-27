# Hand-Action Recognition from HOI4D Hand Joints
Can the movement of 21 hand joints alone identify the action? (Tools and Techniques for Data Science)

**Data:** HOI4D (https://hoi4d.github.io): 2D right-hand joints + action annotations. See `data/README.md`.

## Run (Python 3.11.7, from the repository root)
    pip install -r requirements.txt
    python src/hoi4d_segments.py   # builds segments_idea1.csv, segments_idea2.csv
    python src/analysis.py         # baselines, models, plots -> results/

## Workflow
20 of 406 objects (seed 42) -> split videos by action label -> 18 time-domain features -> object-wise evaluation.

## Key results (Random Forest)
| Features | 5-fold acc / macro-F1 | Held-out test acc / macro-F1 |
|---|---|---|
| Joint x,y | 0.691 / 0.391 | 0.744 / 0.493 |
| Wrist distance+angle | 0.600 / 0.311 | 0.641 / 0.335 |

Fold assignment breaks ties differently across CPUs, so 5-fold scores may differ by about 1 point.
