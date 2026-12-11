# lunar-lcvx

Minimum-fuel lunar landing with an engine throttle bounded between a minimum
and maximum. The lower bound makes the problem non-convex. This project
re-derives the lossless convexification of Açıkmeşe, Carson, and Blackmore
(2013), which solves it as a convex program
([paper](https://doi.org/10.1109/TCST.2012.2237346)). Each plan is then replayed open loop
with the engine's throttle limits enforced, focusing on how low lunar gravity can make
the convex solution inexact.

- `lcvx.py` — the relaxed convex problem, the t_f search and the slack-onset search.
- `replay.py` — flies a plan open loop with the throttle clamped.
- `results.py` — computes every number in the paper.
- `plots.py` — draws those results into `figures/`.

## Setup

```sh
uv sync
uv run python -m lunar_lcvx.results   # print every result (~40 s)
uv run python -m lunar_lcvx.plots     # write the figures to figures/
```
