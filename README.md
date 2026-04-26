# UFC Rating

A learning project: rebuild a fighter rating system from scratch, ending
at a rolling-window Bradley-Terry model with method-weighted evidence.

The arc, in scenes:

1. Plain Elo on every UFC fight — Jon Jones tops out at 1354 (Carlsen
   is at ~2830). The ceiling is compressed because UFC is sparse:
   ~1.68 fights per fighter per year.
2. Standard Elo throws away information — when B beats C, A's rating
   doesn't move even though A already beat B.
3. Reframe as a graph. Fights are directed edges with observed
   weights `w(a, b)`. Find ratings `r` such that
   `σ(r_a − r_b) ≈ w(a, b)` on every edge.
4. Derive the sigmoid from three constraints (translation invariance,
   `f(0) = ½`, monotone limits).
5. Minimize the cross-entropy loss; one gradient step is exactly the
   Elo update.
6. Process fights forward year-by-year; old ratings only move on new
   evidence (Glicko-style online filter).
7. Replace binary `s ∈ {0, 1}` with continuous `w ∈ [0.5, 1]` per
   fight — KO = 1.00, U-DEC = 0.85, S-DEC = 0.65, etc.

## Live demo

GitHub Pages: see the rolling-BT graph (forward time + method weight).

## Running it locally

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt   # numpy, pandas, manim, etc.

python rolling_bt/rolling_solver.py            # method-weighted
python rolling_bt/rolling_solver.py --binary   # binary baseline

# View the graph
python -m http.server -d rolling_bt 8765
# open http://localhost:8765/viewer.html
```

## Layout

```
ufc_elo_engine/   forked plain-Elo engine + UFC fight CSV
bt/               static Bradley-Terry solver and viewer
rolling_bt/       rolling-window BT (the "latest" model)
video/            manim scene scripts (1–7)
docs/             GitHub Pages site (latest viewer + JSON)
```

## Data

`ufc_elo_engine/4_12_26.csv` — 8,645 fights, 1993–2026, scraped from
ufcstats.com.
