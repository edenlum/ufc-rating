# UFC Rating — Video Script (WIP)

## One-line pitch
Chess Elo crowns Carlsen at 2830. When we run the same algorithm on every UFC
fight in history, the all-time #1 barely breaks 1350. This video is about why —
and how to fix it with a graph.

---

## Verified stats (from `ufc_elo_engine/4_12_26.csv`, 8,645 fights, 1993–2026)

- Active fighters average **1.68 fights per year** (median 2).
- Median career length: **4 fights**. Max: 46 (Jim Miller).
- Running the repo's Elo engine on this data:
  - Jon Jones peaks at **1354.54** (+354.5 above the 1000 start)
  - Islam Makhachev 1320, GSP 1313, Usman 1290, Anderson Silva 1286
- Chess comparison: Carlsen ~2830; a GM plays 50–100 rated games a year.

**Key framing:** our rating ceiling is compressed because we're data-starved
*per fighter*. We can't force fighters to fight more, so we have to squeeze
more signal out of each fight we already have.

---

## Act 1 — "Elo says Jon Jones. Barely."

### Scene 1 (this file → `scenes/scene_01_elo_baseline.py`)

**Beats:**
1. **Hook.** UFC GOAT question. We'll try the obvious thing: chess Elo.
2. **The formula.** Show expected score E_A = 1/(1 + 10^((R_B − R_A)/400))
   and the update ΔR = K·(S − E). Two fighters, rating bars, one fight,
   one update. K = 40.
3. **Scale it up.** Cascade the update over every UFC fight ever.
4. **The leaderboard.** Top-10 by current rating (from the repo's output).
   Jon Jones 1354.54 pinned at the top.
5. **The wall.** Annotate: "only +354 above a debutant". Overlay Carlsen
   at 2830 (≈+1600 above beginner). The UFC ceiling looks tiny.
6. **Why.** Split panel / stat card: UFC ≈ 1.68 fights/fighter/year.
   Chess GM ≈ 50–100 games/year. We are starved for evidence per fighter.
7. **Tease.** "We can't make fighters fight more. We can use each fight
   better." Cut to scene 2.

**Visual budget:** ~60–90 seconds.

### Scene 2 — "Wasting information" (`scenes/scene_02_information_waste.py`)

**Beats:**
1. **Setup.** Three fighters A, B, C — each with a card + rating bar, all
   starting at 1000. Timeline below.
2. **Fight 1.** A beats B. Bars update ±delta. Event pin on timeline.
3. **Fight 2.** B beats C. Bars for B and C update. Spotlight: **A's bar
   doesn't move.** Question mark over A.
4. **The insight.** B just beat C. Since A already beat B, A should look
   *at least* as strong as B — but standard Elo has no way to propagate
   that backward. Dashed arrow from the new info at C back toward A.
5. **Generalize.** One forward pass. Every fight updates only the two
   participants. Later evidence never flows backward.
6. **Hand-off.** We're throwing away information. "What if we looked at
   *all* fighters at once?"

### Scene 3 — "The graph" (`scenes/scene_03_graph_setup.py`)

**Beats:**
1. **Nodes.** The three fighter cards morph into labeled circles.
2. **Edges.** Fights become directed arrows, winner → loser. Label the
   chain A → B → C.
3. **Zoom out.** The small graph expands into a dense UFC-scale graph
   with many nodes/edges (mock, not real layout — just visual scale).
4. **Reframe.** "We don't have to assign ratings fight-by-fight. We can
   pick ratings that satisfy some property across the whole graph."
5. **Setup question.** *What* property? That's the next scene.

### Scene 4 — "The property: edge weights match a function of ratings" (`scenes/scene_04_edge_property.py`)

The graph from scene 3 is the substrate. Every directed edge between
two fighters has an *observed* weight: the fraction of times the source
beat the target. We want our ratings to predict that weight via a
function of the two ratings. We then derive that function from
constraints — and the sigmoid falls out naturally.

**Beats:**
1. **Recall the question.** "What property?" — left over from scene 3.
2. **Edge weights are observed win rates.** Zoom into a real edge in
   the graph: Cain Velasquez vs. Junior Dos Santos, who fought three
   times. Cain went 2–1, so the edge weight from Cain to JDS is
   `w(Cain, JDS) = 2/3 ≈ 0.67`. (We pick a 2–1 rematch precisely so
   `w` is a real fraction, not 0 or 1 — sells the idea visually.)
3. **State the property.** We want our ratings to *predict* that
   observed weight. Formally: `w(a, b) ≈ f(r_a, r_b)` for some
   function `f` we have to choose.
4. **Derive f from three constraints.**
   - **(i) Translation invariance.** Adding the same constant to every
     rating shouldn't change anything (ratings have no absolute scale,
     only relative). So `f(r_a, r_b) = f(Δ)` where `Δ = r_a − r_b`.
   - **(ii) Equal strength → coin flip.** `f(0) = 1/2`.
   - **(iii) Monotone limits.** `f(Δ) → 1` as `Δ → +∞`,
     `f(Δ) → 0` as `Δ → −∞`. (And f is monotone increasing — being
     better can never *hurt* your win probability.)
5. **The sigmoid.** A standard function that satisfies all three is
   `f(Δ) = exp(Δ) / (exp(Δ) + 1) = 1 / (1 + exp(−Δ))`. Plot the curve
   and verify each constraint visually (f(0)=½, limits, smooth
   monotone shape).
6. **Callback to scene 1.** This is the *same shape* as Elo's expected
   score curve. In scene 1 it was a heuristic baked into the update
   rule. Here it's the formal property our ratings have to satisfy on
   every edge of the graph. (Elo uses base 10 and a 400-point scale
   for historical reasons; the natural-log form is the same model.)
7. **Tease.** Now we have a target. Next: how do we actually find
   ratings that make every edge match?

---

### Scene 5 — "Solving for the ratings" (`scenes/scene_05_solve.py`)

We have the property: `σ(r_a − r_b) ≈ w(a, b)` on every edge.
This scene finds r — and shows that Elo was *almost* doing it all along.

**Beats:**
1. **Recap.** "We have the property. Find r."
2. **Loss for one fight.** For a fight where A beat B, we want
   `σ(Δ)` close to 1. Penalize how far we are: `loss = −log σ(Δ)`.
   Plot the curve: tiny when Δ is in A's favor, huge when it's not.
3. **Total loss.** Sum over all fights: `L(r) = −Σ log σ(r_winner − r_loser)`.
   Choose r to minimize L.
4. **Gradient.** What way is "downhill"? Differentiate one term.
   `∂L_fight / ∂r_winner = −(1 − σ(Δ))`. Direction of descent on
   `r_winner` is `+(1 − σ(Δ))` — bigger when the win was a surprise.
5. **One gradient step.**
   `r_winner ← r_winner + η · (1 − σ(Δ))`
   `r_loser  ← r_loser  − η · (1 − σ(Δ))`
6. **The shock.** That's Elo. With η = K and the convention that the
   loser had `S = 0`, it's literally `R ← R + K · (S − E)`.
   Elo was doing one gradient step, one fight at a time, never going
   back.
7. **The fix.** Iterate over *all* fights together until convergence.
   Information now flows around the graph. Show the BT solver running
   (87 iters, log-L falling).
8. **Result.** Side-by-side leaderboard: baseline Elo (scene 1) vs BT.
   Top-1 jumps from +354 (Jones 1354) to +780 (Topuria/Islam 2278).
9. **Tease.** Spread is bigger and the model uses every fight — but
   active stars dominate while old GOATs (Anderson Silva, GSP) are
   suppressed by their late-career losses. The model still treats all
   fights as equally informative regardless of *when* they happened.
   Next: time.

### Scene 6 — "Time, the simple way" (`scenes/scene_06_time.py`)

Process fights chronologically by period (1 year). For each year, fit
ratings against a Gaussian prior centered at last year's ratings. Old
ratings only move when there's new evidence; future fights can never
revise the past. This is the Glicko / online-filter approach (no
smoother). Win type stays binary in this scene — that's scene 7.

The plotted trajectories are the real output of
`rolling_bt/rolling_solver.py --binary`.

**Beats:**
1. **Static BT failed Anderson Silva.** Rank 105. His prime and decline
   can't coexist in one number.
2. **Forward, period by period.** Carve fights into yearly periods.
   For each year, fit ratings using only this year's fights, anchored
   to last year's ratings.
3. **Per-period objective.** Two terms: `−Σ log σ(r_winner − r_loser)`
   plus a Gaussian anchor `λ/2 · Σ(r_i − r_i^prev)²`. Solve. Save.
   Roll forward. No looking back.
4. **Anderson Silva's actual trajectory.** 1914 → 2205 peak (2012) →
   1530 (2020). A real rise-peak-fall.
5. **Two more.** Jon Jones (1618 → 2217 peak) and GSP (1693 → 2216
   peak) — three different career shapes.
6. **Top by peak.** Binary-w peak leaderboard: Islam, Usman, Merab,
   Jones, GSP, Cormier, Silva, Khabib, Tony, Ngannou. Silva at #7 —
   compare to static BT's rank 105. Tease: every win still counts the
   same. Next.

### Scene 7 — "Method weight" (`scenes/scene_07_method_weight.py`)

Replace the binary winner score `s ∈ {0, 1}` with a continuous weight
`w ∈ [0.5, 1]` per fight reflecting how decisive the result was:
KO/SUB = 1.00, U-DEC = 0.85, M-DEC = 0.75, S-DEC = 0.65, DQ = 0.55,
Draw = 0.50. The per-fight loss becomes the cross-entropy
`−[w·log σ(Δ) + (1−w)·log σ(−Δ)]`.

**Beats:**
1. **Recap.** "Time is fixed. But every win still counts the same."
2. **Two wins, different evidence.** Side by side: Silva KOs Forrest
   in 3:23 vs Bonfim wins 29-28, 28-29, 29-28. Both currently push
   `w = 1`.
3. **Method weight table.** KO=1.00, SUB=1.00, U-DEC=0.85, M-DEC=0.75,
   S-DEC=0.65, DQ=0.55, Draw=0.50.
4. **Updated objective.** Old: `−log σ(Δ)`. New cross-entropy:
   `−[w·log σ(Δ) + (1−w)·log σ(−Δ)]`. Same shape, w just isn't
   forced to 0 or 1.
5. **Side-by-side leaderboards.** Same fighter set, two scoring rules.
   Finishers climb: Cormier (#6 → #2), Silva (#7 → #3), Khabib (#8 →
   #4), Cain enters at #8. Decision-heavy resumes drift down: Usman
   (#2 → #5), Merab drops out.
6. **Wrap.** "Time + method. Each fight pushes ratings by how recent —
   and how decisive — it is."
