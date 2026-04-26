"""
Standalone Bradley-Terry rating fit for UFC.

This is the *static* version of the model motivated in scene 4 of the video:
every edge in the fight graph carries an observed win rate w(a, b), and we
want a rating per fighter so that

    w(a, b)  ≈  σ(r_a − r_b)         where σ(x) = 1 / (1 + e^-x).

We pick r to maximize the log-likelihood of the observed fights:

    L(r)  =  Σ_fights  s_k * log σ(r_iA − r_iB)
                       + (1 − s_k) * log σ(r_iB − r_iA)

where s_k is the score of fighter A in fight k (1 for a win, 0.5 for a draw,
0 for a loss). A small ridge term λ ||r||² fixes the gauge (a constant added
to all ratings doesn't change L) and keeps undefeated/winless fighters from
running off to ±∞.

This file is intentionally standalone — no imports from `first_version/`.

Output:
    bt_ratings.csv  per-fighter rating + uncertainty + record
    bt_graph.json   viewer-compatible JSON (nodes + edges)

Usage:
    cd UFC-Rating
    python bt/bt_solver.py
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Paths ------------------------------------------------------------------
THIS_DIR  = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
FIGHTS_CSV = REPO_ROOT / "ufc_elo_engine" / "4_12_26.csv"
OUT_RATINGS = THIS_DIR / "bt_ratings.csv"
OUT_GRAPH   = THIS_DIR / "bt_graph.json"


# ---- Hyper-parameters -------------------------------------------------------
# Ridge precision λ in nat^-2. With LAMBDA=0.25 (≈ Normal(0, σ=2 nat) prior),
# an undefeated fighter saturates around r ≈ 3 nats (≈520 Elo above the mean),
# which gives a spread comparable to chess.
LAMBDA       = 0.25

# We use per-coordinate Newton (a.k.a. MM-algorithm step):
#     r_i  ←  r_i + grad_i / H_ii
# H_ii is the diagonal of the negative-log-likelihood Hessian. For BT this
# is just  λ + Σ σ(1-σ)  over the fights involving i. Plain gradient ascent
# oscillates because active fighters have large H_ii (a flat LR overshoots
# them), so dividing by H_ii naturally adapts the step per fighter.
N_ITER       = 200
TOL          = 1e-6

# To convert the natural-log rating r into Elo-style numbers (so a 400-elo
# gap ≈ 10:1 odds, the original Elo convention):
#       elo = r * 400 / ln(10) + 1500
NAT_TO_ELO   = 400.0 / np.log(10.0)
ELO_BASE     = 1500.0


# ---- Data loading -----------------------------------------------------------
def load_fights(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0).reset_index()
    # Normalize result and method
    df["result_clean"] = (
        df["result"].astype(str).str.lower()
        .apply(lambda x: "nc" if "nc" in x
                          else ("draw" if "draw" in x else "win"))
    )
    df["method_clean"] = (
        df["method"].astype(str)
        .apply(lambda x: "KO" if "KO" in x
                          else ("SUB" if "SUB" in x else "DEC"))
    )
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce")
    # Drop No Contests; they carry no information about who's better
    df = df[df["result_clean"] != "nc"].copy()
    df = df.dropna(subset=["date_parsed"])
    df = df.sort_values("date_parsed").reset_index(drop=True)
    return df


# ---- Solver -----------------------------------------------------------------
def fit_bt(df: pd.DataFrame, verbose: bool = True):
    """Fit a static Bradley-Terry model on the fights in df.

    Returns (fighters, idx, r, sd) where r and sd are arrays in nat units.
    """
    fighters = sorted(set(df["fighter_1"]).union(df["fighter_2"]))
    idx = {n: i for i, n in enumerate(fighters)}
    n  = len(fighters)

    # Each row → (iA, iB, score_of_A)
    iA = np.fromiter((idx[x] for x in df["fighter_1"]), dtype=np.int64,
                     count=len(df))
    iB = np.fromiter((idx[x] for x in df["fighter_2"]), dtype=np.int64,
                     count=len(df))
    s  = np.where(df["result_clean"].values == "win", 1.0, 0.5)

    r = np.zeros(n, dtype=np.float64)

    if verbose:
        print(f"  fighters={n}  fights={len(df)}  λ={LAMBDA}")

    t0 = time.time()
    for it in range(N_ITER):
        d   = r[iA] - r[iB]
        sig = _stable_sigmoid(d)

        # Gradient of log-likelihood wrt each r_i (without ridge)
        diff = s - sig
        grad = np.zeros(n)
        np.add.at(grad, iA,  diff)
        np.add.at(grad, iB, -diff)
        grad -= LAMBDA * r                    # add ridge

        # Diagonal of the negative-log-likelihood Hessian:
        #   H_ii  =  λ + Σ_{fights of i} σ(1-σ)
        info = sig * (1.0 - sig)
        H_diag = np.full(n, LAMBDA, dtype=np.float64)
        np.add.at(H_diag, iA, info)
        np.add.at(H_diag, iB, info)

        step    = grad / H_diag               # per-coordinate Newton
        r      += step
        max_step = float(np.max(np.abs(step)))

        if verbose and (it % 20 == 0 or max_step < TOL):
            ll = float(
                np.sum(s * np.log(sig + 1e-12)
                     + (1.0 - s) * np.log(1.0 - sig + 1e-12))
            )
            print(f"  iter {it:4d}  log-L = {ll:.1f}  max|step| = {max_step:.6f}")
        if max_step < TOL:
            print(f"  Converged at iter {it}.")
            break

    if verbose:
        print(f"  done in {time.time() - t0:.2f}s")

    # Diagonal-Hessian uncertainty: Var(r_i) ≈ 1 / H_ii where
    #   H_ii = LAMBDA + Σ_{fights of i} σ(1-σ)
    d   = r[iA] - r[iB]
    sig = _stable_sigmoid(d)
    info = sig * (1.0 - sig)
    H_diag = np.full(n, LAMBDA, dtype=np.float64)
    np.add.at(H_diag, iA, info)
    np.add.at(H_diag, iB, info)
    sd = 1.0 / np.sqrt(H_diag)

    return fighters, idx, r, sd


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable σ(x) = 1 / (1 + e^-x)."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


# ---- Export -----------------------------------------------------------------
def to_elo(r_nat: np.ndarray) -> np.ndarray:
    return r_nat * NAT_TO_ELO + ELO_BASE


def sd_to_elo(s_nat: np.ndarray) -> np.ndarray:
    return s_nat * NAT_TO_ELO


def export(df, fighters, r, sd, out_csv: Path, out_graph: Path):
    n = len(fighters)
    elo = to_elo(r)
    sd_e = sd_to_elo(sd)

    # records (W/L/D)
    records = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    first_date = {}
    last_date  = {}
    for _, row in df.iterrows():
        f1 = row["fighter_1"]
        f2 = row["fighter_2"]
        d  = row["date_parsed"]
        for f in (f1, f2):
            if f not in first_date or d < first_date[f]:
                first_date[f] = d
            if f not in last_date or d > last_date[f]:
                last_date[f] = d
        if row["result_clean"] == "win":
            records[f1]["w"] += 1
            records[f2]["l"] += 1
        else:
            records[f1]["d"] += 1
            records[f2]["d"] += 1

    rows = []
    nodes = []
    for i, name in enumerate(fighters):
        rec = records[name]
        rating = round(float(elo[i]), 1)
        sigma  = round(float(sd_e[i]), 1)
        rows.append({
            "fighter": name,
            "rating": rating,
            "sd": sigma,
            "wins": rec["w"], "losses": rec["l"], "draws": rec["d"],
            "total_fights": rec["w"] + rec["l"] + rec["d"],
        })

        # The viewer wants a trajectory; for a static fit we emit two points
        # at the first and last fight date with the same rating.
        traj = []
        if name in first_date:
            for d in sorted({first_date[name], last_date[name]}):
                traj.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "rating": rating,
                    "sd": sigma,
                })
        nodes.append({
            "id": name,
            "rating": rating,
            "sd": sigma,
            "peak": rating,        # static model: peak == current
            "peak_sd": sigma,
            "w": rec["w"], "l": rec["l"], "d": rec["d"],
            "trajectory": traj,
        })

    out_df = (pd.DataFrame(rows)
              .sort_values("rating", ascending=False)
              .reset_index(drop=True))
    out_df.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv}  ({len(out_df)} fighters)")
    print("\nTop 25 by rating (≥ 5 fights):")
    print(out_df[out_df["total_fights"] >= 5].head(25).to_string(index=False))

    # Sort nodes the same way for viewer convenience
    nodes.sort(key=lambda n: -n["rating"])

    edges = []
    fset = set(n["id"] for n in nodes)
    for _, row in df.iterrows():
        f1 = row["fighter_1"]
        f2 = row["fighter_2"]
        if f1 not in fset or f2 not in fset:
            continue
        edges.append({
            "fighter_1": f1,
            "fighter_2": f2,
            "result": row["result_clean"],
            "method": row["method_clean"],
            "round": int(row["round"]) if pd.notna(row["round"]) else None,
            "date": row["date_parsed"].strftime("%Y-%m-%d")
                    if pd.notna(row["date_parsed"]) else None,
            "event": row["event"],
        })

    with open(out_graph, "w") as f:
        json.dump({"nodes": nodes, "edges": edges}, f)
    print(f"Wrote {out_graph}  ({len(nodes)} nodes, {len(edges)} edges)")


# ---- Main -------------------------------------------------------------------
def main():
    print("Loading fights…")
    df = load_fights(FIGHTS_CSV)
    print(f"  {len(df)} fights "
          f"({df['date_parsed'].min().date()} → {df['date_parsed'].max().date()})")

    print("Fitting Bradley-Terry…")
    fighters, idx, r, sd = fit_bt(df)

    export(df, fighters, r, sd, OUT_RATINGS, OUT_GRAPH)


if __name__ == "__main__":
    main()
