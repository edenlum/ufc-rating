"""
Rolling-window Bradley-Terry rating fit for UFC.

Two upgrades over the static BT model in `bt/`:

1. **Time, the simple way.**  Group fights into chronological periods
   (default: 1 year). Process periods *forward in time only*. For each
   period, fit ratings against a Gaussian prior centered at the previous
   period's ratings — so old ratings only move when there's new evidence,
   and new evidence in 2020 can't reach back and rewrite 2010. This is
   the Glicko-style "online filtering" approach (no smoother).

2. **Method weight.**  Replace the binary winner score s ∈ {0, 1} with
   a continuous weight w ∈ [0.5, 1] per fight, reflecting how decisive
   the result was:
       KO/TKO, SUB           w = 1.00
       Unanimous Decision    w = 0.85
       Majority Decision     w = 0.75
       Split Decision        w = 0.65
       DQ                    w = 0.55
       Draw                  w = 0.50
   The loss for one fight then becomes the cross-entropy
       −[ w·log σ(Δ) + (1−w)·log σ(−Δ) ],
   so a KO pushes the rating gap harder than a split decision.

Standalone: no imports from `bt/` or `first_version/`.

Output:
    rolling_ratings.csv   per-fighter latest rating + record
    rolling_graph.json    viewer-compatible JSON with full trajectory

Run:
    python rolling_bt/rolling_solver.py
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Paths ------------------------------------------------------------------
THIS_DIR    = Path(__file__).resolve().parent
REPO_ROOT   = THIS_DIR.parent
FIGHTS_CSV  = REPO_ROOT / "ufc_elo_engine" / "4_12_26.csv"
OUT_RATINGS = THIS_DIR / "rolling_ratings.csv"
OUT_GRAPH   = THIS_DIR / "rolling_graph.json"
OUT_RATINGS_BINARY = THIS_DIR / "rolling_ratings_binary.csv"
OUT_GRAPH_BINARY   = THIS_DIR / "rolling_graph_binary.json"


# ---- Hyper-parameters -------------------------------------------------------
PERIOD_DAYS    = 365     # 1 year per period

# Strength of the anchor to last period's rating.
# Per fight, BT contributes Hessian ≈ σ(1−σ) ≈ 0.25. With LAMBDA_DRIFT = 0.25
# the prior and one fight contribute equally. Larger → more inertial,
# smaller → ratings can swing harder per period.
LAMBDA_DRIFT   = 0.25

# Tiny global ridge toward 0 — keeps undefeated newcomers finite and
# stops the gauge from drifting.
LAMBDA_GLOBAL  = 0.05

# Per-period optimizer
N_ITER         = 200
TOL            = 1e-6

# Convert the natural-log rating r into Elo-style numbers
NAT_TO_ELO     = 400.0 / np.log(10.0)
ELO_BASE       = 1500.0


# ---- Method weights ---------------------------------------------------------
METHOD_W = {
    "KO/TKO":   1.00,
    "SUB":      1.00,
    "U-DEC":    0.85,
    "M-DEC":    0.75,
    "S-DEC":    0.65,
    "DQ":       0.55,
    "STOPPAGE": 0.85,
    "OTHER":    0.85,
}


def canon_method(method_str: str) -> str:
    m = str(method_str).strip()
    if "KO" in m:               return "KO/TKO"
    if "SUB" in m:              return "SUB"
    if "U-DEC" in m:            return "U-DEC"
    if "S-DEC" in m:            return "S-DEC"
    if "M-DEC" in m:            return "M-DEC"
    if "DQ" in m:               return "DQ"
    if "Stoppage" in m or "Doctor" in m: return "STOPPAGE"
    return "OTHER"


def winner_w(result: str, method: str, binary: bool = False) -> float:
    """Score of the *winner* in a single fight.

    If ``binary`` is True, every win counts the same (w = 1.0) and draws
    are 0.5 — this is the time-only baseline (no method awareness).
    """
    if result == "draw":
        return 0.5
    if binary:
        return 1.0
    return METHOD_W.get(method, 0.85)


# ---- Data loading -----------------------------------------------------------
def load_fights(path: Path, binary: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0).reset_index()
    df["result_clean"] = (
        df["result"].astype(str).str.lower()
        .apply(lambda x: "nc" if "nc" in x
                          else ("draw" if "draw" in x else "win"))
    )
    df["method_clean"] = df["method"].apply(canon_method)
    df["date_parsed"]  = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["result_clean"] != "nc"].copy()
    df = df.dropna(subset=["date_parsed"])
    df = df.sort_values("date_parsed").reset_index(drop=True)
    df["w_for_f1"] = df.apply(
        lambda r: winner_w(r["result_clean"], r["method_clean"], binary=binary)
                  if r["result_clean"] == "win"
                  else 0.5,
        axis=1,
    )
    return df


# ---- Solver -----------------------------------------------------------------
def fit_rolling_bt(df: pd.DataFrame, verbose: bool = True):
    """Period-by-period rolling BT fit with method weights.

    Returns:
        master_rating: dict name -> final rating (nat)
        history:       dict name -> list of (date_iso, rating_nat)
    """
    min_date = df["date_parsed"].min()
    df = df.copy()
    df["period_id"] = ((df["date_parsed"] - min_date).dt.days
                       // PERIOD_DAYS).astype(int)

    master_rating: dict[str, float] = {}
    history: dict[str, list[tuple[str, float]]] = defaultdict(list)
    period_ids = sorted(df["period_id"].unique())

    if verbose:
        print(f"  {len(period_ids)} periods  "
              f"({df['date_parsed'].min().date()} → {df['date_parsed'].max().date()})")

    t0 = time.time()
    for p in period_ids:
        sub = df[df["period_id"] == p]
        names = sorted(set(sub["fighter_1"]).union(sub["fighter_2"]))
        n = len(names)
        idx = {nm: i for i, nm in enumerate(names)}

        # Prior: last known rating (or 0 for newcomers)
        r_prior = np.array([master_rating.get(nm, 0.0) for nm in names],
                           dtype=np.float64)

        iA = np.array([idx[a] for a in sub["fighter_1"]], dtype=np.int64)
        iB = np.array([idx[b] for b in sub["fighter_2"]], dtype=np.int64)
        w  = sub["w_for_f1"].to_numpy(dtype=np.float64)

        r = r_prior.copy()
        for _ in range(N_ITER):
            d   = r[iA] - r[iB]
            sig = _stable_sigmoid(d)

            # Gradient of negative log-likelihood (we want to *increase* L)
            diff = w - sig
            grad = np.zeros(n)
            np.add.at(grad, iA,  diff)
            np.add.at(grad, iB, -diff)
            # Anchor to last period's rating
            grad -= LAMBDA_DRIFT * (r - r_prior)
            # Global ridge for stability
            grad -= LAMBDA_GLOBAL * r

            info = sig * (1.0 - sig)
            H_diag = np.full(n, LAMBDA_DRIFT + LAMBDA_GLOBAL,
                             dtype=np.float64)
            np.add.at(H_diag, iA, info)
            np.add.at(H_diag, iB, info)

            step = grad / H_diag
            r += step
            if float(np.max(np.abs(step))) < TOL:
                break

        # Persist this period's results
        period_end_date = sub["date_parsed"].max().strftime("%Y-%m-%d")
        for i, nm in enumerate(names):
            master_rating[nm] = float(r[i])
            history[nm].append((period_end_date, float(r[i])))

    if verbose:
        print(f"  done in {time.time() - t0:.2f}s")

    return master_rating, history


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


# ---- Export -----------------------------------------------------------------
def to_elo(r_nat: float) -> float:
    return r_nat * NAT_TO_ELO + ELO_BASE


def export(df, master, history, out_csv: Path, out_graph: Path):
    # Records (W/L/D)
    records = defaultdict(lambda: {"w": 0, "l": 0, "d": 0})
    first_date, last_date = {}, {}
    for _, row in df.iterrows():
        f1, f2 = row["fighter_1"], row["fighter_2"]
        d = row["date_parsed"]
        for f in (f1, f2):
            if f not in first_date or d < first_date[f]: first_date[f] = d
            if f not in last_date  or d > last_date[f]:  last_date[f]  = d
        if row["result_clean"] == "win":
            records[f1]["w"] += 1
            records[f2]["l"] += 1
        else:
            records[f1]["d"] += 1
            records[f2]["d"] += 1

    rows, nodes = [], []
    for name, r_nat in master.items():
        rec = records[name]
        elo = round(to_elo(r_nat), 1)

        # Trajectory: convert each period's rating to elo
        traj_pts = history[name]
        trajectory = [
            {"date": dt, "rating": round(to_elo(rn), 1), "sd": 60.0}
            for dt, rn in traj_pts
        ]
        peak = max(trajectory, key=lambda p: p["rating"])

        rows.append({
            "fighter": name,
            "rating": elo,
            "peak":   peak["rating"],
            "wins": rec["w"], "losses": rec["l"], "draws": rec["d"],
            "total_fights": rec["w"] + rec["l"] + rec["d"],
        })
        nodes.append({
            "id": name,
            "rating": elo,
            "sd": 60.0,
            "peak":   peak["rating"],
            "peak_sd": 60.0,
            "w": rec["w"], "l": rec["l"], "d": rec["d"],
            "trajectory": trajectory,
        })

    out_df = (pd.DataFrame(rows)
              .sort_values("rating", ascending=False)
              .reset_index(drop=True))
    out_df.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv}  ({len(out_df)} fighters)")
    print("\nTop 25 by *current* rating (≥ 5 fights):")
    print(out_df[out_df["total_fights"] >= 5].head(25).to_string(index=False))

    print("\nTop 15 by *peak* rating (≥ 5 fights):")
    by_peak = (out_df[out_df["total_fights"] >= 5]
               .sort_values("peak", ascending=False).head(15))
    print(by_peak.to_string(index=False))

    nodes.sort(key=lambda n: -n["rating"])

    edges = []
    fset = {n["id"] for n in nodes}
    for _, row in df.iterrows():
        f1, f2 = row["fighter_1"], row["fighter_2"]
        if f1 not in fset or f2 not in fset: continue
        edges.append({
            "fighter_1": f1,
            "fighter_2": f2,
            "result":  row["result_clean"],
            "method":  row["method_clean"],
            "round":   int(row["round"]) if pd.notna(row["round"]) else None,
            "date":    row["date_parsed"].strftime("%Y-%m-%d"),
            "event":   row["event"],
        })

    with open(out_graph, "w") as f:
        json.dump({"nodes": nodes, "edges": edges}, f)
    print(f"\nWrote {out_graph}  ({len(nodes)} nodes, {len(edges)} edges)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--binary", action="store_true",
        help="Use binary w (1.0/0.0) instead of method weights — "
             "time-only baseline.",
    )
    args = parser.parse_args()

    print("Loading fights…")
    df = load_fights(FIGHTS_CSV, binary=args.binary)
    print(f"  {len(df)} fights, {df['method_clean'].nunique()} method classes")
    print(f"  mode: {'binary w (time only)' if args.binary else 'method-weighted w'}")

    print("Fitting rolling-BT…")
    master, history = fit_rolling_bt(df)

    out_csv = OUT_RATINGS_BINARY if args.binary else OUT_RATINGS
    out_graph = OUT_GRAPH_BINARY if args.binary else OUT_GRAPH
    export(df, master, history, out_csv, out_graph)


if __name__ == "__main__":
    main()
