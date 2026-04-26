"""
UFC Whole-History Rating (WHR) solver.

Following Coulom 2008 ("Whole-History Rating: A Bayesian Rating System for
Players of Time-Varying Strength").

Model
-----
Each fighter has a strength r_i(t) which varies over time as a Wiener process:
    r_i(t+dt) - r_i(t) ~ Normal(0, w * dt)
For each fight between i and j on date t:
    P(i beats j) = 1 / (1 + exp(r_j(t) - r_i(t)))       (Bradley-Terry in log scale)
A weak global prior r_i(t) ~ Normal(0, sigma0^2) is added on every fighter-day
to keep ratings finite (handles undefeated/winless fighters).

Internally we work in natural-log (BT) scale. We convert to "Elo-style" at the
end via  elo = r * 400/ln(10) + 1500  so a 400-elo gap = 10:1 odds.

Algorithm
---------
Each fighter has their rating sampled only at dates they fought. Call these
(t_1 < t_2 < ... < t_n) with ratings (r_1, ..., r_n). For a fixed fighter,
holding all opponents' ratings fixed, the MAP update for this fighter's vector
is a Newton step on a tridiagonal system:
  - likelihood term from each fight on day t_k contributes to position k
  - random-walk prior contributes tri-diagonal coupling between k and k+1
  - global prior contributes a diagonal term at every k

We iterate: update fighter 1's trajectory, then fighter 2's, ... and repeat
full sweeps until convergence.
"""

import numpy as np
import pandas as pd
from collections import defaultdict
import json
import time as _time


# ---- Config ----
# Drift: variance per day of the random walk, in natural-log BT units.
# 400 Elo = ln(10) nat, so 1 nat ≈ 173.7 Elo.
# Target: allow ~100 Elo of drift over 365 days (1 stddev).
# So stddev_per_year_nat = 100/173.7 ≈ 0.576, variance/day = 0.576^2/365 ≈ 0.00091
W_PER_DAY = 0.00091

# Global prior: each fighter's rating is weakly pulled toward 0 (= "average
# UFC fighter"). This handles lossless/winless fighters and debuts.
# Stddev 2.0 in nat ≈ 347 Elo — broad enough not to dominate but finite.
SIGMA0 = 2.0
SIGMA0_INV2 = 1.0 / (SIGMA0 ** 2)  # precision

# Convergence
MAX_SWEEPS = 40
TOL = 1e-4  # max |update| (in nat) below which we stop


def load_fights(path):
    df = pd.read_csv(path)
    df['result_clean'] = df['result'].apply(
        lambda x: 'nc' if 'nc' in str(x).lower()
        else ('draw' if 'draw' in str(x).lower() else 'win')
    )
    df['method_clean'] = df['method'].apply(
        lambda x: 'KO' if 'KO' in str(x) else ('SUB' if 'SUB' in str(x) else 'DEC')
    )
    df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')
    df = df[df['result_clean'] != 'nc'].copy()
    df = df.dropna(subset=['date_parsed'])
    df = df.sort_values('date_parsed').reset_index(drop=True)
    return df


def build_whr_state(df):
    """
    Build the data structures WHR needs:
      - For each fighter, a sorted list of unique fight dates (as day-indices)
      - For each fighter-day, references to all fights on that day
    A fighter can have >1 fight on the same day (rare, tournament era) —
    we treat them as the same time-slot (same rating).
    """
    all_fighters = sorted(set(df['fighter_1']).union(df['fighter_2']))
    name_to_idx = {n: i for i, n in enumerate(all_fighters)}
    n_fighters = len(all_fighters)

    # day index = integer days since earliest fight
    min_day = df['date_parsed'].min()
    df['day_idx'] = (df['date_parsed'] - min_day).dt.days.astype(int)

    # For each fighter, the unique days (sorted)
    fighter_days = [list() for _ in range(n_fighters)]
    day_sets = [set() for _ in range(n_fighters)]
    for _, row in df.iterrows():
        for name in (row['fighter_1'], row['fighter_2']):
            i = name_to_idx[name]
            if row['day_idx'] not in day_sets[i]:
                day_sets[i].add(row['day_idx'])
                fighter_days[i].append(row['day_idx'])
    for i in range(n_fighters):
        fighter_days[i].sort()

    # Map (fighter_idx, day_idx) -> position in that fighter's trajectory
    day_pos = [dict() for _ in range(n_fighters)]
    for i in range(n_fighters):
        for k, d in enumerate(fighter_days[i]):
            day_pos[i][d] = k

    # fights_on[i] = list of (my_k, opp_idx, opp_k, outcome)
    #   outcome: +1 if this fighter won, 0 draw, -1 if lost (from this fighter's POV)
    fights_on = [[] for _ in range(n_fighters)]
    for _, row in df.iterrows():
        f1 = name_to_idx[row['fighter_1']]
        f2 = name_to_idx[row['fighter_2']]
        d = row['day_idx']
        k1 = day_pos[f1][d]
        k2 = day_pos[f2][d]
        if row['result_clean'] == 'win':
            # fighter_1 beat fighter_2
            fights_on[f1].append((k1, f2, k2, +1))
            fights_on[f2].append((k2, f1, k1, -1))
        else:  # draw
            fights_on[f1].append((k1, f2, k2, 0))
            fights_on[f2].append((k2, f1, k1, 0))

    # Ratings: list of np.arrays, one per fighter
    ratings = [np.zeros(len(fighter_days[i])) for i in range(n_fighters)]

    return {
        'names': all_fighters,
        'name_to_idx': name_to_idx,
        'fighter_days': fighter_days,
        'fights_on': fights_on,
        'ratings': ratings,
        'min_day': min_day,
        'df': df,
    }


def update_fighter(i, state, w_per_day):
    """
    Newton step for fighter i, holding all other fighters' ratings fixed.
    Solves a symmetric tridiagonal system.

    Log-posterior wrt r = (r_1,...,r_n) for this fighter:
      L = sum_{fights}  [ outcome term ]
          - 0.5 * sum_k (r_{k+1}-r_k)^2 / (w * dt_k)    (random walk prior)
          - 0.5 * sigma0_inv2 * sum_k r_k^2             (global prior)

    Outcome term for a fight where this fighter has rating r_k vs opponent rating r_opp:
      win  : log sigma(r_k - r_opp)
      loss : log sigma(r_opp - r_k) = log(1 - sigma(r_k - r_opp))
      draw : treated as half-win + half-loss (a standard BT trick for draws)
    """
    days = state['fighter_days'][i]
    n = len(days)
    if n == 0:
        return 0.0
    r = state['ratings'][i]

    # --- Build gradient g and Hessian H (tridiagonal) ---
    g = np.zeros(n)
    # tri-diag: diag d, off-diag e (length n-1, e[k] couples k and k+1)
    d = np.zeros(n)
    e = np.zeros(max(0, n - 1))

    # 1) Likelihood terms (fights)
    for (my_k, opp_i, opp_k, outcome) in state['fights_on'][i]:
        r_me = r[my_k]
        r_opp = state['ratings'][opp_i][opp_k]
        x = r_me - r_opp
        # sigmoid
        if x >= 0:
            s = 1.0 / (1.0 + np.exp(-x))
        else:
            ex = np.exp(x)
            s = ex / (1.0 + ex)
        # derivative of log-likelihood wrt r_me:
        #   win  : 1 - s
        #   loss : -s
        #   draw: 0.5 * ((1-s) + (-s)) = 0.5 - s
        if outcome == +1:
            g[my_k] += (1.0 - s)
        elif outcome == -1:
            g[my_k] += (-s)
        else:
            g[my_k] += (0.5 - s)
        # 2nd derivative wrt r_me is -s(1-s) regardless of outcome (for BT with
        # half-win/half-loss draws). Contribution to H is +s(1-s) to diagonal.
        d[my_k] += s * (1.0 - s)

    # 2) Random-walk prior
    # -0.5 * (r_{k+1} - r_k)^2 / (w * dt_k). Contribution to gradient:
    #   d/dr_k     : (r_{k+1} - r_k) / (w*dt_k)    (positive on left side of gap)
    #   d/dr_{k+1} : -(r_{k+1} - r_k) / (w*dt_k)
    # 2nd derivative: -1/(w*dt_k) on diag for both r_k and r_{k+1};
    #                 +1/(w*dt_k) on off-diag.
    for k in range(n - 1):
        dt = max(1, days[k + 1] - days[k])  # avoid div-zero
        prec = 1.0 / (w_per_day * dt)
        diff = r[k + 1] - r[k]
        g[k]     +=  diff * prec
        g[k + 1] += -diff * prec
        d[k]     += prec
        d[k + 1] += prec
        e[k]     += -prec  # off-diag is negative because Hessian is -d2L/dr2

    # 3) Global prior ~ Normal(0, sigma0^2): gradient -= sigma0_inv2 * r
    g -= SIGMA0_INV2 * r
    d += SIGMA0_INV2

    # Newton step: solve H * delta = g  where H is symmetric tridiagonal with
    # diagonal d and off-diagonal -e (careful with sign: we have 2nd deriv of
    # -log-posterior contributions as computed above; positive-definite).
    # But we added off-diagonals as -prec; in the symmetric tridiag solver we
    # pass off-diag e as-is.
    delta = _solve_tridiag(d, e, g)

    # Update with a simple step (no line search; Newton is well-behaved here)
    r_new = r + delta
    state['ratings'][i] = r_new
    return float(np.max(np.abs(delta)))


def _solve_tridiag(d, e, b):
    """
    Solve a symmetric tridiagonal system A x = b where
      A has diagonal d (length n) and sub/super-diagonal e (length n-1).
    Thomas algorithm.
    """
    n = len(d)
    if n == 1:
        return np.array([b[0] / d[0]])
    # Forward sweep
    c_prime = np.empty(n - 1)
    d_prime = np.empty(n)
    c_prime[0] = e[0] / d[0]
    d_prime[0] = b[0] / d[0]
    for k in range(1, n - 1):
        m = d[k] - e[k - 1] * c_prime[k - 1]
        c_prime[k] = e[k] / m
        d_prime[k] = (b[k] - e[k - 1] * d_prime[k - 1]) / m
    m = d[n - 1] - e[n - 2] * c_prime[n - 2]
    d_prime[n - 1] = (b[n - 1] - e[n - 2] * d_prime[n - 2]) / m
    # Back-substitution
    x = np.empty(n)
    x[n - 1] = d_prime[n - 1]
    for k in range(n - 2, -1, -1):
        x[k] = d_prime[k] - c_prime[k] * x[k + 1]
    return x


def run_whr(df, max_sweeps=MAX_SWEEPS, tol=TOL, w_per_day=W_PER_DAY):
    state = build_whr_state(df)
    n_fighters = len(state['names'])
    print(f"  {n_fighters} fighters, {sum(len(d) for d in state['fighter_days'])} fighter-day ratings to solve")

    for sweep in range(max_sweeps):
        t0 = _time.time()
        max_delta = 0.0
        # Random order helps convergence
        order = np.random.permutation(n_fighters)
        for i in order:
            md = update_fighter(i, state, w_per_day)
            if md > max_delta:
                max_delta = md
        dt = _time.time() - t0
        print(f"  sweep {sweep+1:2d}  max|Δ| = {max_delta:.5f}  ({dt:.1f}s)")
        if max_delta < tol:
            print(f"  Converged.")
            break
    else:
        print(f"  Hit max_sweeps ({max_sweeps}), final max|Δ| = {max_delta:.5f}")

    return state


def compute_uncertainty(state, w_per_day):
    """
    For each fighter, compute the standard deviation of their trajectory
    values by inverting the diagonal blocks of the full Hessian (same
    tridiagonal system used in the Newton update).

    This is the standard WHR uncertainty: holding all other fighters' ratings
    fixed, the posterior over this fighter's trajectory is Gaussian with
    covariance H^-1. We only need the diagonal of H^-1 (= per-date variances).

    For an n×n symmetric tridiagonal H with diagonal d, off-diagonal e, the
    diagonal entries of H^-1 can be computed in O(n) via the LDL' decomposition.
    """
    n_fighters = len(state['names'])
    uncertainties = [np.zeros(len(d)) for d in state['fighter_days']]

    for i in range(n_fighters):
        days = state['fighter_days'][i]
        n = len(days)
        if n == 0:
            continue
        r = state['ratings'][i]

        # Build Hessian (positive-definite form) same way as in update_fighter
        d = np.zeros(n)
        e = np.zeros(max(0, n - 1))

        for (my_k, opp_i, opp_k, outcome) in state['fights_on'][i]:
            r_me = r[my_k]
            r_opp = state['ratings'][opp_i][opp_k]
            x = r_me - r_opp
            if x >= 0:
                s = 1.0 / (1.0 + np.exp(-x))
            else:
                ex = np.exp(x)
                s = ex / (1.0 + ex)
            d[my_k] += s * (1.0 - s)

        for k in range(n - 1):
            dt = max(1, days[k + 1] - days[k])
            prec = 1.0 / (w_per_day * dt)
            d[k] += prec
            d[k + 1] += prec
            e[k] += -prec

        d += SIGMA0_INV2

        # Compute diagonal of H^-1 for symmetric tridiagonal H.
        # Use the formula based on LDL' decomposition:
        #   H = L D L', with L unit lower bidiagonal (sub-diag l_k),
        #                   D diagonal (entries d'_k)
        # Then (H^-1)_{kk} = sum over paths... Easier: use a well-known
        # O(n) recursion. We'll compute theta (leading principal minors)
        # and phi (trailing), then diag(H^-1)_k = theta_{k-1} * phi_{k+1} / det(H).
        # See Meurant (1992), Usmani (1994).

        # theta[0..n]: theta[0]=1, theta[k]=d[k-1]*theta[k-1] - e[k-2]^2 * theta[k-2]
        theta = np.zeros(n + 1)
        theta[0] = 1.0
        theta[1] = d[0]
        for k in range(2, n + 1):
            theta[k] = d[k - 1] * theta[k - 1] - (e[k - 2] ** 2) * theta[k - 2]

        # phi[n+1..0]: phi[n+1]=1, phi[n]=d[n-1], phi[k]=d[k-1]*phi[k+1] - e[k-1]^2 * phi[k+2]
        phi = np.zeros(n + 2)
        phi[n + 1] = 1.0
        if n >= 1:
            phi[n] = d[n - 1]
        for k in range(n - 1, 0, -1):
            phi[k] = d[k - 1] * phi[k + 1] - (e[k - 1] ** 2) * phi[k + 2]

        det_H = theta[n]
        if det_H <= 0 or not np.isfinite(det_H):
            # Numerical failure — fall back to a rough estimate
            uncertainties[i] = np.sqrt(1.0 / np.maximum(d, 1e-12))
            continue

        var = np.empty(n)
        for k in range(n):
            var[k] = theta[k] * phi[k + 2] / det_H
        var = np.maximum(var, 1e-12)
        uncertainties[i] = np.sqrt(var)

    return uncertainties


def nat_to_elo(r):
    return r * 400.0 / np.log(10) + 1500.0


def nat_stddev_to_elo(s):
    # Stddev scales linearly (additive shift doesn't affect stddev)
    return s * 400.0 / np.log(10)


def export(state, out_ratings_csv, out_graph_json, uncertainties):
    names = state['names']
    fighter_days = state['fighter_days']
    ratings = state['ratings']
    min_day = state['min_day']
    df = state['df']

    # Build per-fighter summary: current rating (last date), peak rating
    # (max over their trajectory), record
    records = defaultdict(lambda: {'w': 0, 'l': 0, 'd': 0})
    for _, row in df.iterrows():
        f1 = row['fighter_1']; f2 = row['fighter_2']
        if row['result_clean'] == 'win':
            records[f1]['w'] += 1; records[f2]['l'] += 1
        else:
            records[f1]['d'] += 1; records[f2]['d'] += 1

    rows = []
    trajectories = {}  # name -> list of {date, rating, sd}
    for i, name in enumerate(names):
        if len(fighter_days[i]) == 0:
            continue
        r = ratings[i]
        sd_nat = uncertainties[i]
        r_elo = nat_to_elo(r)
        sd_elo = nat_stddev_to_elo(sd_nat)
        peak_idx = int(np.argmax(r_elo))
        peak = float(r_elo[peak_idx])
        peak_sd = float(sd_elo[peak_idx])
        current = float(r_elo[-1])
        current_sd = float(sd_elo[-1])
        rec = records[name]
        rows.append({
            'fighter': name,
            'current_rating': round(current, 1),
            'current_sd': round(current_sd, 1),
            'peak_rating': round(peak, 1),
            'peak_sd': round(peak_sd, 1),
            'wins': rec['w'], 'losses': rec['l'], 'draws': rec['d'],
            'total_fights': rec['w'] + rec['l'] + rec['d'],
        })
        # Export trajectory
        traj = []
        for k, d in enumerate(fighter_days[i]):
            date = (min_day + pd.Timedelta(days=int(d))).strftime('%Y-%m-%d')
            traj.append({
                'date': date,
                'rating': round(float(r_elo[k]), 1),
                'sd': round(float(sd_elo[k]), 1),
            })
        trajectories[name] = traj

    out_df = pd.DataFrame(rows).sort_values('current_rating', ascending=False).reset_index(drop=True)
    out_df.to_csv(out_ratings_csv, index=False)
    print(f"\nWrote ratings to {out_ratings_csv}")
    print(f"\nTop 25 by CURRENT rating (>= 5 fights):")
    print(out_df[out_df['total_fights'] >= 5].head(25).to_string(index=False))

    # Build graph JSON
    nodes = []
    for _, row in out_df.iterrows():
        nodes.append({
            'id': row['fighter'],
            'rating': float(row['current_rating']),
            'sd': float(row['current_sd']),
            'peak': float(row['peak_rating']),
            'peak_sd': float(row['peak_sd']),
            'w': int(row['wins']), 'l': int(row['losses']), 'd': int(row['draws']),
            'trajectory': trajectories[row['fighter']],
        })
    node_set = {n['id'] for n in nodes}

    edges = []
    for _, row in df.iterrows():
        f1 = row['fighter_1']; f2 = row['fighter_2']
        if f1 not in node_set or f2 not in node_set:
            continue
        edges.append({
            'fighter_1': f1,
            'fighter_2': f2,
            'result': row['result_clean'],
            'method': row['method_clean'],
            'round': int(row['round']) if pd.notna(row['round']) else None,
            'date': row['date_parsed'].strftime('%Y-%m-%d') if pd.notna(row['date_parsed']) else None,
            'event': row['event'],
        })

    with open(out_graph_json, 'w') as f:
        json.dump({'nodes': nodes, 'edges': edges}, f)
    print(f"Wrote graph to {out_graph_json} ({len(nodes)} nodes, {len(edges)} edges)")

    return out_df


if __name__ == '__main__':
    print("Loading data...")
    df = load_fights('UFC-Elo-Engine/4_12_26.csv')
    print(f"  {len(df)} fights")
    print("Running WHR solver...")
    state = run_whr(df)
    print("Computing uncertainty...")
    unc = compute_uncertainty(state, W_PER_DAY)
    export(state, 'whr_ratings.csv', 'whr_graph.json', unc)
