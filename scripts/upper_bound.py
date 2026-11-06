#!/usr/bin/env python3
"""
Proven upper bound on safe seats for multimember districting, ported from
Kroger, Validi, Hicks & Perimi, "Bounding the number and the diameter of
optimal compact Black-majority districts" (2024), Sec. 5.1, MIP (2):
a labeling model that DROPS contiguity and compactness, keeping only
population balance + the numerosity (partisan) condition.  Any real plan is
feasible for the relaxation, so its optimum is a valid upper bound.

Multimember adaptation:
  * district j has magnitude m_j and population band m_j * [L, U] (per-seat
    ideal = total_pop / sum(m), eps = 0.05, same as every other experiment).
  * Replace the single binary z_j by seat-level binaries s_{j,t}, t=1..m_j
    ("district j has >= t safe seats for the target party").
  * Necessary condition for >= t safe seats after a uniform adverse swing
    (Droop quota, solid coalitions): target share >= t/(m_j+1) + swing.
    (If target share - swing <= t/(m+1) the rival holds >= m-t+1 quotas'
    worth of votes and takes >= m-t+1 seats.)  Using this as the constraint
    only RELAXES the true rule (largest-remainder can't help below it), so
    the optimum is still a valid upper bound.
  * Linear in x:  sum_v (T_v - theta*(T_v+O_v)) x_vj >= -M (1 - s_jt).
  * Symmetry breaking (paper eq. 2e): within equal-magnitude districts,
    seats(j) non-increasing in j; s_{j,t} <= s_{j,t-1}.
"""
import argparse, os, sys, time
from collections import defaultdict
import numpy as np
import gurobipy as gp
from gurobipy import GRB

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "competitors", "ccc"))
from run_partisan import STATE_CONFIGS          # same data/columns as every other run
from partisan_data import load_state_graph

SCHEMES = {
    "SC": [3, 4], "CO": [4, 4], "GA": [3, 3, 4, 4],
    "IL": [3, 3, 3, 3, 5], "TX": [3] * 10 + [4] * 2, "CA": [3] * 16 + [4],
}

def droop_seats(T, O, m):
    """Exact Droop + largest-remainder rule (mirrors energy.rs droop_quota_seats)."""
    tot = T + O
    if m == 0 or tot <= 0:
        return 0
    q = np.floor(tot / (m + 1)) + 1.0
    a, b = np.floor(T / q), np.floor(O / q)
    ta, tr, orr = int(a), T - a * q, O - b * q
    rem = m - int(a) - int(b)
    while rem > 0:
        if tr >= orr:
            ta += 1; tr -= q
        else:
            orr -= q
        rem -= 1
    return ta

def safe_seats(T, O, m, sw):
    tot = T + O
    Ts = max(T - sw * tot, 0.0)
    return min(droop_seats(T, O, m), droop_seats(Ts, O + (T - Ts), m))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state", choices=SCHEMES)
    ap.add_argument("--mags", type=str, default=None, help="override, e.g. 3,3,4,4")
    ap.add_argument("--single-member", action="store_true", help="bound for k single-member districts")
    ap.add_argument("--swing", type=float, default=0.05)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--timelimit", type=int, default=3600)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    if args.single_member:
        mags = [1] * STATE_CONFIGS[args.state]["k"]
    else:
        mags = [int(x) for x in args.mags.split(",")] if args.mags else SCHEMES[args.state]
    cfg = dict(STATE_CONFIGS[args.state])
    cfg["k"] = len(mags)
    G = load_state_graph(epsilon=args.epsilon, **cfg)
    nodes = list(G.nodes)
    pop = np.array([G.nodes[v]["TOTPOP"] for v in nodes], float)
    tgt = np.array([G.nodes[v]["MVAP"] for v in nodes], float)   # target-party votes
    tot = np.array([G.nodes[v]["VAP"] for v in nodes], float)    # two-party votes
    n, K = len(nodes), len(mags)
    seats_total = sum(mags)
    ideal = pop.sum() / seats_total
    print(f"{args.state}: n={n} districts={K} mags={mags} seats={seats_total} swing={args.swing}")

    m = gp.Model()
    m.Params.TimeLimit = args.timelimit
    m.Params.Threads = args.threads
    x = m.addVars(n, K, vtype=GRB.BINARY, name="x")
    s = {(j, t): m.addVar(vtype=GRB.BINARY, name=f"s_{j}_{t}")
         for j in range(K) for t in range(1, mags[j] + 1)}
    m.setObjective(gp.quicksum(s.values()), GRB.MAXIMIZE)

    m.addConstrs((x.sum(v, "*") == 1 for v in range(n)), name="assign")
    Vtot = tot.sum()
    for j in range(K):
        lo = mags[j] * ideal * (1 - args.epsilon)
        hi = mags[j] * ideal * (1 + args.epsilon)
        popj = gp.quicksum(pop[v] * x[v, j] for v in range(n))
        m.addConstr(popj >= lo); m.addConstr(popj <= hi)
        for t in range(1, mags[j] + 1):
            theta = t / (mags[j] + 1) + args.swing
            coef = tgt - theta * tot
            M = theta * Vtot
            m.addConstr(gp.quicksum(coef[v] * x[v, j] for v in range(n))
                        >= -M * (1 - s[j, t]))
            if t > 1:
                m.addConstr(s[j, t] <= s[j, t - 1])
    # symmetry breaking within equal-magnitude groups
    groups = defaultdict(list)
    for j, mj in enumerate(mags):
        groups[mj].append(j)
    for js in groups.values():
        for a, b in zip(js, js[1:]):
            m.addConstr(gp.quicksum(s[a, t] for t in range(1, mags[a] + 1))
                        >= gp.quicksum(s[b, t] for t in range(1, mags[b] + 1)))

    t0 = time.time()
    m.optimize()
    if m.SolCount > 0:
        # exact-rule audit of the incumbent: does largest-remainder rounding change anything?
        T = np.zeros(K); O = np.zeros(K)
        for v in range(n):
            j = max(range(K), key=lambda jj: x[v, jj].X)
            T[j] += tgt[v]; O[j] += tot[v] - tgt[v]
        exact = sum(safe_seats(T[j], O[j], mags[j], args.swing) for j in range(K))
        print(f"AUDIT {args.state}: relaxed incumbent={m.ObjVal:.0f}, exact STV rule on same plan={exact}")
    print(f"{args.state} mags={mags}: incumbent={m.ObjVal:.0f} "
          f"UPPER_BOUND={m.ObjBound:.2f} / {seats_total} gap={m.MIPGap:.3f} "
          f"time={time.time()-t0:.0f}s status={m.Status}")
    print(f"RESULT bound={int(np.floor(m.ObjBound + 1e-6))}", flush=True)

if __name__ == "__main__":
    main()
