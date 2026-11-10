#!/usr/bin/env python3
"""
Multimember SHP (Garg/Gurnee/Rothschild/Shmoys `gerrymandering_mmd`) safe-seat run.
Generates n_root_samples SHP trees with n_districts districts (seats split as evenly as
possible, e.g. n=12 over 38 seats -> 10x3 + 2x4), then for EACH root partition picks the
plan maximizing the target party's SAFE seats (Droop+largest-remainder, 5% adverse swing)
by tree DP over the sampled tree. Prints and saves one safe-seat count per root sample.

Usage: python run_mm_shp.py <STATE> [n_root=10] [seed]
"""
import sys, os, json, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "optimize"))
os.chdir(HERE)        # the vendored code reads ./data/optimization_data
import numpy as np
from generate_multimember import ColumnGenerator
from load import load_election_df

CFG = {  # n_seats, n_districts (even seat split), target party
    "SC": (7, 2, "R"), "CO": (8, 2, "D"), "GA": (14, 4, "R"),
    "IL": (17, 5, "D"), "TX": (38, 12, "R"), "CA": (52, 17, "D"),
}
SWING = 0.05

def droop(T, O, m):
    tot = T + O
    if m == 0 or tot <= 0: return 0
    q = np.floor(tot / (m + 1)) + 1.0
    a, b = np.floor(T / q), np.floor(O / q)
    ta, tr, orr = int(a), T - a * q, O - b * q
    rem = m - int(a) - int(b)
    while rem > 0:
        if tr >= orr: ta += 1; tr -= q
        else: orr -= q
        rem -= 1
    return ta

def safe(T, O, m):
    tot = T + O
    Ts = max(T - SWING * tot, 0.0)
    return min(droop(T, O, m), droop(Ts, O + (T - Ts), m))

def main():
    st = sys.argv[1].upper()
    n_roots = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    if len(sys.argv) > 3:
        sys.path.insert(0, HERE)
        from seeding import seed_everything
        seed_everything(int(sys.argv[3]), st)
    n_seats, n_dist, party = CFG[st]
    base = {'capacity_weights': 'voronoi', 'max_sample_tries': 25, 'parent_resample_trials': 3,
            'n_samples': 3, 'n_root_samples': n_roots, 'max_n_splits': 4, 'min_n_splits': 2,
            'max_split_population_difference': 1.5, 'verbose': False,
            'IP_gap_tol': 1e-4, 'IP_timeout': 10,
            'population_tolerance': 0.05, 'use_HR_4000_rules': False,
            'state': st, 'n_districts': n_dist, 'n_seats': n_seats}
    t0 = time.time()
    cg = ColumnGenerator(base)
    cg.generate()
    gen_t = time.time() - t0
    ed = load_election_df(st)
    cols = list(ed.columns)
    d_col = [c for c in cols if c.startswith("D_")][0]; r_col = [c for c in cols if c.startswith("R_")][0]
    D, R = ed[d_col].values, ed[r_col].values
    tgt, oth = (R, D) if party == "R" else (D, R)
    nodes = {**cg.leaf_nodes, **cg.internal_nodes}

    def val(n):  # safe seats of a single-district leaf
        a = list(n.area)
        return safe(tgt[a].sum(), oth[a].sum(), n.n_seats)
    def best(n):
        if not n.children_ids: return val(n)
        return max(sum(best(nodes[c]) for c in br) for br in n.children_ids)
    root = cg.root
    per_root = [sum(best(nodes[c]) for c in br) for br in root.children_ids]
    for s in per_root:
        print(f"RESULT safe_seats={s}", flush=True)
    print(f"{st} party={party} n_districts={n_dist} roots={len(per_root)} "
          f"safe_per_root={per_root} min={min(per_root)} mean={np.mean(per_root):.2f} "
          f"max={max(per_root)} gen_time={gen_t:.0f}s infeasible={cg.n_infeasible_partitions} "
          f"failed_roots={cg.failed_root_samples}", flush=True)

if __name__ == "__main__":
    main()
