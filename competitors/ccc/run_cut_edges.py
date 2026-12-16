# Added for simulated_MEWing in 2026: runs Complete alone to minimize cut edges.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
"""
Runs the Carve-Complete-Cleanup paper's own machinery to find a whole-plan
cut-edge-minimizing districting, as a direct comparison against the exact
whole-plan IP (whole_plan_scaling_test.py --objective cut, which found zero
feasible solutions in 12 hours on SC) and MEW/ReCom's own cut-edge results.

No Carve step is used at all: complete.py's recursive_bipartition_heuristic
already has a pure `objective='cut_edges'` MISOCP wired in (no compactness,
no partisan/minority term) for exactly this kind of split -- calling it with
an empty gingles_districts list treats the WHOLE graph as one size-k cluster
and recursively bipartitions it top-down, entirely via that objective. This
reuses already-tested code (the same function every other CCC run calls to
fill in whatever Carve doesn't claim) rather than writing a new MIP.

Cleanup is deliberately NOT run afterward: its local search is hardcoded to
an inverse-Polsby-Popper objective (see cleanup.py), which would fight a
pure cut-edges goal rather than support it -- this is meant to be the
cut-edges analog of the compactness-only --no-partisan CCC runs, not a
compactness-flavored result.

Run from Polsby_Popper_optimization/src:
    python run_cut_edges.py SC
"""

import argparse
import json
import os
import os
import sys

_DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
import time

sys.path.append(".")
from partisan_data import load_state_graph
from complete import recursive_bipartition_heuristic
from metrics import number_of_cut_edges, number_of_county_splits, average_polsby_popper

# Same per-state configs as run_partisan.py's STATE_CONFIGS -- d_col/r_col/
# target_party are loaded but never used by this script (no partisan term
# anywhere in a pure cut-edges objective), kept only so load_state_graph's
# existing signature (and its NaN-sanitization/disconnection-fixup, already
# verified for every state) doesn't need its own cut-edges-specific variant.
STATE_CONFIGS = {
    "SC": dict(
        json_path=os.path.join(_DATA, "SC/SC_Processed_Precincts.json"),
        k=7, d_col="G24PREDHAR", r_col="G24PRERTRU", target_party="R",
        population_col="population", county_col="COUNTYFP",
    ),
    "CO": dict(
        json_path=os.path.join(_DATA, "CO/co.json"),
        k=8, d_col="PRE20D", r_col="PRE20R", target_party="D",
        population_col="TOTPOP", county_col="COUNTYFP20",
    ),
    "GA": dict(
        json_path=os.path.join(_DATA, "GA/GA_Processed_Precincts.json"),
        k=14, d_col="G20PREDBID", r_col="G20PRERTRU", target_party="R",
        population_col="population", county_col="COUNTYFP",
    ),
    "IL": dict(
        json_path=os.path.join(_DATA, "IL/il.json"),
        k=17, d_col="PRE20D", r_col="PRE20R", target_party="D",
        population_col="TOTPOP", county_col="COUNTYFP20",
    ),
    "TX": dict(
        json_path=os.path.join(_DATA, "TX/tx.json"),
        k=38, d_col="PRE20D", r_col="PRE20R", target_party="R",
        population_col="TOTPOP", county_col="CNTY18",
    ),
    "CA": dict(
        json_path=os.path.join(_DATA, "CA/ca.json"),
        k=52, d_col="PRE20D", r_col="PRE20R", target_party="D",
        population_col="TOTPOP", county_col="FIPS_CODE",
    ),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("state", choices=STATE_CONFIGS.keys())
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-time-limits", action="store_true",
                        help="no Gurobi time limits: every solve runs to optimality or a proof of "
                             "infeasibility, so the result does not depend on machine load")
    parser.add_argument("--time-limit", type=float, default=None,
                        help="Gurobi time limit in seconds for every solve, replacing the defaults")
    args = parser.parse_args()
    import solve_log
    solve_log.TIME_LIMITS = not args.no_time_limits
    solve_log.SECONDS = args.time_limit

    cfg = STATE_CONFIGS[args.state]
    print(f"[{args.state}] loading graph from {cfg['json_path']}...", flush=True)
    G = load_state_graph(cfg["json_path"], cfg["k"], args.epsilon, cfg["d_col"], cfg["r_col"],
                          cfg["target_party"], population_col=cfg["population_col"],
                          county_col=cfg["county_col"])
    print(f"[{args.state}] n={G.number_of_nodes()}, edges={G.number_of_edges()}, k={G._k}, "
          f"L={G._L:.0f}, U={G._U:.0f}", flush=True)

    t0 = time.time()
    solve_log.set_stage("complete")
    districts = recursive_bipartition_heuristic(G, gingles_districts=[])
    elapsed = time.time() - t0

    num_districts = len(districts)
    total_nodes = sum(len(d) for d in districts)
    cuts = number_of_cut_edges(G, districts) if num_districts == G._k else None
    splits = number_of_county_splits(G, districts) if num_districts == G._k else None
    avg_pp = average_polsby_popper(G, districts) if num_districts == G._k else None

    print(f"[{args.state}] DONE in {elapsed:.1f}s: {num_districts} districts "
          f"(expected {G._k}), {total_nodes}/{G.number_of_nodes()} nodes assigned", flush=True)
    if num_districts == G._k:
        print(f"RESULT cut_edges={cuts} county_splits={splits} avg_pp={avg_pp:.4f} seconds={elapsed:.1f}", flush=True)
        print(f"[{args.state}] cut_edges={cuts}, county_splits={splits}, avg_pp={avg_pp:.4f}", flush=True)
    else:
        print(f"[{args.state}] WARNING: did not produce exactly k districts (likely an "
              f"unsplittable multidistrict remainder) -- see complete.py's own output above "
              f"for which cluster failed.", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({
                "state": args.state, "elapsed": elapsed, "num_districts": num_districts,
                "expected_k": G._k, "cut_edges": cuts, "county_splits": splits, "avg_pp": avg_pp,
                "districts": districts,
            }, f)
        print(f"[{args.state}] wrote {args.out}", flush=True)
        solve_log.write(args.out + ".solves.json", elapsed)
    print(solve_log.timing_line(elapsed), flush=True)
