# Added for simulated_MEWing in 2026: runs Carve-Complete-Cleanup on the paper's states.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
"""See the Comparison methods section of README.md."""

import argparse
import json
import os
import sys

_DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
import time

sys.path.append(".")
from partisan_data import load_state_graph
from gingles import gingles
from metrics import report_metrics, average_polsby_popper, number_of_county_splits, number_of_gingles_districts

STATE_CONFIGS = {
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
    "SC": dict(
        json_path=os.path.join(_DATA, "SC/SC_Processed_Precincts.json"),
        k=7, d_col="G24PREDHAR", r_col="G24PRERTRU", target_party="R",
        population_col="population", county_col="COUNTYFP",
    ),
    "CA": dict(
        json_path=os.path.join(_DATA, "CA/ca.json"),
        k=52, d_col="PRE20D", r_col="PRE20R", target_party="D",
        population_col="TOTPOP", county_col="FIPS_CODE",
    ),
    # 10083 nodes -- bigger than GA/SC/CO, well under CA. Uses the same
    # unstripped-adjacency-source fix as GA/CA (il.json, not
    # il_dual_graph_stripped.json) since only the unstripped file kept a
    # real shared_perim field (verified directly: nonzero values present).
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
}


def main():
    parser = argparse.ArgumentParser(description="Carve-Complete-Cleanup for safe partisan districts")
    parser.add_argument("state", choices=STATE_CONFIGS.keys())
    parser.add_argument("--safe-threshold", type=float, default=0.55)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--mvap-upper", type=float, default=1.0)
    parser.add_argument("--mvap-excess-penalty", type=float, default=0.001)
    parser.add_argument("--polsby-popper-cutoff", type=float, default=0.125)
    parser.add_argument("--carve-time-limit", type=int, default=300,
                        help="Per-MISOCP time limit (seconds) during Carve; paper's own default is 3600")
    parser.add_argument("--h", type=int, default=1, help="Max hop parameter for Cleanup local search")
    parser.add_argument("--preserve-splits", action="store_true", default=True,
                        help="Cleanup cannot introduce new county splits (default, matches the paper)")
    parser.add_argument("--no-preserve-splits", dest="preserve_splits", action="store_false",
                        help="Let Cleanup trade county splits for compactness during local search")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to save/load the pre-Cleanup plan (Carve+Complete's output) -- "
                             "if it already exists, Carve+Complete is skipped and Cleanup resumes "
                             "straight from it; otherwise it's written once Carve+Complete finish. "
                             "Useful on large states where Carve+Complete take hours but a Cleanup-"
                             "side bug shouldn't cost repaying that time on every retry.")
    parser.add_argument("--max-num-split", type=int, default=2,
                        help="Max counties a single carved district may touch (paper's own design "
                             "only ever tries 0/1/2, i.e. default 2). Values above 2 are a genuine "
                             "extension (get_ordering's own connected-county-subset enumeration) -- "
                             "only tractable on small-county states.")
    parser.add_argument("--min-num-split", type=int, default=0,
                        help="Skip straight to this num_split value instead of starting at 0 (which "
                             "is already a no-op -- get_ordering(G,0) returns an empty list, so real "
                             "work always starts at num_split=1, whole-counties-only, by default). "
                             "A higher value means every solve, including the very first district, is "
                             "over a bigger/harder MISOCP (more counties held at full precinct "
                             "granularity in the coarsened graph), not just a few extra late-pass "
                             "solves -- expect a real slowdown, not just more combinations tried.")
    parser.add_argument("--no-partisan", action="store_true",
                        help="Run Carve-Complete-Cleanup with NO minority/partisan constraint at "
                             "all (minority=None) -- pure compactness, a fair competitor for MEW's "
                             "own compactness.rs since CCC's normal 'partisan' mode always carries "
                             "a safe-seat constraint alongside compactness. build_single_district_mip "
                             "already skips its whole minority-constraint block cleanly for "
                             "minority=None (verified by reading it directly), and report_metrics / "
                             "cleanup.py's mip_local_search are both already None-safe -- this flag "
                             "just threads None through instead of 'partisan', no other code changes "
                             "needed. --safe-threshold/--mvap-upper/--mvap-excess-penalty are ignored "
                             "when this is set.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-time-limits", action="store_true",
                        help="no Gurobi time limits: every solve runs to optimality or a proof of "
                             "infeasibility, so the result does not depend on machine load")
    parser.add_argument("--time-limit", type=float, default=None,
                        help="Gurobi time limit in seconds for every solve, replacing the defaults")
    args = parser.parse_args()
    import solve_log
    solve_log.TIME_LIMITS = not args.no_time_limits
    solve_log.SECONDS = args.time_limit
    if args.seed is not None:
        from seeding import seed_everything
        seed_everything(args.seed, args.state)

    cfg = dict(STATE_CONFIGS[args.state])
    print(f"Loading {args.state} graph from {cfg['json_path']} ...")
    G = load_state_graph(
        cfg["json_path"], k=cfg["k"], epsilon=args.epsilon,
        d_col=cfg["d_col"], r_col=cfg["r_col"], target_party=cfg["target_party"],
        population_col=cfg["population_col"], county_col=cfg["county_col"],
    )
    print(f"n={G.number_of_nodes()}, edges={G.number_of_edges()}, k={G._k}, "
          f"pop band=[{G._L:.0f}, {G._U:.0f}]")

    minority_mode = None if args.no_partisan else "partisan"

    t0 = time.time()
    plan = gingles(
        G, minority_mode, mvap_lower=args.safe_threshold, mvap_upper=args.mvap_upper,
        mvap_excess_penalty=args.mvap_excess_penalty, polsby_popper_cutoff=args.polsby_popper_cutoff,
        h=args.h, preserve_splits=args.preserve_splits, carve_time_limit=args.carve_time_limit,
        checkpoint_path=args.checkpoint, max_num_split=args.max_num_split, min_num_split=args.min_num_split,
    )
    elapsed = time.time() - t0

    label = "no_partisan (compactness only)" if args.no_partisan else f"safe_threshold={args.safe_threshold}"
    print(f"\n=== FINAL RESULT ({args.state}, {label}) ===")
    print(f"Total wall time: {elapsed:.1f}s")
    report_metrics(G, plan, minority_mode, mvap_lower=args.safe_threshold, verbose=True)

    out_path = args.out or (
        f"results_{args.state}_nopartisan.json" if args.no_partisan
        else f"results_{args.state}_partisan_t{int(args.safe_threshold*100)}.json"
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(plan, f)
    print(f"Saved plan ({len(plan)} districts) to {out_path}")
    print(f"RESULT safe_seats={0 if minority_mode is None else number_of_gingles_districts(G, plan, minority_mode, mvap_lower=args.safe_threshold)} county_splits={number_of_county_splits(G, plan)} "
          f"avg_pp={average_polsby_popper(G, plan):.4f} districts={len(plan)} seconds={elapsed:.1f}", flush=True)
    print(solve_log.timing_line(elapsed), flush=True)
    solve_log.write(out_path + ".solves.json", elapsed)


if __name__ == "__main__":
    main()
