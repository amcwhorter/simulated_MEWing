"""See the Comparison methods section of README.md."""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.append(".")

import pandas as pd
from gerrychain import Partition, proposals, updaters, constraints
from gerrychain.optimization import SingleMetricOptimizer
from functools import partial
from gerrychain import tree

from experiments.seeding import seed_everything
from experiments.run_all_burst_parallel import load_gc_graph, count_seats, EXPERIMENTS, POPCOL, SAFE_THRESHOLD


def total_splits_from_updater(county_split_data) -> int:
    """county_split_data: dict keyed on county id -> CountyInfo(split, nodes,     contains)."""
    return sum(len(v.contains) - 1 for v in county_split_data.values())


def main():
    parser = argparse.ArgumentParser(description="ReCom short bursts, combined safe+splits objective")
    parser.add_argument("state")
    parser.add_argument("n_steps", type=int)
    parser.add_argument("--burst", type=int, default=10)
    parser.add_argument("--splits-weight", type=float, default=1.0)
    parser.add_argument("--run-id", default="01")
    parser.add_argument("--region-surcharge", type=float, default=0.0,
                        help="region-aware ReCom: +S on spanning-tree edges crossing counties (0 = plain ReCom)")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    args = parser.parse_args()
    if args.seed is not None:
        seed_everything(args.seed, f"{args.state}-{args.run_id}")

    exp = next(e for e in EXPERIMENTS if e["state"] == args.state)
    county_field = exp.get("county_field")
    if county_field is None:
        raise ValueError(f"No county_field configured for {args.state} in this script's EXPERIMENTS lookup")

    print(f"[{args.state}] loading graph...", flush=True)
    graph = load_gc_graph(args.state)
    pop_col = exp.get("pop_col", POPCOL)
    d_col, r_col, party = exp["d_col"], exp["r_col"], exp["party"]
    n_districts, pop_tol = exp["n_districts"], exp["pop_tol"]

    totpop = sum(attrs[pop_col] for _, attrs in graph.nodes(data=True))

    chain_updaters = {
        "population": updaters.Tally(pop_col, alias="population"),
        d_col: updaters.Tally(d_col),
        r_col: updaters.Tally(r_col),
        "county_splits": updaters.county_splits("county_splits", county_field),
    }

    def combined_score(partition):
        safe = count_seats(partition, party, d_col, r_col, SAFE_THRESHOLD)
        splits = total_splits_from_updater(partition["county_splits"])
        return safe - args.splits_weight * splits

    initial_partition = None
    for _ in range(100):
        try:
            initial_partition = Partition.from_random_assignment(
                graph=graph, n_parts=n_districts, epsilon=pop_tol, pop_col=pop_col,
                method=tree.recursive_seed_part, updaters=chain_updaters,
            )
            break
        except Exception:
            pass
    if initial_partition is None:
        raise RuntimeError("Could not generate a balanced starting partition after 100 attempts")

    start_safe = count_seats(initial_partition, party, d_col, r_col, SAFE_THRESHOLD)
    start_splits = total_splits_from_updater(initial_partition["county_splits"])
    print(f"[{args.state}] start: safe={start_safe}/{n_districts} splits={start_splits}", flush=True)

    recom_kw = dict(pop_col=pop_col, pop_target=totpop / n_districts, epsilon=pop_tol, node_repeats=1)
    if args.region_surcharge > 0:
        recom_kw["region_surcharge"] = {county_field: args.region_surcharge}
    proposal = partial(proposals.recom, **recom_kw)
    cnstrs = constraints.within_percent_of_ideal_population(initial_partition, pop_tol)
    optimizer = SingleMetricOptimizer(
        proposal=proposal, constraints=cnstrs, initial_state=initial_partition,
        optimization_metric=combined_score, maximize=True,
    )

    n_bursts = args.n_steps // args.burst
    t_start = time.time()
    t_last = t_start
    for i, _ in enumerate(optimizer.short_bursts(args.burst, n_bursts, with_progress_bar=False)):
        now = time.time()
        if now - t_last >= 15.0:
            best = optimizer.best_part
            safe = count_seats(best, party, d_col, r_col, SAFE_THRESHOLD)
            splits = total_splits_from_updater(best["county_splits"])
            print(f"[{args.state}] step {i+1}/{args.n_steps} best_score={optimizer.best_score:.2f} "
                  f"safe={safe}/{n_districts} splits={splits} elapsed={now-t_start:.0f}s "
                  f"steps/sec={(i+1)/(now-t_start):.2f}", flush=True)
            t_last = now

    best = optimizer.best_part
    final_safe = count_seats(best, party, d_col, r_col, SAFE_THRESHOLD)
    final_splits = total_splits_from_updater(best["county_splits"])
    print(f"[{args.state}] DONE: best_score={optimizer.best_score:.2f} "
          f"safe={final_safe}/{n_districts} splits={final_splits} "
          f"elapsed={time.time()-t_start:.0f}s", flush=True)

    # Score the best plan with the same Polsby-Popper code MEW uses.
    import subprocess, tempfile
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    assignment = dict(best.assignment)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("node,district\n")
        for v in sorted(assignment):
            f.write(f"{v},{assignment[v]}\n")
    subprocess.run([os.path.join(repo, "target", "release", "mew"), "score", "--state", args.state, "--plan", f.name], cwd=repo, check=True)
    os.unlink(f.name)


if __name__ == "__main__":
    main()
