"""
Parallelized short-burst benchmark — all SHP states.

Each process runs all experiments once and writes its own CSV to
results/burst_run<id>_<timestamp>.csv. A combined summary CSV is written at
the end to results/burst_benchmark_<timestamp>.csv. Reports both safe seats
(vote share > SAFE_THRESHOLD, default 0.55) and seats in general (vote share
> MAJ_THRESHOLD, 0.5); the chain optimizes for safe seats.

Uses ProcessPoolExecutor for true multicore parallelism. Each worker loads
its own graphs so nothing large is pickled across process boundaries.

Run from the gerrypy_daniel root:
    python experiments/run_all_burst_parallel.py
    python experiments/run_all_burst_parallel.py --steps 500000 --runs 10
    python experiments/run_all_burst_parallel.py --burst 10 --steps 100000

Options:
    --steps N   Steps per run (default 100000)
    --burst N   Burst size   (default 10)
    --runs  N   Independent runs per experiment (default 10)
"""

import sys
import os
import time
import csv
import json
import argparse
import warnings
import math
import concurrent.futures
from collections import defaultdict
from datetime import datetime
from functools import partial

import networkx as nx

warnings.filterwarnings("ignore")

# Resolve the project root once at import time so worker processes inherit it
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from gerrychain import Graph, Partition, proposals, updaters, constraints, tree
from gerrychain.optimization import SingleMetricOptimizer
from experiments.prepare_state_data import STATE_CFG

POPCOL = "TOTPOP"
SAFE_THRESHOLD = 0.55
MAJ_THRESHOLD = 0.5

EXPERIMENTS = [
    dict(label="CO_house_D", state="CO", party="D",
         n_districts=8,  d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05,
         county_field="COUNTYFP20", shape_year=2020),
    dict(label="GA_house_R", state="GA", party="R",
         n_districts=14, d_col="G20PREDBID", r_col="G20PRERTRU", pop_tol=0.05,
         pop_col="population", county_field="COUNTYFP", shape_year=2020),
    dict(label="IL_house_D", state="IL", party="D",
         n_districts=17, d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05,
         county_field="COUNTYFP20", shape_year=2020),
    dict(label="CA_house_D", state="CA", party="D",
         n_districts=52, d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05,
         county_field="FIPS_CODE", shape_year=2020),
    dict(label="TX_house_R", state="TX", party="R",
         n_districts=38, d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05,
         county_field="CNTY18", shape_year=2020),
    # dict(label="LA_house_R", state="LA", party="R",
    #      n_districts=6,  d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05),
    # dict(label="MD_house_D", state="MD", party="D",
    #      n_districts=8,  d_col="PRES16D", r_col="PRES16R", pop_tol=0.05),
    # dict(label="MN_house_D", state="MN", party="D",
    #      n_districts=8,  d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05),
    # dict(label="MS_house_R", state="MS", party="R",
    #      n_districts=4,  d_col="USS18D",  r_col="USS18R",  pop_tol=0.05),
    # dict(label="NJ_house_D", state="NJ", party="D",
    #      n_districts=12, d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05),
    dict(label="SC_house_R", state="SC", party="R",
         n_districts=7,  d_col="G24PREDHAR", r_col="G24PRERTRU", pop_tol=0.05,
         pop_col="population", county_field="COUNTYFP", shape_year=2024),
    # dict(label="VA_house_D", state="VA", party="D",
    #      n_districts=11, d_col="PRE20D",  r_col="PRE20R",  pop_tol=0.05),
]


# ---------------------------------------------------------------------------
# Graph loading
# ---------------------------------------------------------------------------

def _sanitize_numeric(v):
    """Bare `NaN` tokens (valid for Python's own json.dump, silently parsed     back by json.load into float('nan')) must not reach gerrychain's Tally     updaters as real NaNs -- e.g."""
    if isinstance(v, float) and math.isnan(v):
        return 0
    return v


def _fixup_discontiguities(G: nx.Graph) -> None:
    """Bridge every graph component beyond the largest to the largest with a
    plain edge -- mirrors `graph.rs`'s `fixup_discontiguities` (Rust) and
    prepare_state_data.py's `_fixup_discontiguities` (SHP), both written to
    fix the identical issue: CA's `ca.json` has 9 small disconnected
    components (11 nodes total -- real offshore islands/harbor slivers never
    adjacency-connected to the mainland in this source file). Left unfixed,
    `tree.recursive_seed_part`'s spanning-tree-based recursive bisection
    (used by `Partition.from_random_assignment` to build the *initial*
    partition, before the ReCom chain even starts) can never place an
    isolated island into a population-balanced, contiguous district via a
    single connected spanning tree -- it just retries the balanced-cut
    search forever (`BipartitionWarning: Failed to find a balanced cut after
    1000 attempts`, repeated), which is exactly the silent-for-16.5-hours
    symptom this fixes, not merely a compactness/cosmetic issue."""
    components = list(nx.connected_components(G))
    if len(components) <= 1:
        return
    components.sort(key=len, reverse=True)
    largest = components[0]
    anchor = next(iter(largest))
    for comp in components[1:]:
        bridge_node = next(iter(comp))
        G.add_edge(anchor, bridge_node)
    print(
        f"  [load_gc_graph] bridged {len(components) - 1} disconnected component(s) "
        f"({sum(len(c) for c in components[1:])} nodes total) into the main graph.",
        flush=True,
    )


def _sanitize_numeric(v):
    """Bare `NaN` tokens (e.g."""
    if isinstance(v, float) and math.isnan(v):
        return 0
    return v


def _fixup_discontiguities(G):
    """Bridge every graph component beyond the largest to the largest with     a plain edge -- same fix as prepare_state_data.py's identically-named     function (which this mirrors almost verbatim) and graph.rs's Rust     version, for the same underlying bug: ca.json has 9 small disconnected     components (11 nodes total, real offshore islands/harbor slivers) never     adjacency-connected to the mainland."""
    components = list(nx.connected_components(G))
    if len(components) <= 1:
        return
    components.sort(key=len, reverse=True)
    anchor = next(iter(components[0]))
    for comp in components[1:]:
        G.add_edge(anchor, next(iter(comp)))
    print(f"  [load_gc_graph] bridged {len(components) - 1} disconnected "
          f"component(s) ({sum(len(c) for c in components[1:])} nodes total)")


def load_gc_graph(state: str) -> Graph:
    cfg = STATE_CFG[state]
    json_path = cfg["json_abs_path"]

    with open(json_path) as f:
        data = json.load(f)

    nodes = data["nodes"]
    G_nx = nx.Graph()
    for i, node in enumerate(nodes):
        G_nx.add_node(i, **{k: _sanitize_numeric(v) for k, v in node.items() if k != "id"})

    if cfg["fmt"] == "links":
        for link in data["links"]:
            s, t = link["source"], link["target"]
            if s != t:
                G_nx.add_edge(s, t)
    elif cfg["fmt"] == "adjacency_idkeyed":
        # RDH "Processed Precincts" shape (GA/SC) -- node/neighbor `id`s are
        # precinct-name strings, not array-position integers, so resolve
        # through a string->index map first. Same idea as
        # prepare_state_data.py's `_build_graph_adjacency_idkeyed`.
        id_to_index = {n["id"]: i for i, n in enumerate(nodes)}
        for i, nbr_list in enumerate(data["adjacency"]):
            for nbr in nbr_list:
                j = id_to_index[nbr["id"]]
                if i < j:
                    G_nx.add_edge(i, j)
    else:
        for i, nbr_list in enumerate(data["adjacency"]):
            for nbr in nbr_list:
                j = nbr["id"]
                if i < j:
                    G_nx.add_edge(i, j)

    _fixup_discontiguities(G_nx)
    return Graph.from_networkx(G_nx)


# ---------------------------------------------------------------------------
# Single short-burst run
# ---------------------------------------------------------------------------

def count_seats(
    partition: Partition, party: str, d_col: str, r_col: str, threshold: float
) -> int:
    """Number of districts where party's two-party vote share exceeds
    threshold (e.g. threshold=0.5 for a bare majority, 0.55 for a safe seat).
    """
    party_col = r_col if party == "R" else d_col
    return sum(
        1 for d in partition.parts
        if partition[party_col][d] / (partition[r_col][d] + partition[d_col][d])
        > threshold
    )


def run_one_burst(
    graph: Graph,
    n_districts: int,
    pop_tol: float,
    d_col: str,
    r_col: str,
    party: str,
    n_steps: int,
    burst_size: int,
    pop_col: str = POPCOL,
    trace: list | None = None,
    trace_every: int = 1,
    progress_every_secs: float | None = None,
    progress_tag: str = "",
) -> tuple[int, int]:
    """Run one short-burst chain; return (safe_seats, majority_seats) for     the best plan found, optimizing for safe_seats (>SAFE_THRESHOLD)."""
    totpop = sum(attrs[pop_col] for _, attrs in graph.nodes(data=True))

    chain_updaters = {
        "population": updaters.Tally(pop_col, alias="population"),
        d_col: updaters.Tally(d_col),
        r_col: updaters.Tally(r_col),
    }

    def score(partition):
        return count_seats(partition, party, d_col, r_col, SAFE_THRESHOLD)

    initial_partition = None
    t_init_start = time.time()
    t_init_last_progress = t_init_start
    for _attempt in range(100):
        if progress_every_secs is not None:
            t_now = time.time()
            if t_now - t_init_last_progress >= progress_every_secs:
                print(
                    f"{progress_tag} still building initial partition "
                    f"(attempt {_attempt+1}/100, {t_now - t_init_start:.0f}s elapsed)...",
                    flush=True,
                )
                t_init_last_progress = t_now
        try:
            initial_partition = Partition.from_random_assignment(
                graph=graph,
                n_parts=n_districts,
                epsilon=pop_tol,
                pop_col=pop_col,
                method=tree.recursive_seed_part,
                updaters=chain_updaters,
            )
            break
        except Exception:
            pass
    if progress_every_secs is not None and initial_partition is not None:
        print(
            f"{progress_tag} initial partition built in {time.time() - t_init_start:.1f}s "
            f"({_attempt+1} attempt(s))",
            flush=True,
        )
    if initial_partition is None:
        raise RuntimeError("Could not generate a balanced starting partition after 100 attempts")

    proposal = partial(
        proposals.recom,
        pop_col=pop_col,
        pop_target=totpop / n_districts,
        epsilon=pop_tol,
        node_repeats=1,
    )
    cnstrs = constraints.within_percent_of_ideal_population(initial_partition, pop_tol)
    optimizer = SingleMetricOptimizer(
        proposal=proposal,
        constraints=cnstrs,
        initial_state=initial_partition,
        optimization_metric=score,
        maximize=True,
    )

    n_bursts = n_steps // burst_size
    t_start = time.time()
    t_last_progress = t_start
    for i, _ in enumerate(optimizer.short_bursts(burst_size, n_bursts, with_progress_bar=False)):
        if trace is not None and i % trace_every == 0:
            trace.append((i, optimizer.best_score))
        if progress_every_secs is not None:
            now = time.time()
            if now - t_last_progress >= progress_every_secs:
                elapsed = now - t_start
                steps_per_sec = (i + 1) / elapsed if elapsed > 0 else 0.0
                print(
                    f"{progress_tag} step {i+1}/{n_steps} "
                    f"best_score={optimizer.best_score} "
                    f"elapsed={elapsed:.0f}s steps/sec={steps_per_sec:.2f}",
                    flush=True,
                )
                t_last_progress = now

    best = optimizer.best_part
    return (
        count_seats(best, party, d_col, r_col, SAFE_THRESHOLD),
        count_seats(best, party, d_col, r_col, MAJ_THRESHOLD),
    )


# ---------------------------------------------------------------------------
# Per-process worker: runs all experiments once, writes one CSV
# ---------------------------------------------------------------------------

ROW_FIELDS = [
    "run_id", "experiment", "state", "party", "n_districts",
    "n_steps", "burst_size", "wall_time_s", "safe_seats", "maj_seats",
]


def run_worker(
    run_id: int,
    n_steps: int,
    burst_size: int,
    timestamp: str,
) -> list[dict]:
    # Each worker process loads its own graphs — avoids pickling large objects
    graphs: dict[str, Graph] = {}
    for exp in EXPERIMENTS:
        state = exp["state"]
        if state not in graphs:
            graphs[state] = load_gc_graph(state)

    rows = []
    for exp in EXPERIMENTS:
        label = exp["label"]
        t_start = time.perf_counter()
        safe_seats, maj_seats = run_one_burst(
            graphs[exp["state"]],
            n_districts=exp["n_districts"],
            pop_tol=exp["pop_tol"],
            d_col=exp["d_col"],
            r_col=exp["r_col"],
            party=exp["party"],
            n_steps=n_steps,
            burst_size=burst_size,
            pop_col=exp.get("pop_col", POPCOL),
        )
        elapsed = time.perf_counter() - t_start

        print(
            f"  [run {run_id + 1:>2}] {label:<18} "
            f"{safe_seats} safe seats (>{SAFE_THRESHOLD}), {maj_seats} seats (>{MAJ_THRESHOLD})"
            f"  ({elapsed:.1f}s)",
            flush=True,
        )

        rows.append({
            "run_id": run_id,
            "experiment": label,
            "state": exp["state"],
            "party": exp["party"],
            "n_districts": exp["n_districts"],
            "n_steps": n_steps,
            "burst_size": burst_size,
            "wall_time_s": round(elapsed, 2),
            "safe_seats": safe_seats,
            "maj_seats": maj_seats,
        })

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", f"burst_run{run_id:02d}_{timestamp}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  [run {run_id + 1:>2}] Saved {out_path}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Short-burst benchmark — all SHP states (parallelized)"
    )
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--burst", type=int, default=10)
    parser.add_argument("--runs",  type=int, default=10)
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(
        f"Short-burst benchmark — {args.runs} parallel runs × {args.steps} steps"
        f" (burst={args.burst}) — {timestamp}"
    )
    print("=" * 60)

    print(f"\nLaunching {args.runs} worker processes ...\n")
    t_wall = time.perf_counter()
    all_rows: list[dict] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.runs) as pool:
        futures = {
            pool.submit(run_worker, run_id, args.steps, args.burst, timestamp): run_id
            for run_id in range(args.runs)
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                all_rows.extend(future.result())
            except Exception as exc:
                run_id = futures[future]
                print(f"  [run {run_id + 1}] ERROR: {exc}", flush=True)

    total_elapsed = time.perf_counter() - t_wall

    # Aggregate per-experiment stats
    safe_seats_by_exp: dict[str, list[int]] = defaultdict(list)
    maj_seats_by_exp:  dict[str, list[int]] = defaultdict(list)
    time_by_exp:       dict[str, list[float]] = defaultdict(list)
    for row in all_rows:
        safe_seats_by_exp[row["experiment"]].append(row["safe_seats"])
        maj_seats_by_exp[row["experiment"]].append(row["maj_seats"])
        time_by_exp[row["experiment"]].append(row["wall_time_s"])

    summary_rows = []
    for exp in EXPERIMENTS:
        label = exp["label"]
        safe_counts = safe_seats_by_exp[label]
        maj_counts = maj_seats_by_exp[label]
        if not safe_counts:
            continue
        summary_rows.append({
            "experiment": label,
            "state": exp["state"],
            "party": exp["party"],
            "n_districts": exp["n_districts"],
            "n_steps": args.steps,
            "burst_size": args.burst,
            "n_runs": len(safe_counts),
            "wall_time_s": round(sum(time_by_exp[label]), 2),
            "safe_max_seats": max(safe_counts),
            "safe_min_seats": min(safe_counts),
            "safe_mean_seats": round(sum(safe_counts) / len(safe_counts), 3),
            "safe_per_run_seats": " ".join(str(s) for s in safe_counts),
            "maj_max_seats": max(maj_counts),
            "maj_min_seats": min(maj_counts),
            "maj_mean_seats": round(sum(maj_counts) / len(maj_counts), 3),
            "maj_per_run_seats": " ".join(str(s) for s in maj_counts),
        })

    summary_fields = [
        "experiment", "state", "party", "n_districts",
        "n_steps", "burst_size", "n_runs", "wall_time_s",
        "safe_max_seats", "safe_min_seats", "safe_mean_seats", "safe_per_run_seats",
        "maj_max_seats", "maj_min_seats", "maj_mean_seats", "maj_per_run_seats",
    ]
    os.makedirs("results", exist_ok=True)
    summary_path = os.path.join("results", f"burst_benchmark_{timestamp}.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n" + "=" * 60)
    print(f"Summary  (total wall time: {total_elapsed:.1f}s)")
    print(f"Safe seats (>{SAFE_THRESHOLD}) vs. seats in general (>{MAJ_THRESHOLD})")
    print("=" * 60)
    print(
        f"{'Experiment':<18} {'Time(s)':>8}"
        f" {'SafeMax':>7} {'SafeMin':>7} {'SafeMean':>8}"
        f" {'MajMax':>7} {'MajMin':>7} {'MajMean':>8}"
    )
    print("-" * 72)
    for r in summary_rows:
        print(
            f"{r['experiment']:<18} {r['wall_time_s']:>8.1f}"
            f" {r['safe_max_seats']:>7} {r['safe_min_seats']:>7} {r['safe_mean_seats']:>8.2f}"
            f" {r['maj_max_seats']:>7} {r['maj_min_seats']:>7} {r['maj_mean_seats']:>8.2f}"
        )
    print(f"\nPer-run CSVs : results/burst_run*_{timestamp}.csv")
    print(f"Summary CSV  : {summary_path}")


if __name__ == "__main__":
    main()
