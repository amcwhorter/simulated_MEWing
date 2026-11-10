"""See the Comparison methods section of README.md."""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from functools import partial

warnings_module = __import__("warnings")
warnings_module.filterwarnings("ignore")

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import networkx as nx
from gerrychain import Graph, Partition, proposals, updaters, constraints, tree
from gerrychain.optimization import SingleMetricOptimizer

from experiments.seeding import seed_everything
from experiments.prepare_state_data import STATE_CFG as PREPARE_STATE_CFG
from experiments.run_all_burst_parallel import (
    EXPERIMENTS, POPCOL as DEFAULT_POPCOL, _sanitize_numeric, _fixup_discontiguities,
)

DEGENERATE_PENALTY = 1e6
_EXP_BY_STATE = {e["state"]: e for e in EXPERIMENTS}


def load_gc_graph_with_geometry(state: str) -> Graph:
    """Same shape as run_all_burst_parallel.load_gc_graph, but also copies
    `shared_perim` from each adjacency entry onto the corresponding graph
    edge -- needed for live Polsby-Popper scoring, not needed (and not
    done) by the partisan/cut-edge pipelines."""
    cfg = PREPARE_STATE_CFG[state]
    json_path = cfg["json_abs_path"]

    with open(json_path) as f:
        data = json.load(f)

    nodes = data["nodes"]
    G_nx = nx.Graph()
    for i, node in enumerate(nodes):
        G_nx.add_node(i, **{k: _sanitize_numeric(v) for k, v in node.items() if k != "id"})

    if cfg["fmt"] == "adjacency_idkeyed":
        id_to_index = {n["id"]: i for i, n in enumerate(nodes)}
        for i, nbr_list in enumerate(data["adjacency"]):
            for nbr in nbr_list:
                j = id_to_index[nbr["id"]]
                if i < j:
                    G_nx.add_edge(i, j, shared_perim=_sanitize_numeric(nbr.get("shared_perim", 0.0)))
    elif cfg["fmt"] == "adjacency":
        for i, nbr_list in enumerate(data["adjacency"]):
            for nbr in nbr_list:
                j = nbr["id"]
                if i < j:
                    G_nx.add_edge(i, j, shared_perim=_sanitize_numeric(nbr.get("shared_perim", 0.0)))
    else:
        raise ValueError(f"burst_compactness.py only supports 'adjacency'/'adjacency_idkeyed' fmt "
                          f"(real unstripped sources with shared_perim) -- state {state} has "
                          f"fmt={cfg['fmt']!r}, likely a stripped/links source with no real perimeter data.")

    _fixup_discontiguities(G_nx)
    return Graph.from_networkx(G_nx)


def compactness_updaters(area_col="area"):
    def district_area(partition):
        area = defaultdict(float)
        for node, part in partition.assignment.items():
            area[part] += partition.graph.nodes[node][area_col]
        return dict(area)

    def district_perim(partition):
        perim = defaultdict(float)
        for node, part in partition.assignment.items():
            if partition.graph.nodes[node].get("boundary_node", False):
                perim[part] += partition.graph.nodes[node].get("boundary_perim", 0.0)
        for u, v in partition["cut_edges"]:
            w = partition.graph.edges[u, v].get("shared_perim", 0.0)
            perim[partition.assignment[u]] += w
            perim[partition.assignment[v]] += w
        return dict(perim)

    return {"district_area": district_area, "district_perim": district_perim}


def district_polsby_poppers(partition):
    area = partition["district_area"]
    perim = partition["district_perim"]
    pps = []
    for d in area:
        a, p = area[d], perim[d]
        pp = (4 * math.pi * a / (p * p)) if p > 0 else 0.0
        pps.append(pp)
    return pps


def report_all_scores(partition):
    pps = district_polsby_poppers(partition)
    k = len(pps)
    avg_pp = sum(pps) / k
    avg_inv_pp = sum((1.0 / p if p > 0 else DEGENERATE_PENALTY) for p in pps) / k
    schwartzberg = sum((math.sqrt(1.0 / p) if p > 0 else DEGENERATE_PENALTY) for p in pps) / k
    return avg_pp, avg_inv_pp, schwartzberg


def score_fn(partition, score_type):
    avg_pp, avg_inv_pp, schwartzberg = report_all_scores(partition)
    if score_type == "avg_pp":
        return avg_pp
    elif score_type == "avg_inv_pp":
        return -avg_inv_pp
    else:
        return -schwartzberg


def run_one(graph, n_districts, pop_tol, pop_col, score_type, n_steps, burst_size,
            progress_every_secs=None, progress_tag="", trace_path=None, trace_every=50):
    totpop = sum(attrs[pop_col] for _, attrs in graph.nodes(data=True))
    chain_updaters = {
        "population": updaters.Tally(pop_col, alias="population"),
        "cut_edges": updaters.cut_edges,
        **compactness_updaters(),
    }

    initial_partition = None
    t_init_start = time.time()
    t_init_last_progress = t_init_start
    for _attempt in range(100):
        if progress_every_secs is not None:
            now = time.time()
            if now - t_init_last_progress >= progress_every_secs:
                print(f"{progress_tag} still building initial partition "
                      f"(attempt {_attempt+1}/100, {now - t_init_start:.0f}s elapsed)...", flush=True)
                t_init_last_progress = now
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
    if progress_every_secs is not None:
        print(f"{progress_tag} initial partition built in {time.time()-t_init_start:.1f}s", flush=True)

    proposal = partial(proposals.recom, pop_col=pop_col, pop_target=totpop / n_districts,
                        epsilon=pop_tol, node_repeats=1)
    cnstrs = constraints.within_percent_of_ideal_population(initial_partition, pop_tol)
    optimizer = SingleMetricOptimizer(
        proposal=proposal, constraints=cnstrs, initial_state=initial_partition,
        optimization_metric=lambda p: score_fn(p, score_type), maximize=True,
    )

    n_bursts = n_steps // burst_size
    t_start = time.time()
    t_last_progress = t_start
    best_part = initial_partition
    trace_f = open(trace_path, "w") if trace_path else None
    if trace_f:
        trace_f.write("step,best_score\n")
    for i, part in enumerate(optimizer.short_bursts(burst_size, n_bursts, with_progress_bar=False)):
        if optimizer.best_part is not None:
            best_part = optimizer.best_part
        if trace_f is not None and i % trace_every == 0:
            trace_f.write(f"{i},{optimizer.best_score:.6f}\n")
            trace_f.flush()
        if progress_every_secs is not None:
            now = time.time()
            if now - t_last_progress >= progress_every_secs:
                elapsed = now - t_start
                print(f"{progress_tag} step {i}/{n_steps} best_score={optimizer.best_score:.6f} "
                      f"elapsed={elapsed:.0f}s steps/sec={i/elapsed:.2f}", flush=True)
                t_last_progress = now
    if trace_f is not None:
        trace_f.write(f"{n_steps},{optimizer.best_score:.6f}\n")
        trace_f.close()

    return best_part


def main():
    p = argparse.ArgumentParser()
    p.add_argument("state")
    p.add_argument("--score-type", choices=["avg_pp", "avg_inv_pp", "schwartzberg"], default="avg_pp")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--burst", type=int, default=5)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--progress-every-secs", type=float, default=15.0)
    p.add_argument("--trace", action="store_true", help="write a (step,best_score) trace CSV per trial, for plateau detection")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    p.add_argument("--run-id", default="01")
    args = p.parse_args()

    cfg = _EXP_BY_STATE[args.state]
    pop_col = cfg.get("pop_col", DEFAULT_POPCOL)
    n_districts = cfg["n_districts"]
    pop_tol = cfg["pop_tol"]

    out_path = args.out or f"burst_compactness_{args.state}_{args.score_type}.jsonl"
    print(f"[{args.state}/{args.score_type}] results -> {out_path}", flush=True)

    for trial in range(1, args.runs + 1):
        if args.seed is not None:
            seed_everything(args.seed, f"{args.state}-{args.run_id}-{trial}")
        tag = f"[{args.state}/{args.score_type} trial={trial}]"
        print(f"{tag} loading graph (with geometry)...", flush=True)
        graph = load_gc_graph_with_geometry(args.state)
        t0 = time.time()
        best_part = run_one(
            graph, n_districts, pop_tol, pop_col, args.score_type, args.steps, args.burst,
            progress_every_secs=args.progress_every_secs, progress_tag=tag,
            trace_path=(f"{out_path}.trial{trial}.trace.csv" if args.trace else None),
        )
        avg_pp, avg_inv_pp, schwartzberg = report_all_scores(best_part)
        elapsed = time.time() - t0
        record = dict(state=args.state, score_type=args.score_type, trial=trial,
                      steps=args.steps, burst=args.burst,
                      avg_pp=avg_pp, avg_inv_pp=avg_inv_pp, schwartzberg=schwartzberg,
                      elapsed=elapsed)
        print(f"RESULT avg_pp={avg_pp:.4f} avg_inv_pp={avg_inv_pp:.4f} schwartzberg={schwartzberg:.4f}", flush=True)
        print(f"{tag} DONE: avg_pp={avg_pp:.4f} avg_inv_pp={avg_inv_pp:.4f} "
              f"schwartzberg={schwartzberg:.4f} elapsed={elapsed:.1f}s", flush=True)
        with open(out_path, "a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
