#!/usr/bin/env python3
"""
Runs Shahmizad & Buchanan's actual Cluster-step code (vendored in
scripts/external/shahmizad_buchanan/, see that dir's README) against our own
state data, instead of our own from-scratch reimplementation in
max_county_clustering.py (which converges far slower -- their
max_county_clustering_via_hess has flow-based contiguity, the paper's
rounding + cluster-separator valid inequalities, and branch priorities; and
max_cluster_main additionally warm-starts it with a carve+ReCom-style local
search heuristic, which we don't have at all).

Usage: python3 run_max_cluster_main.py <STATE> [--restarts 3] [--max-t 4] [--time-limit 3600]
Writes scripts/clustering_<STATE>.json, same output shape as
max_county_clustering.py, for the Rust MEW "Detail" side to consume later.
"""
import argparse
import json
import sys

import os
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)
os.chdir(REPO)
from max_county_clustering import load_county_graph, STATE_CONFIG  # noqa: E402
from cluster import max_cluster_main  # noqa: E402


def build_nx_graph(cfg):
    counties, pop, adj = load_county_graph(cfg)
    idx = {c: i for i, c in enumerate(counties)}
    G = nx.Graph()
    for i, c in enumerate(counties):
        G.add_node(i, TOTPOP=int(round(pop[c])), county_id=c)
    for c, neighbors in adj.items():
        for c2 in neighbors:
            G.add_edge(idx[c], idx[c2])
    return G, counties


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state", choices=list(STATE_CONFIG.keys()))
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--max-t", type=int, default=4)
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.seed is not None:
        from seeding import seed_everything
        seed_everything(args.seed, args.state)

    cfg = STATE_CONFIG[args.state]
    G, counties = build_nx_graph(cfg)
    k = cfg["k"]
    total_pop = sum(G.nodes[i]["TOTPOP"] for i in G.nodes)
    target = total_pop / k
    import math
    L = math.ceil((1 - args.epsilon) * target)
    U = math.floor((1 + args.epsilon) * target)
    print(f"{args.state}: {G.number_of_nodes()} counties, {G.number_of_edges()} county-adjacency edges, "
          f"k={k}, total_pop={total_pop}, L={L}, U={U}")
    assert nx.is_connected(G), "county graph must be connected for max_cluster_main"

    results = max_cluster_main(G, L, U, k, max_t=args.max_t, restarts=args.restarts, time_limit=args.time_limit)

    q = results["num_clusters"]
    print(f"\n{args.state}: max clusters q={q}, split lower bound = k-q = {k - q}")
    print(f"cluster_UB (cheap combinatorial upper bound) = {results['cluster_UB']}")

    clusters_out = []
    for cluster_idx, members in enumerate(results["clusters"]):
        size = results["sizes"][cluster_idx]
        clusters_out.append({
            "k_j": size,
            "counties": [counties[i] for i in members],
            "population": sum(G.nodes[i]["TOTPOP"] for i in members),
        })

    out = {
        "state": args.state, "k": k, "epsilon": args.epsilon, "n_counties": G.number_of_nodes(),
        "max_clusters": q, "split_lower_bound": k - q, "cluster_UB": results["cluster_UB"],
        "num_cut_edges": results["num_cut_edges"], "clusters": clusters_out,
    }
    os.makedirs("results/csd", exist_ok=True)
    out_path = f"results/csd/clustering_{args.state}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
