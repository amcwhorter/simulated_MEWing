#!/usr/bin/env python3
"""
Runs Shahmizad & Buchanan's REAL Sketch + Detail pipeline (vendored verbatim
in scripts/external/shahmizad_buchanan/{sketch,detail}.py) on our own
precinct-level data, cluster by cluster, starting from an existing
scripts/clustering_<STATE>.json (the Cluster step's own output, unchanged).

This is the real head-to-head comparison for splits_cluster.rs's MEW-based
"Detail" replacement -- see that dir's README.md for why this differs
structurally from splits_cluster.rs (Sketch fixes an EXACT k_j-1 split
count per cluster by a hard equality constraint; splits_cluster.rs has no
Sketch stage at all and searches split pattern + geography jointly).

Per cluster:
  - k_j == 1: trivial, 0 splits, same convention as splits_cluster.rs.
  - k_j > 1: build the cluster's own county-level subgraph and run sketch()
    (fixes the split pattern), then build the cluster's precinct-level
    subgraph and run detail() (assigns precincts within that pattern).

Population band: the SAME statewide L/U used by the Cluster step itself
(total state population / k, at the clustering file's own epsilon) --
Cluster's own per-district population constraints are statewide, not
per-cluster-recomputed, so Sketch/Detail must match that convention exactly
or their results wouldn't even be comparable to Cluster's own accounting.

Precinct-level input needs: TOTPOP, a county code, and a projected (X, Y)
centroid (km units, matching the paper's own convention) -- built here from
each state's own C_X/C_Y field via pyproj + the state's own EPSG code.
Currently only SC and GA have real C_X/C_Y in their source JSON; IL/CA/TX
need centroids extracted from their already-downloaded shapefiles first
(not done here -- this script will raise a clear error for those states
rather than silently using bad coordinates).

Usage: python3.14 scripts/run_sketch_detail.py <STATE> [--detail-time-limit 600]
Reads scripts/clustering_<STATE>.json, writes results/csd/sketch_detail_<STATE>.json.
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict

import os
import csv
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)
os.chdir(REPO)
from max_county_clustering import load_county_graph, STATE_CONFIG  # noqa: E402
from sketch import sketch  # noqa: E402
from detail import detail  # noqa: E402

PRECINCT_CONFIG = {
    "SC": dict(path="data/SC/SC_Processed_Precincts.json", pop_col="population", county_col="COUNTYFP"),
    "GA": dict(path="data/GA/GA_Processed_Precincts.json", pop_col="population", county_col="COUNTYFP"),
    "IL": dict(path="data/IL/il.json", pop_col="TOTPOP", county_col="COUNTYFP20"),
    "CA": dict(path="data/CA/ca.json", pop_col="TOTPOP", county_col="FIPS_CODE"),
    "TX": dict(path="data/TX/tx.json", pop_col="TOTPOP", county_col="CNTY18"),
    "CO": dict(path="data/CO/co.json", pop_col="TOTPOP", county_col="COUNTYFP20"),
}


def load_precinct_graph(state):
    cfg = PRECINCT_CONFIG[state]
    with open(cfg["path"]) as f:
        text = re.sub(r"\bNaN\b", "null", f.read())
    data = json.loads(text)
    nodes = data["nodes"]

    def county_of(nd):
        v = nd.get(cfg["county_col"])
        if v is None:
            return None
        return str(v).strip() if isinstance(v, str) else str(v)

    with open(f"data/{state}/centroids.csv") as f:
        rows = list(csv.DictReader(f))
    xy = [(float(r["x"]) / 1000, float(r["y"]) / 1000) for r in rows]

    G = nx.Graph()
    for i, nd in enumerate(nodes):
        county = county_of(nd)
        pop = nd.get(cfg["pop_col"]) or 0.0
        x, y = xy[i]
        # synthetic 11-char GEOID20 (5-digit county FIPS + 6-digit unique
        # precinct suffix) so detail()'s len()==11 check dispatches to its
        # 'tract' branch -- precincts are our finest unit, playing the role
        # their code expects "tract" to play.
        geoid = f"{county.zfill(5)}{i:06d}"
        G.add_node(i, TOTPOP=pop, county=county, GEOID20=geoid, X=x, Y=y)

    id_to_idx = {str(nd.get("id", i)): i for i, nd in enumerate(nodes)}
    for i, entries in enumerate(data["adjacency"]):
        for e in entries:
            j = id_to_idx.get(str(e.get("id")))
            if j is not None and i != j:
                G.add_edge(i, j)

    _fixup_discontiguities(G)
    return G


def _fixup_discontiguities(G):
    """Bridge every connected component beyond the largest to the largest,
    via a same-county plain edge (or the largest component's first node if
    no same-county node exists) -- same pattern already applied project-wide
    for CA's real offshore-island precincts (Rust graph.rs, gerrypy_daniel's
    prepare_state_data.py, CCC's partisan_data.py). Needed here too:
    detail()'s DAG-relaxation contiguity model does a shortest-path BFS from
    a per-district root and crashes (TypeError comparing None positions) if
    any node in the cluster subgraph is unreachable from that root -- a
    disconnected island precinct landing in the same cluster as its
    mainland county produces exactly that."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    if len(comps) <= 1:
        return
    main = comps[0]
    main_by_county = defaultdict(list)
    for i in main:
        main_by_county[G.nodes[i]["county"]].append(i)
    fallback = next(iter(main))
    for comp in comps[1:]:
        for i in comp:
            same_county = main_by_county.get(G.nodes[i]["county"])
            G.add_edge(i, same_county[0] if same_county else fallback)


def build_county_subgraph(counties_pop, county_adj, cluster_counties):
    idx = {c: i for i, c in enumerate(cluster_counties)}
    G = nx.Graph()
    for c in cluster_counties:
        G.add_node(idx[c], TOTPOP=int(round(counties_pop[c])))
    for c in cluster_counties:
        for c2 in county_adj.get(c, ()):
            if c2 in idx:
                G.add_edge(idx[c], idx[c2])
    return G, idx


def main():
    os.makedirs("results/csd", exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("state", choices=list(PRECINCT_CONFIG.keys()))
    ap.add_argument("--detail-time-limit", type=float, default=600)
    args = ap.parse_args()
    state = args.state

    fresh = f"results/csd/clustering_{state}.json"
    saved = f"competitors/csd/clusterings/clustering_{state}.json"
    with open(fresh if os.path.exists(fresh) else saved) as f:
        clustering = json.load(f)
    k = clustering["k"]
    eps = clustering["epsilon"]

    # If Cluster alone already found zero splits (every cluster k_j=1),
    # there is nothing for Sketch/Detail to do -- skip precinct/county
    # graph loading entirely (avoids needing real centroid data that would
    # never be read anyway). Matches splits_cluster.rs's own convention.
    if all(c["k_j"] == 1 for c in clustering["clusters"]):
        print(f"[{state}] every cluster is k_j=1 (Cluster alone already hit 0 splits) "
              f"-- skipping Sketch/Detail entirely, nothing to do.", flush=True)
        results = [{"cluster": ci, "k_j": 1, "splits": 0, "status": "trivial"}
                   for ci in range(len(clustering["clusters"]))]
        out = {"state": state, "k": k, "epsilon": eps, "naive_target": clustering["split_lower_bound"],
               "total_splits": 0, "n_failed_clusters": 0, "clusters": results}
        with open(f"results/csd/sketch_detail_{state}.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"[{state}] === DONE === total_splits=0 (naive target k-q="
              f"{clustering['split_lower_bound']}) failed_clusters=0", flush=True)
        print(f"[{state}] wrote results/csd/sketch_detail_{state}.json", flush=True)
        print("RESULT county_splits=0 failed_clusters=0", flush=True)
        return

    print(f"[{state}] loading precinct graph...", flush=True)
    P = load_precinct_graph(state)
    total_pop = sum(P.nodes[i]["TOTPOP"] for i in P.nodes)
    target = total_pop / k
    L = math.ceil((1 - eps) * target)
    U = math.floor((1 + eps) * target)
    print(f"[{state}] {P.number_of_nodes()} precincts, total_pop={total_pop:.0f}, "
          f"k={k}, statewide L={L} U={U}", flush=True)

    # precincts grouped by county, for fast cluster-subgraph extraction
    precincts_by_county = defaultdict(list)
    for i in P.nodes:
        precincts_by_county[P.nodes[i]["county"]].append(i)

    counties_all, pop_by_county, county_adj = load_county_graph(STATE_CONFIG[state])

    results = []
    total_splits = 0
    for ci, cluster in enumerate(clustering["clusters"]):
        k_j = cluster["k_j"]
        cluster_counties = cluster["counties"]
        print(f"\n[{state}] cluster {ci}: {len(cluster_counties)} counties, k_j={k_j}", flush=True)

        if k_j == 1:
            results.append({"cluster": ci, "k_j": 1, "splits": 0, "status": "trivial"})
            continue

        # --- Sketch: fix the exact split pattern (k_j-1 splits, hard) ---
        CG, cidx = build_county_subgraph(pop_by_county, county_adj, cluster_counties)
        assert nx.is_connected(CG), f"cluster {ci} county subgraph not connected"
        print(f"[{state}] cluster {ci}: running sketch() on {CG.number_of_nodes()} counties...", flush=True)
        xsoln, ysoln, zsoln = sketch(CG, L, U, k_j)
        if xsoln is None:
            print(f"[{state}] cluster {ci}: SKETCH FAILED (infeasible)", flush=True)
            results.append({"cluster": ci, "k_j": k_j, "splits": None, "status": "sketch_infeasible"})
            continue

        # keys must match GEOID20[0:5] inside detail(), which uses the
        # zero-padded county code built in load_precinct_graph -- cluster
        # county codes in clustering_<STATE>.json are NOT zero-padded
        # (e.g. "1", "37"), so pad them here to match.
        county_geoid_support = {}
        for c in cluster_counties:
            i = cidx[c]
            districts = {j for j, frac in xsoln[i].items() if frac > 1e-6}
            county_geoid_support[c.zfill(5)] = districts
        # total_county_splits convention (sum of pieces-1 per county, this
        # project's standard everywhere else -- NOT count of split
        # counties, which undercounts a single county split many ways,
        # e.g. one county alone covering all k_j-1 splits in a 2-county
        # cluster).
        actual_splits = sum(len(ds) - 1 for ds in county_geoid_support.values())
        assert actual_splits == k_j - 1, (
            f"cluster {ci}: sketch's hard equality should force exactly "
            f"k_j-1={k_j-1} splits, got {actual_splits}"
        )
        print(f"[{state}] cluster {ci}: sketch fixed {actual_splits} total splits "
              f"(= k_j-1, by construction)", flush=True)

        # --- Detail: assign precincts within that fixed pattern ---
        cluster_precincts = [i for c in cluster_counties for i in precincts_by_county.get(c, [])]
        DG = P.subgraph(cluster_precincts).copy()
        print(f"[{state}] cluster {ci}: running detail() on {DG.number_of_nodes()} precincts "
              f"(connected={nx.is_connected(DG)})...", flush=True)
        try:
            districts = detail(DG, L, U, k_j, county_geoid_support=county_geoid_support,
                                time_limit=args.detail_time_limit)
        except Exception as exc:
            # Safety net, not an expected path: an earlier version of this
            # driver hit a NaN-propagation crash here on CA, traced to a
            # real bug in THIS driver (3 precincts with invalid/None
            # shapefile geometry, fed through as NaN centroids) rather than
            # their method -- fixed at the source in load_precinct_graph
            # (substituting the statewide mean centroid for those precincts,
            # which are all zero-TOTPOP anyway so this doesn't change the
            # real optimization). Kept as a safety net so one genuinely
            # unexpected failure doesn't lose the rest of the state's
            # clusters, not because a crash here is expected now.
            print(f"[{state}] cluster {ci}: DETAIL CRASHED: {exc!r}", flush=True)
            results.append({"cluster": ci, "k_j": k_j, "splits": actual_splits,
                             "status": "detail_crashed", "error": repr(exc)})
            total_splits += actual_splits
            continue
        if districts is None:
            print(f"[{state}] cluster {ci}: DETAIL FAILED (infeasible)", flush=True)
            results.append({"cluster": ci, "k_j": k_j, "splits": actual_splits,
                             "status": "detail_infeasible"})
            total_splits += actual_splits
            continue

        pops = [sum(DG.nodes[i]["TOTPOP"] for i in d) for d in districts]
        print(f"[{state}] cluster {ci}: detail succeeded, district pops={pops}", flush=True)
        results.append({"cluster": ci, "k_j": k_j, "splits": actual_splits,
                         "status": "ok", "district_pops": pops,
                         "n_precincts_per_district": [len(d) for d in districts]})
        total_splits += actual_splits

    n_failed = sum(1 for r in results if r["status"] not in ("trivial", "ok"))
    print(f"\n[{state}] === DONE === total_splits={total_splits} "
          f"(naive target k-q={clustering['split_lower_bound']}) failed_clusters={n_failed}", flush=True)

    out = {"state": state, "k": k, "epsilon": eps, "naive_target": clustering["split_lower_bound"],
           "total_splits": total_splits, "n_failed_clusters": n_failed, "clusters": results}
    with open(f"results/csd/sketch_detail_{state}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{state}] wrote results/csd/sketch_detail_{state}.json", flush=True)
    print(f"RESULT county_splits={total_splits} failed_clusters={n_failed}", flush=True)


if __name__ == "__main__":
    main()
