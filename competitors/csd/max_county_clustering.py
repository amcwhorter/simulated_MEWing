#!/usr/bin/env python3
"""
Maximum county clustering (Shahmizad & Buchanan, "Political districting to
minimize county splits", model (1)). Solved exactly with Gurobi, on the
*county-level* graph only (tens to a couple hundred nodes) -- this is the
cheap "Sketch"-enabling step; MEW then handles Detail (see splits_cluster.rs
in the Rust side, not yet built).

For every pair of counties i, j, x[i,j] = 1 if county i is assigned to the
cluster rooted at county j (x[j,j] = 1 iff j roots a cluster). y[j] = number
of districts assigned to the cluster rooted at j. Maximize the number of
clusters (= number of active roots). Symmetry-broken by only allowing a
county to root a cluster containing counties with a *larger* index than
itself (the "asymmetric representatives" trick from the paper) -- so we
only create x[i,j] variables for j <= i.

Contiguity (each cluster's counties must induce a connected subgraph of the
county adjacency graph) is enforced via lazy connectivity cuts in a Gurobi
callback (MIPSOL), not the paper's flow-based (Shirabe 2005/2009) formulation
-- both encode the same feasible region; lazy cuts are simpler to implement
correctly and, at county-graph scale (<= ~160 nodes), fast enough.

Usage: python3 max_county_clustering.py <STATE> [--epsilon 0.005] [--time-limit 3600]
Reads data/<STATE>/... (same source files as the Rust states.rs config),
writes scripts/clustering_<STATE>.json with the resulting cluster assignment.
"""
import argparse
import json
import re
import sys
from collections import defaultdict, deque

import gurobipy as gp
from gurobipy import GRB

STATE_CONFIG = {
    "SC": dict(path="data/SC/SC_Processed_Precincts.json", shape="adjacency_idkeyed",
               pop_col="population", county_col="COUNTYFP", k=7),
    "GA": dict(path="data/GA/GA_Processed_Precincts.json", shape="adjacency_idkeyed",
               pop_col="population", county_col="COUNTYFP", k=14),
    "CO": dict(path="data/CO/co.json", shape="adjacency",
               pop_col="TOTPOP", county_col="COUNTYFP20", k=8),
    "IL": dict(path="data/IL/il.json", shape="adjacency",
               pop_col="TOTPOP", county_col="COUNTYFP20", k=17),
    "CA": dict(path="data/CA/ca.json", shape="adjacency",
               pop_col="TOTPOP", county_col="FIPS_CODE", k=52),
    "TX": dict(path="data/TX/tx.json", shape="adjacency",
               pop_col="TOTPOP", county_col="CNTY18", k=38),
}


def load_county_graph(cfg):
    with open(cfg["path"]) as f:
        text = f.read()
    text = re.sub(r"\bNaN\b", "null", text)
    data = json.loads(text)
    nodes = data["nodes"]

    def county_of(nd):
        v = nd.get(cfg["county_col"])
        if v is None:
            return None
        if isinstance(v, str):
            v = v.strip()
        return str(v)

    pop_by_county = defaultdict(float)
    for nd in nodes:
        c = county_of(nd)
        p = nd.get(cfg["pop_col"]) or 0.0
        pop_by_county[c] += p

    county_adj = defaultdict(set)
    if cfg["shape"] == "links":
        for link in data["links"]:
            u, v = link["source"], link["target"]
            cu, cv = county_of(nodes[u]), county_of(nodes[v])
            if cu != cv:
                county_adj[cu].add(cv)
                county_adj[cv].add(cu)
    elif cfg["shape"] == "adjacency_idkeyed":
        # RDH "Processed Precincts" style: node/neighbor ids are precinct-name
        # strings (e.g. "0011B"), not dense array indices -- build an id ->
        # index map first, same approach as the Rust load_id_keyed_adjacency_json
        # loader and gerrypy_daniel's _build_graph_adjacency_idkeyed.
        id_to_idx = {str(nd["id"]): i for i, nd in enumerate(nodes)}
        for i, entries in enumerate(data["adjacency"]):
            cu = county_of(nodes[i])
            for e in entries:
                nid = e.get("id")
                if nid is None or str(nid) not in id_to_idx:
                    continue
                cv = county_of(nodes[id_to_idx[str(nid)]])
                if cu != cv:
                    county_adj[cu].add(cv)
                    county_adj[cv].add(cu)
    else:
        for i, entries in enumerate(data["adjacency"]):
            cu = county_of(nodes[i])
            for e in entries:
                j = e.get("id")
                if j is None:
                    continue
                cv = county_of(nodes[j])
                if cu != cv:
                    county_adj[cu].add(cv)
                    county_adj[cv].add(cu)

    counties = sorted(pop_by_county.keys())
    return counties, pop_by_county, county_adj


def connected_components(members, adj):
    """Connected components of the subgraph induced by `members` (a set)."""
    unseen = set(members)
    comps = []
    while unseen:
        start = next(iter(unseen))
        comp = set()
        q = deque([start])
        unseen.discard(start)
        while q:
            u = q.popleft()
            comp.add(u)
            for w in adj[u]:
                if w in unseen:
                    unseen.discard(w)
                    q.append(w)
        comps.append(comp)
    return comps


def boundary(comp, adj):
    """Neighbors of `comp` (in the full county graph) not in `comp`."""
    b = set()
    for u in comp:
        for w in adj[u]:
            if w not in comp:
                b.add(w)
    return b


def solve(state, epsilon, time_limit):
    cfg = STATE_CONFIG[state]
    counties, pop, adj = load_county_graph(cfg)
    n = len(counties)
    idx = {c: i for i, c in enumerate(counties)}
    k = cfg["k"]
    total_pop = sum(pop.values())
    target = total_pop / k
    L, U = (1 - epsilon) * target, (1 + epsilon) * target
    print(f"{state}: {n} counties, k={k}, total_pop={total_pop:.0f}, "
          f"per-district target={target:.0f}, L={L:.0f}, U={U:.0f}")

    # county-adjacency graph in index space (needed for both the callback
    # and the MIP start below)
    adj_idx = defaultdict(set)
    for c, neighbors in adj.items():
        for c2 in neighbors:
            adj_idx[idx[c]].add(idx[c2])

    m = gp.Model(f"max_county_clustering_{state}")
    m.Params.LazyConstraints = 1
    # LazyConstraints=1 disables most of Gurobi's default feasibility
    # heuristics (they'd need to respect not-yet-generated lazy cuts), so
    # without an explicit MIP start, pure B&B can run for a very long time
    # without ever landing on ANY feasible integer point -- confirmed on
    # SC: ~1hr wall clock, 3.8M nodes, zero incumbents, even though trivial
    # feasible solutions exist (verified separately: fixing all counties to
    # one cluster solves instantly when unconstrained by search). MIPFocus=1
    # additionally biases the search toward finding good incumbents early
    # over proving the bound tight.
    m.Params.MIPFocus = 1
    if time_limit:
        m.Params.TimeLimit = time_limit

    # x[i,j] only for j <= i (index order) -- asymmetric-representative
    # symmetry breaking: only the earliest-indexed county in a cluster can
    # root it.
    x = {}
    for i in range(n):
        for j in range(i + 1):
            x[i, j] = m.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}")
    y = {j: m.addVar(vtype=GRB.INTEGER, lb=0, ub=k, name=f"y_{j}") for j in range(n)}

    m.setObjective(gp.quicksum(x[j, j] for j in range(n)), GRB.MAXIMIZE)

    # (1b) each county assigned to exactly one cluster
    for i in range(n):
        m.addConstr(gp.quicksum(x[i, j] for j in range(i + 1)) == 1, name=f"assign_{i}")

    # (1c) cluster sizes sum to k
    m.addConstr(gp.quicksum(y[j] for j in range(n)) == k, name="size_sum")

    # (1e) population balance
    for j in range(n):
        pop_j = gp.quicksum(pop[counties[i]] * x[i, j] for i in range(j, n) if (i, j) in x)
        m.addConstr(pop_j >= L * y[j], name=f"popL_{j}")
        m.addConstr(pop_j <= U * y[j], name=f"popU_{j}")

    # (1f) coupling: can't assign to a non-root
    for i in range(n):
        for j in range(i + 1):
            m.addConstr(x[i, j] <= x[j, j], name=f"couple_{i}_{j}")

    # y[j] == 0 when j doesn't root a cluster (tightens the LP relaxation;
    # implied by (1e)+(1f) but not enforced there directly since y is a free
    # nonneg integer otherwise)
    for j in range(n):
        m.addConstr(y[j] <= k * x[j, j], name=f"yzero_{j}")

    # MIP start: the trivial "everything in one cluster" solution, feasible
    # whenever the full county graph is connected (true for SC/GA/CO). Root
    # must be county index 0 -- the only j for which x[i,j] exists for
    # every i, given the j <= i symmetry-breaking above.
    full_comps = connected_components(set(range(n)), adj_idx)
    if len(full_comps) == 1:
        for i in range(n):
            x[i, 0].Start = 1.0
        for j in range(1, n):
            x[j, j].Start = 0.0
        y[0].Start = float(k)
        for j in range(1, n):
            y[j].Start = 0.0
        print("MIP start: trivial single-cluster solution (q=1)")
    else:
        print(f"WARNING: county graph has {len(full_comps)} components -- no trivial MIP start available")

    def callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return
        xv = model.cbGetSolution(x)
        for j in range(n):
            if xv[j, j] < 0.5:
                continue
            members = {i for i in range(j, n) if (i, j) in x and xv[i, j] > 0.5}
            comps = connected_components(members, adj_idx)
            if len(comps) <= 1:
                continue
            for comp in comps:
                if j in comp:
                    continue
                b = boundary(comp, adj_idx)
                lhs = gp.quicksum(x[v, j] for v in comp)
                rhs = (len(comp) - 1) + gp.quicksum(x[u, j] for u in b if (u, j) in x)
                model.cbLazy(lhs <= rhs)

    m.optimize(callback)

    if m.SolCount == 0:
        print("No feasible solution found.")
        sys.exit(1)

    q = round(m.ObjVal)
    print(f"{state}: max clusters q={q}, split lower bound = k-q = {k - q}")

    clusters = []
    for j in range(n):
        if x[j, j].X > 0.5:
            members = [counties[i] for i in range(j, n) if (i, j) in x and x[i, j].X > 0.5]
            clusters.append({"root": counties[j], "k_j": round(y[j].X), "counties": members,
                              "population": sum(pop[c] for c in members)})

    out = {"state": state, "k": k, "epsilon": epsilon, "n_counties": n,
           "max_clusters": q, "split_lower_bound": k - q, "clusters": clusters}
    out_path = f"scripts/clustering_{state}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("state", choices=list(STATE_CONFIG.keys()))
    ap.add_argument("--epsilon", type=float, default=0.005)
    ap.add_argument("--time-limit", type=float, default=3600)
    args = ap.parse_args()
    solve(args.state, args.epsilon, args.time_limit)
