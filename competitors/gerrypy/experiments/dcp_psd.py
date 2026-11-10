"""
Replication of Palmer, Schneer & DeLuca (Political Analysis 2024) simulation design on our graphs.

URP  (unilateral): short bursts over N-district maps; score = seats won by `party`
                   (win 1, tie 1/2, strict >50% two-party), tie-broken by the party's vote share in the
                   next-closest (losing) district.  Paper: 10 sets, 2000 bursts x 10 maps per burst.
DCP  (nested):     short bursts over 2N-subdistrict maps; each map scored by the *combiner's best
                   response* (here: exact max-weight perfect matching on the subdistrict adjacency graph,
                   a stronger opponent than the paper's inner short burst), the score being the definer's
                   seats under that pairing (+ the same tie-break).  Paper: 20 sets, 100 bursts x 20 maps.
Both: ReCom proposal (the paper used SMC-based shortburst), 1% population deviation, contiguity,
cut-edge compactness bound (2x the starting map's; the paper's "simple compactness constraint" is unspecified).

    python3.14 experiments/dcp_psd.py SC dcp D --sets 20 --out /tmp/psd/SC_dcp_D.json
"""
import argparse, sys, time, json, warnings
from multiprocessing import Pool
warnings.filterwarnings("ignore")
sys.path.append(".")
from functools import partial
import networkx as nx
from gerrychain import Partition, proposals, updaters, constraints, tree
from gerrychain.optimization import SingleMetricOptimizer
from experiments.seeding import seed_everything
from experiments.run_all_burst_parallel import load_gc_graph, EXPERIMENTS, POPCOL

TOL = 0.01
THR = 0.5   # seat threshold on two-party share: 0.5 = bare majority with ties 1/2 (the paper); e.g. 0.55 = safe seats


def seat_value(mine, theirs):
    tot = mine + theirs
    if THR == 0.5:
        return 1.0 if mine > theirs else (0.5 if mine == theirs else 0.0)
    return 1.0 if (tot > 0 and mine / tot > THR) else 0.0


def seats_and_tiebreak(pairs, me):
    """pairs: list of (mine, theirs) vote totals per final district. returns (seats, best losing share)."""
    seats, best_lose = 0.0, 0.0
    for mine, theirs in pairs:
        tot = mine + theirs
        sd = seat_value(mine, theirs)
        seats += sd
        if sd < 1: best_lose = max(best_lose, mine / tot if tot > 0 else 0.0)
    return seats, best_lose


def urp_score(part, me):
    pairs = [((part["D"][p], part["R"][p]) if me == "D" else (part["R"][p], part["D"][p])) for p in part.parts]
    s, t = seats_and_tiebreak(pairs, me)
    return s + t


def dcp_eval(part, definer):
    """returns (definer seats, tiebreak) under the combiner's optimal pairing, or None if no legal pairing."""
    parts = list(part.parts)
    votes = {p: (part["D"][p], part["R"][p]) for p in parts}
    adj = set()
    for u, v in part["cut_edges"]:
        a, b = part.assignment[u], part.assignment[v]
        if a != b: adj.add((min(a, b), max(a, b)))
    G = nx.Graph()
    G.add_nodes_from(parts)
    for a, b in adj:
        d = votes[a][0] + votes[b][0]; r = votes[a][1] + votes[b][1]
        dm, th = (d, r) if definer == "D" else (r, d)       # definer / combiner votes
        w = 1.0 - seat_value(dm, th)                          # combiner's gain = definer's lost seat
        G.add_edge(a, b, weight=w + 1e-9, dm=dm, th=th)      # +eps keeps zero-weight edges usable
    m = nx.max_weight_matching(G, maxcardinality=True)
    if len(m) * 2 != len(parts): return None
    pairs = [(G[a][b]["dm"], G[a][b]["th"]) for a, b in m]
    return seats_and_tiebreak(pairs, definer)


def dcp_score(part, definer):
    r = dcp_eval(part, definer)
    return -1.0 if r is None else r[0] + r[1]


def make_graph_and_cfg(state):
    exp = next(e for e in EXPERIMENTS if e["state"] == state)
    return load_gc_graph(state), exp


def one_set(args):
    state, mode, party, seed, n_bursts, burst_len, max_tries, thr = args
    global THR
    THR = thr
    import random; random.seed(seed)
    graph, exp = make_graph_and_cfg(state)
    pop_col = exp.get("pop_col", POPCOL); d_col, r_col = exp["d_col"], exp["r_col"]
    N = exp["n_districts"]; K = N if mode == "urp" else 2 * N
    totpop = sum(a[pop_col] for _, a in graph.nodes(data=True))
    upd = {"population": updaters.Tally(pop_col, alias="population"),
           "D": updaters.Tally(d_col, alias="D"), "R": updaters.Tally(r_col, alias="R"), "cut_edges": updaters.cut_edges}
    init = None
    for _ in range(max_tries):
        try:
            init = Partition.from_random_assignment(graph=graph, n_parts=K, epsilon=TOL, pop_col=pop_col,
                                                    method=tree.recursive_seed_part, updaters=upd)
            break
        except Exception:
            pass
    if init is None: return {"error": "no initial partition"}
    score = (lambda p: urp_score(p, party)) if mode == "urp" else (lambda p: dcp_score(p, party))
    prop = partial(proposals.recom, pop_col=pop_col, pop_target=totpop / K, epsilon=TOL, node_repeats=1)
    cons = [constraints.within_percent_of_ideal_population(init, TOL),
            constraints.UpperBound(lambda p: len(p["cut_edges"]), 2 * len(init["cut_edges"]))]
    opt = SingleMetricOptimizer(proposal=prop, constraints=cons, initial_state=init,
                                optimization_metric=score, maximize=True)
    t0 = time.time()
    for _ in opt.short_bursts(burst_len, n_bursts, with_progress_bar=False): pass
    best = opt.best_part
    if mode == "urp":
        pairs = [((best["D"][p], best["R"][p]) if party == "D" else (best["R"][p], best["D"][p])) for p in best.parts]
        seats = seats_and_tiebreak(pairs, party)[0]
    else:
        seats = dcp_eval(best, party)[0]
    return {"state": state, "mode": mode, "party": party, "seed": seed, "N": N, "seats": seats,
            "elapsed": round(time.time() - t0, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("state"); p.add_argument("mode", choices=["urp", "dcp"]); p.add_argument("party", choices=["D", "R"])
    p.add_argument("--sets", type=int, default=None); p.add_argument("--bursts", type=int, default=None)
    p.add_argument("--burst-len", type=int, default=None); p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-tries", type=int, default=100); p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    a = p.parse_args()
    global THR
    THR = a.threshold
    sets = a.sets or (10 if a.mode == "urp" else 20)
    nb = a.bursts or (2000 if a.mode == "urp" else 100)
    bl = a.burst_len or (10 if a.mode == "urp" else 20)
    tasks = [(a.state, a.mode, a.party, (1000 + i if a.seed is None else seed_everything(a.seed, f"{a.state}-{a.mode}-{a.party}-{i}")), nb, bl, a.max_tries, a.threshold) for i in range(sets)]
    print(f"[{a.state} {a.mode} {a.party}] {sets} sets x {nb} bursts x {bl} maps, TOL={TOL}, threshold={a.threshold}", flush=True)
    t0 = time.time()
    with Pool(a.workers or min(sets, 20)) as pool:
        res = []
        for r in pool.imap_unordered(one_set, tasks):
            res.append(r); print(f"  set done: {r}", flush=True)
            if "seats" in r: print(f"RESULT safe_seats={r['seats']}", flush=True)
    json.dump(res, open(a.out, "w"))
    seats = [r["seats"] for r in res if "seats" in r]
    print(f"[{a.state} {a.mode} {a.party}] DONE max={max(seats)} mean={sum(seats)/len(seats):.2f} n={len(seats)} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
