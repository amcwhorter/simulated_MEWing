"""
County-splits-only ReCom short bursts, optionally region-aware.

Score = -total_county_splits (sum over counties of pieces-1, the Shahmizad & Buchanan /
MEW definition, via gerrychain's county_splits updater). Proposal = ReCom; with
--region-surcharge S > 0 it becomes region-aware ReCom (DeFord-Duchin-Solomon): the random
spanning-tree edge weights get +S on every edge that crosses a county boundary, so the tree
(and hence the cut) avoids splitting counties, and the cut choice prefers county-crossing edges.
S = 0 is plain ReCom.

    PYTHONUNBUFFERED=1 python3.14 experiments/burst_splits.py SC 15000 --burst 5 --region-surcharge 2.0 --run-id 01
"""
import argparse, sys, time, warnings, json
warnings.filterwarnings("ignore")
sys.path.append(".")
from functools import partial
from gerrychain import Partition, proposals, updaters, constraints, tree
from gerrychain.optimization import SingleMetricOptimizer
from experiments.seeding import seed_everything
from experiments.run_all_burst_parallel import load_gc_graph, EXPERIMENTS, POPCOL


def total_splits(data):
    return sum(len(v.contains) - 1 for v in data.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("state"); p.add_argument("n_steps", type=int)
    p.add_argument("--burst", type=int, default=5)
    p.add_argument("--region-surcharge", type=float, default=0.0)
    p.add_argument("--run-id", default="01")
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    a = p.parse_args()
    if a.seed is not None:
        seed_everything(a.seed, f"{a.state}-{a.run_id}")
    exp = next(e for e in EXPERIMENTS if e["state"] == a.state)
    county_field = exp["county_field"]; pop_col = exp.get("pop_col", POPCOL)
    graph = load_gc_graph(a.state)
    k, tol = exp["n_districts"], exp["pop_tol"]
    totpop = sum(at[pop_col] for _, at in graph.nodes(data=True))
    upd = {"population": updaters.Tally(pop_col, alias="population"),
           "county_splits": updaters.county_splits("county_splits", county_field)}
    init = None
    for _ in range(100):
        try:
            init = Partition.from_random_assignment(graph=graph, n_parts=k, epsilon=tol, pop_col=pop_col,
                                                    method=tree.recursive_seed_part, updaters=upd)
            break
        except Exception:
            pass
    if init is None: raise RuntimeError("no initial partition")
    kw = dict(pop_col=pop_col, pop_target=totpop / k, epsilon=tol, node_repeats=1)
    if a.region_surcharge > 0:
        kw["region_surcharge"] = {county_field: a.region_surcharge}
    prop = partial(proposals.recom, **kw)
    score = lambda part: -total_splits(part["county_splits"])
    opt = SingleMetricOptimizer(proposal=prop, constraints=constraints.within_percent_of_ideal_population(init, tol),
                                initial_state=init, optimization_metric=score, maximize=True)
    t0 = time.time(); tl = t0; trace = []
    for i, _ in enumerate(opt.short_bursts(a.burst, a.n_steps // a.burst, with_progress_bar=False)):
        if i % 50 == 0: trace.append((i, -opt.best_score))
        if time.time() - tl > 20:
            print(f"[{a.state} S={a.region_surcharge} {a.run_id}] step {i}/{a.n_steps} best_splits={-opt.best_score} "
                  f"steps/sec={i/(time.time()-t0):.1f}", flush=True); tl = time.time()
    best = -opt.best_score
    print(f"[{a.state} S={a.region_surcharge} {a.run_id}] DONE best_splits={best} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"RESULT county_splits={best}", flush=True)
    if a.out:
        json.dump({"state": a.state, "surcharge": a.region_surcharge, "burst": a.burst, "steps": a.n_steps,
                   "best_splits": best, "trace": trace}, open(a.out, "w"))

if __name__ == "__main__":
    main()
