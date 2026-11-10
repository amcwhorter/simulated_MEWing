"""
Multi-member ReCom short-bursts test driver -- SC first (smallest MMD
state, magnitude=[3,4], matches mmd.rs's own SC recipe).

Run: python experiments/run_mmd_burst_test.py
"""
import sys, os, time, random
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from functools import partial
from gerrychain import Partition, updaters, constraints
from gerrychain.optimization import SingleMetricOptimizer
from experiments.run_all_burst_parallel import load_gc_graph
from experiments.mmd_recom import recursive_tree_part_multimember, recom_multimember


def droop_quota_seats(target_votes, other_votes, magnitude):
    total = target_votes + other_votes
    if total <= 0 or magnitude == 0:
        return 0, 0
    quota = total // (magnitude + 1) + 1
    tw, tr = divmod(target_votes, quota)
    ow, orr = divmod(other_votes, quota)
    ts, os_ = int(tw), int(ow)
    remaining = magnitude - (ts + os_)
    rema = [tr, orr]
    while remaining > 0:
        if rema[0] >= rema[1]:
            ts += 1; rema[0] -= quota
        else:
            os_ += 1; rema[1] -= quota
        remaining -= 1
    return ts, os_


def safe_seats(target_votes, other_votes, magnitude, swing=0.05):
    cur, _ = droop_quota_seats(target_votes, other_votes, magnitude)
    total = target_votes + other_votes
    shift = swing * total
    st = max(0.0, target_votes - shift)
    so = other_votes + (target_votes - st)
    sw, _ = droop_quota_seats(st, so, magnitude)
    return min(cur, sw), cur


def total_safe_seats(partition, magnitudes, party, d_col, r_col):
    total_raw, total_safe = 0, 0
    for label, mag in magnitudes.items():
        d = partition[d_col][label]
        r = partition[r_col][label]
        target, other = (r, d) if party == "R" else (d, r)
        safe, cur = safe_seats(target, other, mag, swing=0.05)
        total_raw += cur
        total_safe += safe
    return total_raw, total_safe


def run_one(state, magnitudes_list, party, d_col, r_col, pop_col, n_steps, burst_size, seed):
    from experiments.seeding import seed_everything
    seed_everything(seed, state)
    graph = load_gc_graph(state)
    total_pop = sum(attrs[pop_col] for _, attrs in graph.nodes(data=True))
    total_seats = sum(magnitudes_list)
    pop_per_seat = total_pop / total_seats
    epsilon = 0.05

    print(f"[seed {seed}] building initial partition...", flush=True)
    t0 = time.time()
    assignment = recursive_tree_part_multimember(graph, magnitudes_list, pop_col, epsilon)
    print(f"[seed {seed}] initial partition built in {time.time()-t0:.1f}s", flush=True)

    magnitudes = {i: m for i, m in enumerate(magnitudes_list)}

    chain_updaters = {
        "population": updaters.Tally(pop_col, alias="population"),
        d_col: updaters.Tally(d_col),
        r_col: updaters.Tally(r_col),
    }
    partition = Partition(graph, assignment=assignment, updaters=chain_updaters)

    def score(p):
        _, safe = total_safe_seats(p, magnitudes, party, d_col, r_col)
        return safe

    proposal = partial(
        recom_multimember, pop_col=pop_col, magnitudes=magnitudes,
        pop_per_seat=pop_per_seat, epsilon=epsilon, node_repeats=1,
    )

    # gerrychain's own constraints.within_percent_of_ideal_population assumes
    # one shared ideal population for every district (correct for single-
    # member, wrong here) -- a magnitude-aware equivalent instead, checking
    # each district against its OWN seat-weighted target. Mostly a
    # belt-and-suspenders check: recom_multimember's own bipartition_tree
    # calls already only ever propose population-valid splits.
    def within_percent_multimember(p):
        for label, mag in magnitudes.items():
            target = pop_per_seat * mag
            pop = p["population"][label]
            if abs(pop - target) > epsilon * target:
                return False
        return True

    optimizer = SingleMetricOptimizer(
        proposal=proposal, constraints=[within_percent_multimember], initial_state=partition,
        optimization_metric=score, maximize=True,
    )

    n_bursts = n_steps // burst_size
    t0 = time.time()
    completed_steps = 0
    try:
        for i, _ in enumerate(optimizer.short_bursts(burst_size, n_bursts, with_progress_bar=False)):
            completed_steps = i + 1
            if completed_steps % 2000 == 0:
                elapsed = time.time() - t0
                print(f"[seed {seed}] step {completed_steps}/{n_steps} best_score={optimizer.best_score} "
                      f"elapsed={elapsed:.0f}s steps/sec={completed_steps/elapsed:.2f}", flush=True)
    except RuntimeError as e:
        # recom_multimember can legitimately hit a true dead end -- every
        # CURRENTLY-adjacent district pair fails to re-split within epsilon
        # (a real, if rare, MCMC chain outcome, not a bug -- see
        # mmd_recom.py's own docstring on the fixed tot_pairs computation).
        # short_bursts() has no retry/resume of its own once its generator
        # raises, so report whatever best was found up to this point rather
        # than crash the whole run and lose it.
        elapsed = time.time() - t0
        print(f"[seed {seed}] chain hit a dead end at step {completed_steps}/{n_steps} "
              f"({elapsed:.0f}s elapsed): {e}", flush=True)

    best = optimizer.best_part
    raw, safe = total_safe_seats(best, magnitudes, party, d_col, r_col)
    print(f"[seed {seed}] DONE: raw={raw}/{total_seats} safe={safe}/{total_seats}", flush=True)
    print(f"RESULT safe_seats={safe} raw_seats={raw}", flush=True)
    return raw, safe


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="SC")
    ap.add_argument("--magnitudes", default="3,4")
    ap.add_argument("--party", default="R")
    ap.add_argument("--d_col", default="G24PREDHAR")
    ap.add_argument("--r_col", default="G24PRERTRU")
    ap.add_argument("--pop_col", default="population")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--burst", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    mags = [int(x) for x in args.magnitudes.split(",")]
    run_one(args.state, mags, args.party, args.d_col, args.r_col, args.pop_col, args.steps, args.burst, args.seed)
