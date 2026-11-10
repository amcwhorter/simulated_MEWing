"""Cut-edge-count minimization via ReCom, two proposal variants:"""

import argparse
import json
import os
import sys
import time
from functools import partial

warnings_module = __import__("warnings")
warnings_module.filterwarnings("ignore")

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from gerrychain import Partition, proposals, updaters, constraints, tree, MarkovChain, accept
from gerrychain.optimization import SingleMetricOptimizer

from experiments.seeding import seed_everything
from experiments.run_all_burst_parallel import load_gc_graph, EXPERIMENTS, POPCOL as DEFAULT_POPCOL

_EXP_BY_STATE = {e["state"]: e for e in EXPERIMENTS}


def run_recom_cutedges(graph, n_districts, pop_tol, pop_col, n_steps, burst_size,
                        progress_every_secs=None, progress_tag="", trace_path=None, trace_every=50):
    totpop = sum(attrs[pop_col] for _, attrs in graph.nodes(data=True))
    chain_updaters = {
        "population": updaters.Tally(pop_col, alias="population"),
        "cut_edges": updaters.cut_edges,
    }

    initial_partition = None
    for _attempt in range(100):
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

    def score(partition):
        return -len(partition["cut_edges"])

    proposal = partial(proposals.recom, pop_col=pop_col, pop_target=totpop / n_districts,
                        epsilon=pop_tol, node_repeats=1)
    cnstrs = constraints.within_percent_of_ideal_population(initial_partition, pop_tol)
    optimizer = SingleMetricOptimizer(
        proposal=proposal, constraints=cnstrs, initial_state=initial_partition,
        optimization_metric=score, maximize=True,
    )

    n_bursts = n_steps // burst_size
    t_start = time.time()
    t_last_progress = t_start
    trace_f = open(trace_path, "w") if trace_path else None
    if trace_f:
        trace_f.write("step,best_cut_edges\n")
    for i, _ in enumerate(optimizer.short_bursts(burst_size, n_bursts, with_progress_bar=False)):
        if trace_f is not None and i % trace_every == 0:
            trace_f.write(f"{i},{-optimizer.best_score}\n")
            trace_f.flush()
        if progress_every_secs is not None:
            now = time.time()
            if now - t_last_progress >= progress_every_secs:
                elapsed = now - t_start
                print(f"{progress_tag} step {i}/{n_steps} best_cut_edges={-optimizer.best_score} "
                      f"elapsed={elapsed:.0f}s steps/sec={i/elapsed:.2f}", flush=True)
                t_last_progress = now
    if trace_f is not None:
        trace_f.write(f"{n_steps},{-optimizer.best_score}\n")
        trace_f.close()

    return -optimizer.best_score


def run_balspecrecom_cutedges(graph, n_districts, pop_tol, pop_col, max_steps, patience,
                               progress_every_secs=None, progress_tag=""):
    from optimize.external.spectral_redistricting.spec_recom import repartition as spec_repartition

    # spec_recom's fiedler_cut/split_nodes hardcode graph.nodes[n]['pop'] --
    # set it here rather than patching the vendored file (see its README).
    for _, attrs in graph.nodes(data=True):
        attrs["pop"] = attrs[pop_col]

    chain_updaters = {
        "population": updaters.Tally(pop_col, alias="population"),
        "cut_edges": updaters.cut_edges,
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
        print(f"{progress_tag} initial partition built in {time.time()-t_init_start:.1f}s, "
              f"cut_edges={len(initial_partition['cut_edges'])}", flush=True)

    proposal = partial(spec_repartition, threshold="brute force")
    cnstrs = constraints.within_percent_of_ideal_population(initial_partition, pop_tol)

    chain = MarkovChain(proposal, cnstrs, accept.always_accept, initial_partition, max_steps)

    best_cut_edges = len(initial_partition["cut_edges"])
    best_step = 0
    steps_since_best = 0
    t_start = time.time()
    t_last_progress = t_start
    step = 0
    for part in chain:
        step += 1
        ce = len(part["cut_edges"])
        if ce < best_cut_edges:
            best_cut_edges = ce
            best_step = step
            steps_since_best = 0
        else:
            steps_since_best += 1

        if progress_every_secs is not None:
            now = time.time()
            if now - t_last_progress >= progress_every_secs:
                elapsed = now - t_start
                print(f"{progress_tag} step {step}/{max_steps} cut_edges={ce} "
                      f"best={best_cut_edges} (at step {best_step}) steps_since_best={steps_since_best} "
                      f"elapsed={elapsed:.0f}s steps/sec={step/elapsed:.2f}", flush=True)
                t_last_progress = now

        if steps_since_best >= patience:
            break

    return best_cut_edges, best_step, step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("state")
    p.add_argument("--proposal", choices=["recom"], default="recom")
    p.add_argument("--steps", type=int, default=100_000, help="recom only: total short-burst steps")
    p.add_argument("--burst", type=int, default=5, help="recom only: burst size")
    p.add_argument("--max-steps", type=int, default=5000, help="balspecrecom only: hard step cap")
    p.add_argument("--patience", type=int, default=300,
                    help="balspecrecom only: stop after this many consecutive steps with no new best")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--progress-every-secs", type=float, default=15.0)
    p.add_argument("--trace", action="store_true", help="write a (step,best_cut_edges) trace CSV per trial, for plateau detection")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    p.add_argument("--run-id", default="01")
    args = p.parse_args()

    cfg = _EXP_BY_STATE[args.state]
    pop_col = cfg.get("pop_col", DEFAULT_POPCOL)
    n_districts = cfg["n_districts"]
    pop_tol = cfg["pop_tol"]

    out_path = args.out or f"burst_cutedges_{args.state}_{args.proposal}.jsonl"
    print(f"[{args.state}/{args.proposal}] results -> {out_path}", flush=True)

    for trial in range(1, args.runs + 1):
        if args.seed is not None:
            seed_everything(args.seed, f"{args.state}-{args.run_id}-{trial}")
        tag = f"[{args.state}/{args.proposal} trial={trial}]"
        print(f"{tag} loading graph...", flush=True)
        graph = load_gc_graph(args.state)
        t0 = time.time()
        if args.proposal == "recom":
            best_cut_edges = run_recom_cutedges(
                graph, n_districts, pop_tol, pop_col, args.steps, args.burst,
                progress_every_secs=args.progress_every_secs, progress_tag=tag,
                trace_path=(f"{out_path}.trial{trial}.trace.csv" if args.trace else None),
            )
            record = dict(state=args.state, proposal="recom", trial=trial,
                          steps=args.steps, burst=args.burst,
                          best_cut_edges=best_cut_edges, elapsed=time.time() - t0)
        else:
            best_cut_edges, best_step, total_steps = run_balspecrecom_cutedges(
                graph, n_districts, pop_tol, pop_col, args.max_steps, args.patience,
                progress_every_secs=args.progress_every_secs, progress_tag=tag,
            )
            record = dict(state=args.state, proposal="balspecrecom", trial=trial,
                          max_steps=args.max_steps, patience=args.patience,
                          best_cut_edges=best_cut_edges, best_step=best_step,
                          total_steps=total_steps, elapsed=time.time() - t0)
        print(f"RESULT cut_edges={best_cut_edges}", flush=True)
        print(f"{tag} DONE: best_cut_edges={best_cut_edges} elapsed={record['elapsed']:.1f}s", flush=True)
        with open(out_path, "a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
