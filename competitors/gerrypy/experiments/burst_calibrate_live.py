"""See the Comparison methods section of README.md."""
import argparse
import json
import os
import sys
import time
import warnings
import concurrent.futures

warnings.filterwarnings("ignore")
sys.path.append(".")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.seeding import seed_everything
from experiments.run_all_burst_parallel import load_gc_graph, run_one_burst, EXPERIMENTS


def _run_one(state, burst_size, trial, n_steps, seed=None):
    exp = next(e for e in EXPERIMENTS if e["state"] == state)
    if seed is not None:
        seed_everything(seed, f"{state}-{burst_size}-{trial}")
    graph = load_gc_graph(state)
    tag = f"[{state} burst={burst_size} trial={trial}]"
    trace = []
    t0 = time.time()
    safe, maj = run_one_burst(
        graph, n_districts=exp["n_districts"], pop_tol=exp["pop_tol"],
        d_col=exp["d_col"], r_col=exp["r_col"], party=exp["party"],
        n_steps=n_steps, burst_size=burst_size,
        pop_col=exp.get("pop_col", "TOTPOP"),
        trace=trace, trace_every=max(1, n_steps // 200),
        progress_every_secs=15.0, progress_tag=tag,
    )
    elapsed = time.time() - t0
    final_score = trace[-1][1] if trace else safe
    ninety_pct_idx = int(len(trace) * 0.9)
    score_at_90 = trace[ninety_pct_idx][1] if trace else safe
    plateaued = not (final_score > score_at_90)
    return {
        "state": state, "burst_size": burst_size, "trial": trial,
        "final_score": final_score, "safe_seats": safe, "maj_seats": maj,
        "plateaued": plateaued, "elapsed_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Live, per-state burst-size calibration")
    parser.add_argument("state", help="Single state, e.g. CA (run one process per state)")
    parser.add_argument("n_steps", type=int)
    parser.add_argument("--bursts", type=str, default="5,10,25,50,100")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    args = parser.parse_args()

    burst_sizes = [int(x) for x in args.bursts.split(",")]
    jobs = [(args.state, b, t) for b in burst_sizes for t in range(args.trials)]

    results_path = args.out or f"burst_calib_results_{args.state}.jsonl"
    # Start fresh each launch -- don't silently append to a stale file from a prior run.
    open(results_path, "w").close()

    print(f"[{args.state}] launching {len(jobs)} jobs across {args.workers} workers, "
          f"results -> {results_path}", flush=True)

    t_start = time.time()
    n_done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_run_one, *job, args.n_steps, args.seed): job for job in jobs}
        for fut in concurrent.futures.as_completed(futures):
            row = fut.result()
            n_done += 1
            with open(results_path, "a") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"RESULT burst={row['burst_size']} safe_seats={row['safe_seats']} majority={row['maj_seats']}", flush=True)
            print(
                f"[{args.state}] ({n_done}/{len(jobs)}) burst={row['burst_size']:>4} "
                f"trial={row['trial']}: final_score={row['final_score']} "
                f"({'PLATEAUED' if row['plateaued'] else 'still improving'}) "
                f"safe={row['safe_seats']} maj={row['maj_seats']} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )

    print(f"[{args.state}] All {len(jobs)} jobs done in {time.time() - t_start:.1f}s wall time", flush=True)

    for b in burst_sizes:
        rows = [json.loads(l) for l in open(results_path)] if os.path.exists(results_path) else []
        rows = [r for r in rows if r["burst_size"] == b]
        if not rows:
            continue
        finals = [r["final_score"] for r in rows]
        plateau_flags = [r["plateaued"] for r in rows]
        mean_final = sum(finals) / len(finals)
        print(
            f"[{args.state}] burst={b}: scores={finals}, mean={mean_final:.2f}, "
            f"plateaued={sum(plateau_flags)}/{len(plateau_flags)} trials",
            flush=True,
        )


if __name__ == "__main__":
    main()
