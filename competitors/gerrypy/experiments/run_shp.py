"""SHP + IP ReCom (local reoptimization) for safe seats on one state.

Usage: python experiments/run_shp.py <STATE> [--n-roots 10] [--beta-reopt-steps 30]
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from experiments.prepare_state_data import prepare
from data.config import SHPConfig, PostProcessorConfig
from data.partition import Partitions
from optimize.generate import ColumnGenerator
from optimize.postprocess import PostProcessor
from analyze.maj_min import n_above_threshold
from experiments.seeding import seed_everything

SAFE = 0.55
N_LOCAL_REOPT = 4
STATES = {
    "SC": dict(year=2024, party="R", k=7, d="G24PREDHAR", r="G24PRERTRU"),
    "CO": dict(year=2020, party="D", k=8, d="PRE20D", r="PRE20R"),
    "GA": dict(year=2020, party="R", k=14, d="G20PREDBID", r="G20PRERTRU"),
    "IL": dict(year=2020, party="D", k=17, d="PRE20D", r="PRE20R"),
    "TX": dict(year=2020, party="R", k=38, d="PRE20D", r="PRE20R"),
    "CA": dict(year=2020, party="D", k=52, d="PRE20D", r="PRE20R"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("state", choices=STATES)
    p.add_argument("--n-roots", type=int, default=10)
    p.add_argument("--n-samples", type=int, default=10)
    p.add_argument("--beta-reopt-steps", type=int, default=30)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--no-local-reopt", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    a = p.parse_args()
    if a.seed is not None:
        seed_everything(a.seed, a.state)
    s = STATES[a.state]
    prepare(a.state, year=s["year"])
    col = s["d"] if s["party"] == "D" else s["r"]
    config = SHPConfig(
        state=a.state, year=s["year"], n_districts=s["k"], col=col, d_col=s["d"], r_col=s["r"],
        final_partition_ips=["maj_dem" if s["party"] == "D" else "maj_rep"],
        save_dirname=f"{a.state}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}",
        granularity="vtd", subregion=None, n_root_samples=a.n_roots, n_samples=a.n_samples,
        max_sample_tries=10, parent_resample_tries=3, max_n_splits=5, min_n_splits=2,
        max_split_population_difference=1.5, population_tolerance=0.05,
        n_beta_reoptimize_steps=a.beta_reopt_steps, selection_method="random_iterative",
        perturbation_scale=3, n_random_seeds=5, capacities="compute", capacity_weights="fractional",
        ip_gap_tol=0.01, ip_timeout=0.5, final_partition_threshold=4, beta=0.0, epsilon=0.05,
        use_warm_starts=True, ip_threads=a.threads, safe_threshold=SAFE,
    )
    t0 = time.perf_counter()
    cg = ColumnGenerator(config)
    cg.run_shp(save_config=True, save_tree=True, save_partitions=True, logging=False,
               printing=True, run_beta_reoptimization=True)
    use_br = config.n_beta_reoptimize_steps > 0
    base = cg.beta_reopt_partitions if use_br else cg.partitions
    base_safe = [n_above_threshold(col, base.get_plan(i), cg.demo_df, SAFE) for i in sorted(base.get_plan_ids())]

    if a.no_local_reopt:
        final_safe = base_safe
    else:
        pp_config = PostProcessorConfig(
            state=a.state, year=s["year"], granularity="vtd", subregion=None, delta=0,
            priority_func_str="average_geq_threshold_excess", partition_func_str="maj_cvap_ip",
            loaded_partitions_file_name="shp_br.csv" if use_br else "shp.csv",
            saved_partitions_file_name="local_reopt.csv",
        )
        n_plans = cg.tree.max_root_partition_id
        post = PostProcessor(config, pp_config)
        final_safe = []
        for plan_id in range(n_plans):
            post.priority_n_opt(N_LOCAL_REOPT, plan_id)
            lr = Partitions.from_csv(post.get_csv_path(plan_id))
            ids = lr.get_plan_ids()
            final_safe.append(n_above_threshold(col, lr.get_plan(max(ids)), post.demo_df, SAFE) if ids else base_safe[plan_id])

    print(f"[{a.state}] {time.perf_counter() - t0:.0f}s safe seats per sample: {final_safe}", flush=True)
    for x in final_safe:
        print(f"RESULT safe_seats={x}", flush=True)


if __name__ == "__main__":
    main()
