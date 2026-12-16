#!/usr/bin/env python3
"""Reproduce the experiments in "How much do redistricting reforms constrain a
determined mapmaker?". See README.md.

  python repro.py --list                 show every experiment
  python repro.py --no-gurobi            MEW and ReCom experiments only
  python repro.py --all                  everything, including Gurobi methods
  python repro.py safe-seats             one experiment
  python repro.py safe-seats --states SC,CO
  python repro.py --no-gurobi --smoke    a few minutes, to check the install
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Union

ROOT = os.path.dirname(os.path.abspath(__file__))
MEW = os.path.join(ROOT, "target", "release", "mew")
PY = sys.executable
STATES = ["SC", "CO", "GA", "IL", "TX", "CA"]
PARTY = dict(SC="R", CO="D", GA="R", IL="D", TX="R", CA="D")
COLS = dict(SC=("population", "G24PREDHAR", "G24PRERTRU"), GA=("population", "G20PREDBID", "G20PRERTRU"),
            CO=("TOTPOP", "PRE20D", "PRE20R"), IL=("TOTPOP", "PRE20D", "PRE20R"),
            TX=("TOTPOP", "PRE20D", "PRE20R"), CA=("TOTPOP", "PRE20D", "PRE20R"))

# ------------------------------- paper settings -------------------------------
CHAINS = 10
SAFE_STEPS = dict(SC=10**6, CO=10**6, GA=10**6, IL=10**7, TX=10**7, CA=10**7)
N_SACRIFICE = dict(SC=0, CO=0, GA=2, IL=1, TX=4, CA=0)
COUNTY_STEPS = dict(SC=10**6, CO=10**6, GA=3 * 10**6, IL=10**7, TX=10**7, CA=2 * 10**7)
COMPACT_STEPS = 2 * 10**7
SEQUENTIAL_STEPS = 10**7
DCP_STEPS = dict(SC=10**7, CO=10**7, GA=10**7, IL=10**8, TX=10**8, CA=10**7)
DCP_BETA = dict(SC=(100, 1000), CO=(100, 1000), GA=(100, 1000), IL=(1, 200), TX=(1, 200), CA=(100, 1000))
DCP_SACRIFICE = dict(SC=0, CO=0, GA=2, IL=0, TX=0, CA=0)
MMD_STEPS = 10**7
MAGNITUDES = dict(SC="3,4", CO="4,4", GA="3,3,4,4", IL="3,3,3,3,5",
                  TX="4,3,3,3,4,3,3,3,3,3,3,3", CA=",".join(["3"] * 15 + ["4", "3"]))
TARGETS = dict(SC="2,2", CO="3,2", GA="2,2,2,2", IL="2,2,2,3,3",
               TX="2,2,2,1,3,2,2,2,2,2,2,2", CA=",".join(["2"] * 9 + ["3"] * 8))
BURST = dict(SC=5, CO=5, GA=10, IL=10, TX=5, CA=5)
RECOM_SURCHARGE = dict(SC=2.0, CO=2.0, GA=2.0, IL=2.0, TX=2.0, CA=2.0)
CCC_TIME_LIMIT = 7200  # seconds, per Gurobi solve
SHP_BETA_REOPT = dict(SC=0, CO=30, GA=30, IL=30, TX=30, CA=30)
# Rough steps/sec on the paper's machine, for time estimates only.
SPEED = dict(SC=3500, CO=3000, GA=3000, IL=850, TX=800, CA=350)


@dataclass
class Job:
    id: str
    group: str
    state: str
    cmd: Union[list, Callable[[], list]]
    cwd: str = ROOT
    cores: int = 1
    hours: float = 0.1
    deps: list = field(default_factory=list)
    runs: int = 1  # independent results this job produces (chains, trials or samples)


@dataclass
class Experiment:
    name: str
    tier: str  # mew, recom, gurobi
    where: str  # where the paper uses it
    build: Callable


def out_dir(args):
    return os.path.join(args.out, "plans")


def mew_jobs(args, group, state, sub, flags, steps, speed_factor=1.0, chains=None, deps=None, steps_flag="--n-steps"):
    n_chains = chains or (2 if args.smoke else CHAINS)
    n = args.smoke_steps if args.smoke else steps
    hours = n / SPEED[state] / 3600 / speed_factor
    jobs = []
    for c in range(1, n_chains + 1):
        run_id = f"{group}_{c:02d}"
        cmd = [MEW, sub, "--state", state, steps_flag, str(n), "--run-id", run_id, "--out", out_dir(args), "--seed", str(args.seed)] + [str(x) for x in flags]
        jobs.append(Job(f"{group}/{state}/{c:02d}", group, state, cmd, hours=hours, deps=deps or []))
    return jobs


def safe_seats(args, s):
    return mew_jobs(args, "safe-seats", s, "safe-seats", ["--n-sacrifice", N_SACRIFICE[s]], SAFE_STEPS[s])


def safe_seats_sweep(args, s):
    jobs = []
    for n in {"GA": [1], "TX": [0, 3]}.get(s, []):
        jobs += mew_jobs(args, f"safe-seats-n{n}", s, "safe-seats", ["--n-sacrifice", n], SAFE_STEPS[s])
    return jobs


def county_splits(args, s):
    return mew_jobs(args, "county-splits", s, "county-splits", [], COUNTY_STEPS[s], 0.8)


def compactness(args, s):
    jobs = []
    for obj in ("avg_pp", "avg_inv_pp", "schwartzberg"):
        jobs += mew_jobs(args, f"compactness-{obj}", s, "compactness", ["--objective", obj], COMPACT_STEPS, 0.6)
    return jobs


def cut_edges(args, s):
    return mew_jobs(args, "cut-edges", s, "cut-edges", [], COMPACT_STEPS, 0.8)


def cluster_mew(args, s):
    return mew_jobs(args, "cluster-mew", s, "cluster-detail", [], 10**6, 2.0, chains=1)


def sequential(args, s):
    return mew_jobs(args, "sequential", s, "sequential", ["--n-sacrifice", N_SACRIFICE[s]], SEQUENTIAL_STEPS, 0.2)


def sequential_forest(args, s):
    return mew_jobs(args, "sequential-forest", s, "sequential",
                    ["--n-sacrifice", N_SACRIFICE[s], "--phase2-energy", "forest"], SEQUENTIAL_STEPS, 0.2)


def dcp(args, s):
    b0, b1 = DCP_BETA[s]
    flags = ["--beta-start", b0, "--beta-end", b1, "--n-sacrifice", DCP_SACRIFICE[s]]
    if DCP_SACRIFICE[s]:
        flags.append("--symmetric-sacrifice")
    return mew_jobs(args, "dcp", s, "dcp", flags, DCP_STEPS[s], 0.6)


def multimember(args, s):
    return mew_jobs(args, "multimember", s, "multimember",
                    ["--magnitudes", MAGNITUDES[s], "--targets", TARGETS[s]], MMD_STEPS, 0.5)


def best_plan(log_dir):
    """The saved plan of the best chain in log_dir: most safe seats, then
    fewest county splits, then highest mean Polsby-Popper."""
    best = None
    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log"):
            continue
        text = open(os.path.join(log_dir, name)).read()
        result = re.search(r"RESULT safe_seats=(\d+) county_splits=(\d+) cut_edges=\d+ avg_pp=([\d.]+)", text)
        plan = re.search(r"best assignment: (\S+)", text)
        if result and plan:
            key = (int(result.group(1)), -int(result.group(2)), float(result.group(3)))
            if best is None or key > best[0]:
                best = (key, plan.group(1))
    if best is None:
        raise RuntimeError(f"no finished chain in {log_dir}")
    return best[1]


def multimember_pipeline(args, s):
    """Georgia's plan in Fig. 5: safe seats, then county splits, then compactness."""
    if s != "GA":
        return []
    steps = args.smoke_steps if args.smoke else 10**6
    first = [j.id for j in multimember(args, s)]
    seq_logs = os.path.join(args.out, "logs", "multimember-pipeline-splits", s)
    jobs = []

    def seq_cmd(c):
        return lambda: [MEW, "multimember-sequential", "--state", s, "--n-steps-phase2", str(steps), "--n-steps-phase3", str(steps),
                        "--magnitudes", MAGNITUDES[s], "--targets", TARGETS[s],
                        "--warm-start", best_plan(os.path.join(args.out, "logs", "multimember", s)),
                        "--run-id", f"seq_{c:02d}", "--out", out_dir(args), "--seed", str(args.seed)]

    def clean_cmd(c):
        return lambda: [MEW, "multimember-cleanup", "--state", s, "--n-steps", str(steps), "--magnitudes", MAGNITUDES[s],
                        "--warm-start", best_plan(seq_logs), "--run-id", f"clean_{c:02d}", "--out", out_dir(args), "--seed", str(args.seed)]

    n = 2 if args.smoke else 5
    seq_ids = []
    for c in range(1, n + 1):
        jid = f"multimember-pipeline-splits/{s}/{c:02d}"
        seq_ids.append(jid)
        jobs.append(Job(jid, "multimember-pipeline-splits", s, seq_cmd(c), hours=0.3, deps=first))
    for c in range(1, n + 1):
        jobs.append(Job(f"multimember-pipeline-compact/{s}/{c:02d}", "multimember-pipeline-compact", s, clean_cmd(c), hours=0.2, deps=seq_ids))
    return jobs


GP = os.path.join(ROOT, "competitors", "gerrypy")
CCC = os.path.join(ROOT, "competitors", "ccc")


def py(script, *a):
    return [PY, "-u", script] + [str(x) for x in a]


def recom_calibrate(args, s):
    steps = 60 if args.smoke else 30000
    bursts = "5" if args.smoke else "5,10,25,50,100"
    trials = 1 if args.smoke else 3
    w = 1 if args.smoke else 15
    jsonl = os.path.abspath(os.path.join(args.out, f"recom_calibrate_{s}.jsonl"))
    return [Job(f"recom-calibrate/{s}", "recom-calibrate", s,
                py("experiments/burst_calibrate_live.py", s, steps, "--bursts", bursts, "--trials", trials, "--workers", w, "--out", jsonl, "--seed", args.seed),
                cwd=GP, cores=w, hours=1.0, runs=trials * len(bursts.split(",")))]


def recom_safe(args, s):
    steps = 60 if args.smoke else 100000
    runs = 1 if args.smoke else CHAINS
    jsonl = os.path.abspath(os.path.join(args.out, f"recom_safe_{s}.jsonl"))
    return [Job(f"recom-safe-seats/{s}", "recom-safe-seats", s,
                py("experiments/burst_calibrate_live.py", s, steps, "--bursts", BURST[s], "--trials", runs, "--workers", runs, "--out", jsonl, "--seed", args.seed),
                cwd=GP, cores=runs, hours=2.5, runs=runs)]


def recom_splits(args, s):
    steps = 60 if args.smoke else 10000
    return [Job(f"recom-county-splits/{s}/{c:02d}", "recom-county-splits", s,
                py("experiments/burst_splits.py", s, steps, "--burst", 5, "--region-surcharge", RECOM_SURCHARGE[s], "--run-id", c, "--seed", args.seed),
                cwd=GP, hours=0.3) for c in range(1, (2 if args.smoke else CHAINS) + 1)]


def recom_compactness(args, s):
    steps = 60 if args.smoke else 200000
    jobs = []
    for obj in ("avg_pp", "avg_inv_pp", "schwartzberg"):
        jsonl = os.path.abspath(os.path.join(args.out, f"recom_{obj}_{s}.jsonl"))
        jobs += [Job(f"recom-compactness-{obj}/{s}/{c:02d}", f"recom-compactness-{obj}", s,
                     py("experiments/burst_compactness.py", s, "--score-type", obj, "--steps", steps, "--burst", 5, "--runs", 1, "--out", jsonl, "--run-id", c, "--seed", args.seed),
                     cwd=GP, hours=3.0) for c in range(1, (2 if args.smoke else CHAINS) + 1)]
    return jobs


def recom_cut_edges(args, s):
    steps = 60 if args.smoke else 200000
    jsonl = os.path.abspath(os.path.join(args.out, f"recom_cut_edges_{s}.jsonl"))
    return [Job(f"recom-cut-edges/{s}/{c:02d}", "recom-cut-edges", s,
                py("experiments/burst_cutedges.py", s, "--steps", steps, "--burst", 5, "--runs", 1, "--out", jsonl, "--run-id", c, "--seed", args.seed),
                cwd=GP, hours=3.0) for c in range(1, (2 if args.smoke else CHAINS) + 1)]


def recom_combined(args, s):
    # Region-aware, since the objective includes county splits.
    steps = 60 if args.smoke else 10**5
    return [Job(f"recom-combined/{s}/{c:02d}", "recom-combined", s,
                py("experiments/burst_triple.py", s, steps, "--burst", 10, "--region-surcharge", RECOM_SURCHARGE[s], "--run-id", f"{c:02d}", "--seed", args.seed),
                cwd=GP, hours=1.6) for c in range(1, (2 if args.smoke else CHAINS) + 1)]


def recom_dcp(args, s):
    size = ["--sets", 2, "--bursts", 2, "--burst-len", 3, "--workers", 2] if args.smoke else ["--workers", 20]
    out = os.path.abspath(os.path.join(args.out, f"recom_dcp_{s}.json"))
    return [Job(f"recom-dcp/{s}", "recom-dcp", s,
                py("experiments/dcp_psd.py", s, "dcp", PARTY[s], "--threshold", 0.55, "--out", out, *size, "--seed", args.seed),
                cwd=GP, cores=2 if args.smoke else 20, hours=1.0, runs=2 if args.smoke else 20)]


def recom_multimember(args, s):
    pop, d, r = COLS[s]
    steps = 60 if args.smoke else 30000
    return [Job(f"recom-multimember/{s}/{c:02d}", "recom-multimember", s,
                py("experiments/run_mmd_burst_test.py", "--state", s, "--magnitudes", MAGNITUDES[s], "--party", PARTY[s],
                   "--d_col", d, "--r_col", r, "--pop_col", pop, "--steps", steps, "--burst", 5, "--seed", args.seed * 100 + c),
                cwd=GP, hours=2.0) for c in range(1, (2 if args.smoke else CHAINS) + 1)]


def shp(args, s):
    a = ["--n-roots", 1, "--n-samples", 1, "--threads", 4] if args.smoke else []
    return [Job(f"shp/{s}", "shp", s, py("experiments/run_shp.py", s, "--beta-reopt-steps", SHP_BETA_REOPT[s], *a, "--seed", args.seed),
                cwd=GP, cores=4 if args.smoke else 10, hours=dict(SC=0.5, CO=2, GA=4, IL=20, TX=77, CA=60)[s], runs=1 if args.smoke else 10)]


def ccc(args, group, s, *flags):
    out = os.path.abspath(os.path.join(args.out, f"{group}_{s}.json"))
    return [Job(f"{group}/{s}", group, s,
                py("run_partisan.py", s, "--time-limit", CCC_TIME_LIMIT, "--out", out,
                   "--checkpoint", out + ".checkpoint", *flags, "--seed", args.seed),
                cwd=CCC, cores=10, hours=dict(SC=0.1, CO=3, GA=1.5, IL=3, TX=7, CA=10)[s])]


def ccc_safe(args, s):
    return ccc(args, "ccc-safe-seats", s, "--safe-threshold", 0.55)


def ccc_compactness(args, s):
    return ccc(args, "ccc-compactness", s, "--no-partisan")


def ccc_cut_edges(args, s):
    return [Job(f"ccc-cut-edges/{s}", "ccc-cut-edges", s, py("run_cut_edges.py", s, "--time-limit", CCC_TIME_LIMIT), cwd=CCC, cores=10, hours=1.0)]


def csd(args, s):
    a = ["--restarts", 1, "--max-t", 2]
    cluster = Job(f"csd-cluster/{s}", "csd-cluster", s, py("competitors/csd/run_max_cluster_main.py", s, *a, "--seed", args.seed), cores=10, hours=1.0)
    detail = Job(f"csd-sketch-detail/{s}", "csd-sketch-detail", s, py("competitors/csd/run_sketch_detail.py", s), cores=10, hours=2.0, deps=[cluster.id])
    return [cluster, detail]


def bound_single(args, s):
    return [Job(f"bound-single-member/{s}", "bound-single-member", s, py("scripts/upper_bound.py", s, "--single-member", "--threads", 8, "--timelimit", 60 if args.smoke else 3600), cores=8, hours=1.0)]


def bound_multimember(args, s):
    return [Job(f"bound-multimember/{s}", "bound-multimember", s, py("scripts/upper_bound.py", s, "--threads", 8, "--timelimit", 60 if args.smoke else 3600), cores=8, hours=0.5)]


def mm_shp(args, s):
    if s == "CA":
        return []  # never produced a root sample; the paper reports it as not finishing
    return [Job(f"mm-shp/{s}", "mm-shp", s, py("competitors/mm_shp/run_mm_shp.py", s, 1 if args.smoke else 10, args.seed), cores=10,
                hours=dict(SC=0.05, CO=0.05, GA=1, IL=2, TX=7).get(s, 1), runs=1 if args.smoke else 10)]


def exact_ip(args, s):
    if s != "SC":
        return []
    limit = 60 if args.smoke else 3600
    jobs = []
    for obj in ("invpp", "avepp"):
        out = os.path.abspath(os.path.join(args.out, f"exact_ip_{obj}.json"))
        jobs.append(Job(f"exact-ip/{s}/{obj}", "exact-ip", s, py("whole_plan_scaling_test.py", s, "--objective", obj, "--timelimit", limit, "--out", out), cwd=CCC, cores=10, hours=1.0))
    return jobs


EXPERIMENTS = [
    Experiment("safe-seats", "mew", "Table 1, Table B.1", safe_seats),
    Experiment("safe-seats-sweep", "mew", "Appendix B, conceded districts", safe_seats_sweep),
    Experiment("county-splits", "mew", "Table 1, Table A.3", county_splits),
    Experiment("cluster-mew", "mew", "Table A.3, Cluster + MEW", cluster_mew),
    Experiment("compactness", "mew", "Table 1, Table A.2", compactness),
    Experiment("cut-edges", "mew", "Table A.2", cut_edges),
    Experiment("sequential", "mew", "Table 2, Table C.1", sequential),
    Experiment("sequential-forest", "mew", "Phase 2 with the forest energy", sequential_forest),
    Experiment("dcp", "mew", "Table 3, Table D.1", dcp),
    Experiment("multimember", "mew", "Table 4, Table E.1", multimember),
    Experiment("multimember-pipeline", "mew", "Fig. 5 (Georgia)", multimember_pipeline),
    Experiment("recom-calibrate", "recom", "Appendix B, burst lengths", recom_calibrate),
    Experiment("recom-safe-seats", "recom", "Table 1, Table B.1", recom_safe),
    Experiment("recom-county-splits", "recom", "Table 1", recom_splits),
    Experiment("recom-compactness", "recom", "Table 1, Table A.2", recom_compactness),
    Experiment("recom-cut-edges", "recom", "Table A.2", recom_cut_edges),
    Experiment("recom-combined", "recom", "Table C.2", recom_combined),
    Experiment("recom-dcp", "recom", "Table 3, Table D.1", recom_dcp),
    Experiment("recom-multimember", "recom", "Table 4, Table E.1", recom_multimember),
    Experiment("shp", "gurobi", "Table 1, Table B.1", shp),
    Experiment("ccc-safe-seats", "gurobi", "Table 1, Table C.2", ccc_safe),
    Experiment("ccc-compactness", "gurobi", "Table 1, Table A.2", ccc_compactness),
    Experiment("ccc-cut-edges", "gurobi", "Table A.2", ccc_cut_edges),
    Experiment("csd", "gurobi", "Table 1, Table A.3", csd),
    Experiment("bound-single-member", "gurobi", "Table 1", bound_single),
    Experiment("bound-multimember", "gurobi", "Table 4", bound_multimember),
    Experiment("mm-shp", "gurobi", "Table 4, Table E.1", mm_shp),
    Experiment("exact-ip", "gurobi", "Section 3.1, exact programs on SC", exact_ip),
]


def fmt_time(seconds):
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}m"


def parse_results(log_path):
    rows = []
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith("RESULT "):
                rows.append(dict(p.split("=", 1) for p in line.split()[1:] if "=" in p))
    return rows


def write_summary(args, jobs):
    """Min/mean/max of every reported number, per experiment and state."""
    table = defaultdict(lambda: defaultdict(list))
    for j in jobs:
        log = log_path(args, j)
        if not os.path.exists(log):
            continue
        for row in parse_results(log):
            burst = row.pop("burst", None)
            group = f"{j.group}-L{burst}" if burst else j.group
            for k, v in row.items():
                try:
                    table[(group, j.state)][k].append(float(v))
                except ValueError:
                    pass
    path = os.path.join(args.out, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "state", "metric", "runs", "min", "mean", "max"])
        for (group, state), metrics in sorted(table.items()):
            for k, xs in sorted(metrics.items()):
                w.writerow([group, state, k, len(xs), f"{min(xs):.4g}", f"{sum(xs) / len(xs):.4f}", f"{max(xs):.4g}"])
    return path


def log_path(args, job):
    return os.path.join(args.out, "logs", job.id + ".log")


def done_path(args, job):
    return os.path.join(args.out, "logs", job.id + ".done")


def run(args, jobs):
    total_cores = args.jobs
    by_id = {j.id: j for j in jobs}
    done = {j.id for j in jobs if os.path.exists(done_path(args, j))}
    failed, skipped = set(), set()
    pending = [j for j in jobs if j.id not in done]
    running = {}
    t0 = time.time()
    last = 0.0
    n_resumed = len(done)
    print(f"{len(jobs)} jobs, {n_resumed} already finished, {total_cores} cores. Output: {args.out}", flush=True)

    def group_finished(group, state):
        same = [j for j in jobs if j.group == group and j.state == state]
        if all(j.id in done or j.id in failed for j in same):
            xs = defaultdict(list)
            for j in same:
                if os.path.exists(log_path(args, j)):
                    for row in parse_results(log_path(args, j)):
                        for k, v in row.items():
                            try:
                                xs[k].append(float(v))
                            except ValueError:
                                pass
            text = " ".join(f"{k}={min(v):g}/{sum(v) / len(v):.2f}/{max(v):g}" for k, v in sorted(xs.items()) if k != "burst")
            print(f"  == {group} {state} finished (min/mean/max): {text}", flush=True)
            write_summary(args, jobs)

    while pending or running:
        used = sum(by_id[i].cores for i in running)
        for j in list(pending):
            if any(d in failed or d in skipped for d in j.deps):
                pending.remove(j)
                skipped.add(j.id)
                print(f"  SKIP {j.id}: a job it depends on failed", flush=True)
                continue
            if any(d in by_id and d not in done for d in j.deps):
                continue
            if used + j.cores > total_cores and running:
                continue
            os.makedirs(os.path.dirname(log_path(args, j)), exist_ok=True)
            cmd = j.cmd() if callable(j.cmd) else j.cmd
            log = open(log_path(args, j), "w")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")
            running[j.id] = (subprocess.Popen(cmd, cwd=j.cwd, stdout=log, stderr=subprocess.STDOUT, env=env), log, time.time())
            pending.remove(j)
            used += j.cores
            print(f"  start {j.id}", flush=True)

        for jid, (proc, log, started) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del running[jid]
            j = by_id[jid]
            if code == 0:
                open(done_path(args, j), "w").write(f"{time.time() - started:.0f}\n")
                done.add(jid)
                print(f"  done  {jid} ({fmt_time(time.time() - started)})", flush=True)
            else:
                failed.add(jid)
                print(f"  FAIL  {jid} (exit {code}), see {log_path(args, j)}", flush=True)
            group_finished(j.group, j.state)

        if time.time() - last >= args.update_every:
            last = time.time()
            elapsed = time.time() - t0
            finished_now = len(done) - n_resumed
            left = sum(by_id[i].hours * by_id[i].cores for i in by_id if i not in done and i not in failed and i not in skipped)
            eta = left * 3600 / max(total_cores, 1)
            print(f"[{fmt_time(elapsed)}] {len(done)}/{len(jobs)} done, {len(running)} running, {len(pending)} waiting, "
                  f"{len(failed)} failed, about {fmt_time(eta)} left (rough)", flush=True)
            for jid, (_, _, started) in sorted(running.items())[:args.show_running]:
                tail = last_progress(log_path(args, by_id[jid]))
                print(f"    {jid} [{fmt_time(time.time() - started)}] {tail}", flush=True)
        time.sleep(1)

    path = write_summary(args, jobs)
    print(f"\nFinished in {fmt_time(time.time() - t0)}: {len(done)} done, {len(failed)} failed, {len(skipped)} skipped.")
    print(f"Summary table: {path}")
    for jid in sorted(failed):
        print(f"  failed: {jid}  ({log_path(args, by_id[jid])})")
    return 1 if failed or skipped else 0


def last_progress(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 600))
            lines = f.read().decode(errors="replace").strip().splitlines()
        return lines[-1][:100] if lines else ""
    except OSError:
        return ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="*", help="experiment names (see --list)")
    p.add_argument("--all", action="store_true", help="every experiment, including those that need Gurobi")
    p.add_argument("--no-gurobi", action="store_true", help="every MEW and ReCom experiment")
    p.add_argument("--mew-only", action="store_true", help="only the MEW experiments")
    p.add_argument("--list", action="store_true", help="show the experiments and rough sizes, then stop")
    p.add_argument("--states", default=",".join(STATES), help="comma-separated, default all six")
    p.add_argument("--jobs", type=int, default=os.cpu_count(), help="cores to use (default: all)")
    p.add_argument("--out", default="results", help="output folder")
    p.add_argument("--seed", type=int, default=1794, help="random seed (default 1794, the paper's)")
    p.add_argument("--smoke", action="store_true", help="tiny version of each run, on SC unless --states is given")
    p.add_argument("--smoke-steps", type=int, default=2000)
    p.add_argument("--fresh", action="store_true", help="delete previous output in --out first")
    p.add_argument("--update-every", type=float, default=60, help="seconds between progress reports")
    p.add_argument("--show-running", type=int, default=8, help="running jobs to show in each report")
    args = p.parse_args()
    args.out = os.path.abspath(args.out)

    states_given = any(a == "--states" or a.startswith("--states=") for a in sys.argv)
    states = [s.strip().upper() for s in args.states.split(",")]
    if args.smoke and not states_given:
        states = ["SC"]
    bad = set(states) - set(STATES)
    if bad:
        p.error(f"--states takes paper states only ({','.join(STATES)}); for your own state use the mew command")

    names = {e.name: e for e in EXPERIMENTS}
    unknown = [n for n in args.experiments if n not in names]
    if unknown:
        p.error(f"unknown experiment {unknown[0]}; see --list")
    if args.experiments:
        chosen = [names[n] for n in args.experiments]
    elif args.all:
        chosen = EXPERIMENTS
    elif args.no_gurobi:
        chosen = [e for e in EXPERIMENTS if e.tier != "gurobi"]
    elif args.mew_only:
        chosen = [e for e in EXPERIMENTS if e.tier == "mew"]
    elif args.list:
        chosen = EXPERIMENTS
    else:
        p.error("choose --all, --no-gurobi, --mew-only, or name an experiment (see --list)")

    jobs = []
    seen = set()
    for e in chosen:
        for s in states:
            for j in e.build(args, s):
                if j.id not in seen:
                    seen.add(j.id)
                    jobs.append(j)
    # A dependency that was not selected must still run.
    if any(e.name == "multimember-pipeline" for e in chosen) and "GA" in states:
        for j in multimember(args, "GA"):
            if j.id not in seen:
                seen.add(j.id)
                jobs.insert(0, j)

    if args.list:
        print(f"{'experiment':<26}{'needs':<9}{'runs':>6}{'cores':>7}{'core-hours':>12}  paper")
        grand = 0.0
        for e in chosen:
            mine = [j for s in states for j in e.build(args, s)]
            hours = sum(j.hours * j.cores for j in mine)
            grand += hours
            runs = sum(j.runs for j in mine)
            cores = max((j.cores for j in mine), default=0)
            print(f"{e.name:<26}{e.tier:<9}{runs:>6}{cores:>7}{hours:>12.0f}  {e.where}")
        print(f"\nruns: independent results (chains, trials or samples) over all states. cores: per process.")
        print(f"Total about {grand:.0f} core-hours (rough; times come from a 96-core 3.6GHz machine).")
        return 0

    if not os.path.exists(MEW):
        sys.exit("Build the engine first: cargo build --release")
    if args.fresh and os.path.isdir(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "command.json"), "w") as f:
        json.dump({"argv": sys.argv, "time": time.ctime()}, f)
    return run(args, jobs)


if __name__ == "__main__":
    sys.exit(main())
