# Added for simulated_MEWing in 2026: one time limit for every Gurobi solve, and a log of every solve.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
"""With time limits off (--no-time-limits), every solve runs to optimality or a
proof of infeasibility, so a run depends only on the model, the thread count
and the Gurobi version, not on how busy the machine is."""
import json
import time

TIME_LIMITS = True
SECONDS = None  # --time-limit: one limit for every solve, replacing the defaults
STAGE = "setup"
SOLVES = []


def set_stage(name):
    global STAGE
    STAGE = name


def limit(m, seconds):
    """Set a TimeLimit unless time limits are turned off."""
    if TIME_LIMITS:
        m.Params.TimeLimit = SECONDS or seconds


def optimize(m, callback=None):
    t0 = time.time()
    if callback is None:
        m.optimize()
    else:
        m.optimize(callback)
    SOLVES.append(dict(stage=STAGE, gurobi_seconds=round(m.Runtime, 3), wall_seconds=round(time.time() - t0, 3),
                       status=m.Status, sol_count=m.SolCount))
    if m.Status == 9:
        print(f"TIME LIMIT hit in {STAGE} after {m.Runtime:.0f}s, solutions found: {m.SolCount}", flush=True)


def summary():
    stages = {}
    for s in SOLVES:
        d = stages.setdefault(s["stage"], dict(solves=0, gurobi_seconds=0.0, time_limit_hits=0))
        d["solves"] += 1
        d["gurobi_seconds"] = round(d["gurobi_seconds"] + s["gurobi_seconds"], 3)
        d["time_limit_hits"] += s["status"] == 9
    return stages


def write(path, total_seconds):
    with open(path, "w") as f:
        json.dump(dict(time_limits=TIME_LIMITS, seconds_per_solve=SECONDS, total_wall_seconds=round(total_seconds, 3),
                       stages=summary(), solves=SOLVES), f, indent=1)


def timing_line(total_seconds):
    parts = [f"{k}_seconds={v['gurobi_seconds']:.1f}" for k, v in summary().items()]
    hits = sum(v["time_limit_hits"] for v in summary().values())
    return f"TIMING total_seconds={total_seconds:.1f} solves={len(SOLVES)} time_limit_hits={hits} " + " ".join(parts)
