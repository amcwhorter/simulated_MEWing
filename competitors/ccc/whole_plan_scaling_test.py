# Added for simulated_MEWing in 2026: runs the exact whole-plan programs on precinct graphs.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
"""Does the paper's own EXACT whole-plan compactness MIP (mip.py/mip_objective.py/mip_contiguity.py, the machinery county_main.py drives at 'county'/'tract' level only -- see county_main.py's `level_args = ['county','tract']`) actually run at real precinct/VTD resolution?"""

import argparse
import json
import math
import os
import os
import sys

_DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
import time

sys.path.append(".")
import gurobipy as gp
from gurobipy import GRB
import networkx as nx

import mip
import mip_contiguity
import mip_fixing
import mip_objective
import ordering
from partisan_data import load_state_graph

STATE_CONFIGS = {
    "SC": dict(
        json_path=os.path.join(_DATA, "SC/SC_Processed_Precincts.json"),
        k=7, d_col="G24PREDHAR", r_col="G24PRERTRU", target_party="R",
        population_col="population", county_col="COUNTYFP",
    ),
    "CO": dict(
        json_path=os.path.join(_DATA, "CO/co.json"),
        k=8, d_col="PRE20D", r_col="PRE20R", target_party="D",
        population_col="TOTPOP", county_col="COUNTYFP20",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("state", choices=STATE_CONFIGS.keys())
    p.add_argument("--objective", choices=["invpp", "avepp", "schwartzb", "cut"], default="invpp",
                    help="invpp = plain SOCP avg-inverse-PP (cleanest SOCP scaling test, no binary "
                         "expansion); avepp/schwartzb add a 20-digit-per-district binary "
                         "expansion on top, so they can only be harder, never easier, than invpp. "
                         "cut = mip_objective.add_cut_edges_objective, a PURE LINEAR objective "
                         "(minimize sum(is_cut), no SOCP/quadratic constraints, no binary expansion "
                         "at all) -- structurally the simplest of the four, worth testing "
                         "separately since Gurobi's MIP solver is generally far more mature/scalable "
                         "on pure-ILP problems than on MISOCP ones, independent of what's being "
                         "optimized.")
    p.add_argument("--timelimit", type=float, default=3600.0,
                    help="Gurobi TimeLimit in seconds, matching county_main.py's own default.")
    p.add_argument("--epsilon", type=float, default=0.05,
                    help="Population-balance tolerance -- 0.05 matches this project's own "
                         "standard everywhere else (MEW, CCC, SHP), not the paper's own tighter "
                         "1 pct (county_main.py's dev=0.01) or 0.5 pct congressional convention.")
    p.add_argument("--contiguity", choices=["lcut", "scf"], default="lcut",
                    help="lcut = lazy Fischetti-separator cuts (county_main.py's default-shaped "
                         "choice, adds constraints only as needed during B&B); scf = single-"
                         "commodity flow (all constraints up front).")
    p.add_argument("--mipgap", type=float, default=0.00,
                    help="Relative MIP optimality gap Gurobi will accept before stopping early "
                         "(0.00 = must prove exact optimality, county_main.py's own default -- "
                         "for a small-integer objective like cut-edge count, even a 'loose' "
                         "relative gap like 0.05 is still a tight absolute tolerance, e.g. +-2 "
                         "edges out of a ~40-edge bound).")
    p.add_argument("--out", default=None, help="JSON result file (default: <state>_<objective>_scaling.json)")
    args = p.parse_args()

    cfg = STATE_CONFIGS[args.state]
    out_path = args.out or f"{args.state}_{args.objective}_scaling.json"

    result = {"state": args.state, "objective": args.objective, "contiguity": args.contiguity,
              "timelimit": args.timelimit, "epsilon": args.epsilon}

    t0 = time.time()
    print(f"[{args.state}] loading real precinct-level graph...", flush=True)
    G = load_state_graph(
        cfg["json_path"], k=cfg["k"], epsilon=args.epsilon,
        d_col=cfg["d_col"], r_col=cfg["r_col"], target_party=cfg["target_party"],
        population_col=cfg["population_col"], county_col=cfg["county_col"],
        rescale_distance=False,
    )
    assert nx.is_connected(G), "graph must be connected for the exact MIP's contiguity model"

    k, L, U = G._k, G._L, G._U
    G = nx.convert_node_labels_to_integers(G, first_label=0)
    G._k, G._L, G._U = k, L, U
    n, m_edges = G.number_of_nodes(), G.number_of_edges()
    print(f"[{args.state}] n={n} nodes, m={m_edges} edges, k={G._k}, "
          f"L={G._L:.0f}, U={G._U:.0f}  (precinct/VTD level -- county_main.py's own "
          f"`level_args` only ever supports 'county'/'tract', never this)", flush=True)
    result.update(n=n, m=m_edges, k=G._k, L=G._L, U=G._U)

    DG = nx.DiGraph(G)
    DG._k, DG._L, DG._U = G._k, G._L, G._U

    print(f"[{args.state}] building base assignment MIP (x[i,j], r[i,j], y[u,v,j] "
          f"for n={n}, m={m_edges}, k={DG._k})...", flush=True)
    mip_build_t0 = time.time()
    model = mip.build_base_mip(DG)
    n_bin_base = n * DG._k * 2 + m_edges * DG._k  # x + r + y
    print(f"[{args.state}] base MIP built in {time.time()-mip_build_t0:.1f}s -- "
          f"{model.NumVars} vars / {model.NumConstrs} constrs before objective/contiguity/"
          f"symmetry/fixing (x+r+y alone = {n_bin_base} binaries -- for comparison, CCC's own "
          f"single-district MISOCP, which does scale, has one district's worth of these vars, "
          f"not k districts' worth all at once)", flush=True)

    print(f"[{args.state}] adding {args.objective} objective...", flush=True)
    if args.objective == "invpp":
        mip_objective.add_inverse_Polsby_Popper_objective(model, DG)
    elif args.objective == "avepp":
        mip_objective.add_average_Polsby_Popper_objective(model, DG)
    elif args.objective == "schwartzb":
        mip_objective.add_average_Schwartzberg_objective(model, DG)
    else:
        mip_objective.add_cut_edges_objective(model, DG)

    print(f"[{args.state}] solving max-B problem for vertex ordering...", flush=True)
    B, B_time = ordering.solve_maxB_problem(DG)
    print(f"[{args.state}] max-B: |B|={len(B)} in {B_time:.1f}s", flush=True)
    DG._ordering = ordering.find_ordering(DG, B)

    print(f"[{args.state}] adding {args.contiguity} contiguity...", flush=True)
    if args.contiguity == "lcut":
        model._DG = DG
        model.Params.LazyConstraints = 1
        model._callback = mip_contiguity.lcut_callback
        model._numCallbacks = 0
        model._numLazyCuts = 0
    else:
        mip_contiguity.add_scf_constraints(model, DG)
        model._callback = None

    print(f"[{args.state}] adding partitioning-orbitope symmetry-handling constraints...", flush=True)
    mip.add_partitioning_orbitope_constraints(model, DG)

    print(f"[{args.state}] doing variable fixing (diagonal/L/U/cut-edge)...", flush=True)
    mip_fixing.do_variable_fixing(model, DG)

    model.update()
    print(f"[{args.state}] FULL MODEL, pre-solve: {model.NumVars} vars "
          f"({model.NumBinVars} binary), {model.NumConstrs} constrs, "
          f"{model.NumQConstrs} quadratic/SOC constrs. Build+setup time: "
          f"{time.time()-t0:.1f}s", flush=True)
    result.update(setup_time=time.time() - t0, num_vars=model.NumVars,
                  num_bin_vars=model.NumBinVars, num_constrs=model.NumConstrs,
                  num_qconstrs=model.NumQConstrs)

    model.Params.Method = 3       # concurrent, matching county_main.py
    model.Params.TimeLimit = args.timelimit
    model.Params.MIPGap = args.mipgap
    model.Params.IntFeasTol = 1.e-7
    model.Params.FeasibilityTol = 1.e-7

    print(f"[{args.state}] optimizing (TimeLimit={args.timelimit}s)...", flush=True)
    solve_t0 = time.time()
    model.optimize(model._callback)
    solve_time = time.time() - solve_t0

    result.update(
        solve_time=solve_time,
        gurobi_status=int(model.status),
        node_count=model.NodeCount,
        sol_count=model.SolCount,
        num_callbacks=getattr(model, "_numCallbacks", None),
        num_lazy_cuts=getattr(model, "_numLazyCuts", None),
    )

    if model.SolCount > 0:
        result["obj_val"] = model.objVal
        result["obj_bound"] = model.objBound
        result["mip_gap"] = model.MIPGap
        print(f"[{args.state}] FOUND a feasible solution: obj={model.objVal:.4f}, "
              f"bound={model.objBound:.4f}, gap={model.MIPGap*100:.2f}%, "
              f"nodes={model.NodeCount:.0f}, solve_time={solve_time:.1f}s", flush=True)
    else:
        result["obj_val"] = None
        result["obj_bound"] = model.objBound if model.status != GRB.INFEASIBLE else None
        print(f"[{args.state}] NO feasible solution found within {args.timelimit}s "
              f"(status={model.status}, nodes={model.NodeCount:.0f}, bound="
              f"{result['obj_bound']})", flush=True)

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{args.state}] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
