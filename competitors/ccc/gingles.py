# Modified for simulated_MEWing in 2026: passes the partisan threshold through and adds a checkpoint, and labels solves by phase.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
import json
from carve import carving_heuristic
from complete import recursive_bipartition_heuristic
from cleanup import mip_local_search
from metrics import report_metrics
import solve_log

# All three phases in one function!
# 1. Carve
# 2. Complete
# 3. Cleanup

def gingles(G, minority, mvap_lower=0.5, mvap_upper=1.0, mvap_excess_penalty=0.001,
            polsby_popper_cutoff=0.125, complement_compactness=False, deviation_penalty=0.0, h=1, preserve_splits=True,
            carve_time_limit=3600, checkpoint_path=None, max_num_split=2, min_num_split=0):

    if checkpoint_path is not None:
        try:
            with open(checkpoint_path) as f:
                complete_plan = json.load(f)  # list of lists, matching Carve/Complete's own output type
            print(f"Loaded pre-Cleanup checkpoint from {checkpoint_path} "
                  f"({len(complete_plan)} districts) -- skipping Carve+Complete.")
        except FileNotFoundError:
            complete_plan = None
    else:
        complete_plan = None

    if complete_plan is None:
        # Phase 1: carve Gingles districts
        solve_log.set_stage("carve")
        gingles_districts = carving_heuristic(G, minority, mvap_lower=mvap_lower, mvap_upper=mvap_upper,
                                              mvap_excess_penalty=mvap_excess_penalty, polsby_popper_cutoff=polsby_popper_cutoff,
                                              complement_compactness=complement_compactness, deviation_penalty=deviation_penalty,
                                              time_limit=carve_time_limit, max_num_split=max_num_split, min_num_split=min_num_split)
        print(f"Finished carving off {len(gingles_districts)} Gingles districts.")

        # Phase 2: complete the plan
        solve_log.set_stage("complete")
        complete_plan = recursive_bipartition_heuristic(G, gingles_districts=gingles_districts)
        print("\nFor completed plan:")
        report_metrics(G, complete_plan, minority, mvap_lower=mvap_lower)

        if checkpoint_path is not None:
            with open(checkpoint_path, "w") as f:
                json.dump([list(district) for district in complete_plan], f)
            print(f"Saved pre-Cleanup checkpoint ({len(complete_plan)} districts) to {checkpoint_path}.")

    # Phase 3: cleanup the plan
    solve_log.set_stage("cleanup")
    cleaned_plan = complete_plan.copy()
    for hops in range(1,h+1):
        cleaned_plan = mip_local_search(G, cleaned_plan, minority=minority, mvap_lower=mvap_lower, h=hops, preserve_splits=preserve_splits)
        print(f"\nFor cleaned plan ({hops} hops):")
        report_metrics(G, cleaned_plan, minority, mvap_lower=mvap_lower)

    return cleaned_plan
