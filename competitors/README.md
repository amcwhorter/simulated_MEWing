# Comparison methods

Code from other research groups, adapted for this paper. Our MIT license does
not cover this folder. Credit and copyright stay with the original authors.

| Folder | Method | Source | License |
|---|---|---|---|
| `gerrypy/` | SHP, IP ReCom, ReCom short bursts, nested ReCom | [D-Brous/gerrypy_daniel](https://github.com/D-Brous/gerrypy_daniel) | none stated |
| `ccc/` | Carve-Complete-Cleanup, exact Polsby-Popper programs | [AustinLBuchanan/Polsby_Popper_optimization](https://github.com/AustinLBuchanan/Polsby_Popper_optimization) | GPLv3 (`ccc/LICENSE`) |
| `csd/` | Cluster, Sketch, Detail | Shahmizad & Buchanan, *Political districting to minimize county splits* | none stated |
| `mm_shp/` | Multimember SHP | [nikhgarg/gerrymandering_mmd](https://github.com/nikhgarg/gerrymandering_mmd) | none stated |

## What we changed

**All:** read this repository's `data/` folder, keep only what the paper uses,
and print a `RESULT` line that `repro.py` collects.

**`gerrypy/`:** safe-seat objective at 55%; `beta_reoptimize` now protects safe
seats as well as majorities; precinct centroids (`data/<ST>/centroids.csv`)
replace shapefiles; `experiments/mmd_recom.py` adds multimember ReCom;
`experiments/dcp_psd.py` adds the nested Define-Combine search.

**`ccc/`:** a `partisan` mode replaces the majority-minority constraint with a
vote-share constraint; Carve survives a disconnected remainder instead of
crashing; Complete handles plans Carve already finished; Cleanup handles
ambiguous multidistrict sizes; `run_cut_edges.py` and
`whole_plan_scaling_test.py` are new.

**`csd/`:** `run_max_cluster_main.py` and `run_sketch_detail.py` drive the
original `cluster.py`, `sketch.py` and `detail.py` on precinct graphs.
`clusterings/` holds Cluster's output at 5% tolerance, so `mew cluster-detail`
runs without Gurobi.

**`mm_shp/`:** root-node and branch-rollback fixes in `generate_multimember.py`;
`run_mm_shp.py` picks the plan with the most safe seats in each sampled tree.
Its `data/` folder holds the six states in that code's input format.

SHP, CCC, CSD and the upper bounds need a [Gurobi](https://www.gurobi.com)
license. Academic licenses are free.
