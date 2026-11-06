# Vendored from Shahmizad & Buchanan

`cluster.py` and `separation.py`, copied verbatim (no modifications) from
https://github.com/maralshahmizad/Political-Districting-to-Minimize-County-Splits
(commit at time of copy: 2026-09-10), the code release for "Political
districting to minimize county splits" (Shahmizad & Buchanan).

Used here for the "Cluster" step (`max_county_clustering_via_hess` /
`max_cluster_main`) of our county-splits experiment. Originally, we replaced their whole
"Sketch + Detail" second stage with our own MEW/SA driver
(`splits_cluster.rs`) -- that's still the project's main splits-only method,
but **not actually the same problem their own Detail solves** (see below).

`sketch.py` and `detail.py` come from the same repository, also
verbatim -- their REAL second stage, for a genuine head-to-head comparison
against `splits_cluster.rs`'s MEW-based replacement, not just against the
`k_j-1` naive target. Two real, separate MIPs, not one "Detail" step:

- **Sketch** (county-level): decides exactly which district(s) each county
  in a cluster is split across. `m.addConstr(gp.quicksum(s) == k-1)` is a
  **hard equality** -- Sketch is *forced* to produce exactly `k_j-1` splits
  for a `k_j`-district cluster, not merely bounded by it. Objective: first
  maximize preserved (uncut) edges, then minimize sum-of-squares of how
  many counties each district touches (a tiebreak, not literally
  minimizing splits -- that's already fixed by the equality above).
- **Detail** (tract/block-level in their paper; precinct-level here, our
  finest available unit): assigns actual geographic units to districts,
  but *only* within whatever split pattern Sketch already fixed
  (`county_geoid_support` pre-restricts legal (unit, district) pairs).
  Objective is a population-weighted, iteratively-refined k-means-style
  distance-to-centroid cost (compactness, not splits). Contiguity: a cheap
  DAG relaxation first, falling back to a full separator-based lazy-
  constraint model (`separation.py`) if that fails.

**Because Sketch's split count is fixed by construction, this project's own
Cluster+MEW-Detail design (`splits_cluster.rs`) is not solving the same
problem as their real Sketch+Detail** -- ours searches split pattern *and*
geography jointly and freely within a cluster (no Sketch stage at all), so
any case where MEW's result beats `k_j-1` reflects that extra freedom, not
MEW out-searching their actual Detail MIP on an identical instance. See
`scripts/run_sketch_detail.py`, which runs their real pipeline end-to-end
on our own data for the direct comparison.

No LICENSE file is present in the source repo (default all-rights-reserved
applies) -- this is fine for internal research/comparison use with
attribution as done here, but worth resolving directly with the authors
before this repo (or any artifact derived from it) is ever made public.

**`util.py` and `number_of_districts.py` also vendored (same repo/commit)**,
verbatim -- pure import-time dependencies of `detail.py` (`from util import
...`, and `util.py` itself does `from number_of_districts import *`). Their
functions (`update_attributes`, `get_k_L_U`, `get_epsg`, the `states` EPSG
lookup dict) aren't called directly by `run_sketch_detail.py` -- it builds
`TOTPOP`/`GEOID20`/`X`/`Y` itself from our own data, using the same EPSG
codes `util.py`'s `states` dict provides -- but the module-level import in
`detail.py` needs them present to load at all.
