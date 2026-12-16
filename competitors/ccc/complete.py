# Modified for simulated_MEWing in 2026: handles plans that Carve already finished, and logs every solve.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
import math
import networkx as nx
from district import build_single_district_mip
import solve_log

# Repeatedly bipartition the state into (nearly) equal size halves.
# Continue until each part is a district.
# In each iteration, try to split at most one county.
# For speed, use cut edges objective. This also promotes contiguity in lower-level subproblems.
# We fix the gingles_districts and apply the algorithm to the rest of the state.
# 
def recursive_bipartition_heuristic(G, gingles_districts=list()):
    
    assigned_nodes = [ i for j in range(len(gingles_districts)) for i in gingles_districts[j] ]
    unassigned_nodes = [ i for i in G.nodes if i not in assigned_nodes ]

    # Carve can now claim ALL k districts on its own when there's no
    # partisan/minority constraint limiting it (a compact district is much
    # easier to find repeatedly than a compact-AND-safe one) -- confirmed
    # directly: CO's --no-partisan run carved 8/8, GA's carved 13/14. When
    # that happens there's nothing for Complete to make *new* districts
    # from (the original code still pushed a size-0 cluster onto the work
    # queue and tried to bipartition it, crashing -- build_single_district_mip
    # divides by DG._L+DG._U+DG._CL+DG._CU, all zero for a 0-sized cluster).
    #
    # But Carve reaching k districts does NOT guarantee `unassigned_nodes`
    # is actually empty -- Carve's own loop just stops once it has k
    # districts, whichever nodes happen to be left over at that exact
    # moment are never revisited. In the partisan-constrained runs this
    # never mattered (Complete always ran anyway and its own
    # `unassigned_nodes` computation transparently absorbed them), but with
    # no partisan constraint Carve reaches k far more often, exposing this
    # for the first time: confirmed directly on CO (Carve claims 8/8, but a
    # real node -- 1123 of 3215 -- was left in neither `gingles_districts`
    # nor any district, causing a downstream KeyError in polsby_popper's
    # `label[v]` lookup, since `label` is built only from the returned
    # districts). Fix: if there's nothing left for Complete to build new
    # districts from, absorb any genuinely-leftover nodes into an adjacent
    # already-claimed district (BFS over the leftover set, attaching each
    # to whichever claimed district a neighboring node belongs to) instead
    # of silently dropping them.
    if len(unassigned_nodes) == 0 or G._k - len(gingles_districts) <= 0:
        if len(unassigned_nodes) > 0:
            print(f"Carve produced all k districts but left {len(unassigned_nodes)} "
                  f"node(s) unassigned -- absorbing into adjacent districts.")
            districts = [list(d) for d in gingles_districts]
            node_to_district = {i: j for j, d in enumerate(districts) for i in d}
            remaining = set(unassigned_nodes)
            while remaining:
                progressed = False
                for i in list(remaining):
                    for nbr in G.neighbors(i):
                        if nbr in node_to_district:
                            j = node_to_district[nbr]
                            districts[j].append(i)
                            node_to_district[i] = j
                            remaining.discard(i)
                            progressed = True
                            break
                if not progressed:
                    # Isolated leftover node(s) with no claimed neighbor yet
                    # (shouldn't happen on a connected graph once at least
                    # one other leftover node nearby has been absorbed) --
                    # fall back to the first district rather than looping
                    # forever.
                    i = next(iter(remaining))
                    districts[0].append(i)
                    node_to_district[i] = 0
                    remaining.discard(i)
            return districts
        print("Carve already produced all k districts -- nothing for Complete to do.")
        return gingles_districts.copy()

    clusters = [ unassigned_nodes ]
    sizes = [ G._k - len(gingles_districts) ]
    districts = gingles_districts.copy()
    num_multidistricts = 0
    DG = nx.DiGraph(G)

    while len(sizes) > 0:

        # pick a cluster
        cluster = clusters.pop()
        size = sizes.pop()

        if size == 1:
            districts.append(cluster)
            continue

        size1 = math.floor( size / 2 )
        size2 = math.ceil( size / 2 )

        DH = DG.subgraph(cluster)
        DH._L = size1 * G._L
        DH._U = size1 * G._U
        DH._CL = size2 * G._L
        DH._CU = size2 * G._U

        print("Using one split county, attempting to bipartition cluster into sizes:",size1,size2)

        # first, try to bipartition using 1 split county
        m = build_single_district_mip(DH, objective='cut_edges', split_counties_limit=1, deviation_penalty=0.001, verbose=False,
                                      contiguity='cut', complement_contiguity='cut', complement_balance=True)

        solve_log.limit(m, 3600)
        solve_log.optimize(m, m._callback)

        if m.solCount == 0:

            # otherwise, allow any number of split counties
            print("Without limiting splits, attempting to bipartition cluster")
            m = build_single_district_mip(DH, objective='cut_edges', deviation_penalty=0.001, verbose=False,
                                      contiguity='cut', complement_contiguity='cut', complement_balance=True)

            solve_log.limit(m, 3600)
            solve_log.optimize(m, m._callback)

            if m.solCount == 0:
                print("Unable to bipartition. Keeping as multidistrict of size =",size)
                districts.append(cluster)
                num_multidistricts += 1
                continue

        cluster1 = [ i for i in DH.nodes if m._x[i].x > 0.5 ]
        cluster2 = [ i for i in DH.nodes if m._x[i].x < 0.5 ]

        if size1 == 1:
            districts.append(cluster1)
        else:
            clusters.append(cluster1)
            sizes.append(size1)

        if size2 == 1:
            districts.append(cluster2)
        else:
            clusters.append(cluster2)
            sizes.append(size2)
            
    print(f"After recursive partitioning, we have {len(districts)} districts.")
    if num_multidistricts > 0:
        print(f"This includes {num_multidistricts} multidistricts.")
    return districts
