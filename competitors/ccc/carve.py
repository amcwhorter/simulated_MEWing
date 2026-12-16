# Modified for simulated_MEWing in 2026: adds a partisan vote-share mode, a minimum split count, recovery when the remaining region is disconnected, and a log of every solve.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
import networkx as nx
from district import build_single_district_mip
import solve_log
from coarsen import subgraph, graph_coarsen_by_county

# Repeatedly carve majority-minority districts from the graph, as able.
#
def carving_heuristic(G, minority, complement_contiguity='cut', complement_compactness=False, deviation_penalty=0.0,
                      mvap_lower=0.5, mvap_upper=1.0, mvap_excess_penalty=0.001, polsby_popper_cutoff=0.125, verbose=False,
                      time_limit=3600, max_num_split=2, min_num_split=0, score_type='polsby_popper'):
    assert score_type in {'polsby_popper', 'avg_polsby_popper', 'schwartzberg'}

    districts = list()
    unassigned_nodes = list(G.nodes)

    for num_split in range(min_num_split, max_num_split + 1):
        print(f"Seeking districts that split <= {num_split} counties.")

        for split_fips in get_ordering(G, num_split):
            print("Allowing to split:",split_fips)

            while len(districts) < G._k:
                
                # create coarsened graph instance
                S = subgraph(G, unassigned_nodes)
                H, coarsen_partition = graph_coarsen_by_county(S, granular_fips=split_fips)
                DH = nx.DiGraph(H)
                DH._L = G._L
                DH._U = G._U
                DH._CL = G._L * ( G._k - len(districts) - 1)
                DH._CU = G._U * ( G._k - len(districts) - 1)
                
                # build and solve MISOCP
                my_penalty = 1 / ( G._k - len(districts) - 1 ) if complement_compactness else 0
                m = build_single_district_mip(DH, contiguity='cut', complement_contiguity='cut',
                                              deviation_penalty=deviation_penalty, minority=minority, 
                                              mvap_lower=mvap_lower, mvap_upper=mvap_upper, 
                                              mvap_excess_penalty=mvap_excess_penalty,
                                              split_counties_limit=num_split,
                                              complement_compactness_penalty=my_penalty, verbose=verbose)

                m._z.UB = 1 / polsby_popper_cutoff
                solve_log.limit(m, time_limit)
                solve_log.optimize(m, m._callback)
                if m.solCount == 0:
                    break

                if minority is not None:
                    print(f"District {1+len(districts)} with {minority} VAP {round(100*m._mvap.x/m._vap.x,2)}% and Polsby-Popper score {round(1/m._z.x,2)}")
                else:
                    print(f"District {1+len(districts)} with Polsby-Popper score {round(1/m._z.x,2)} (no minority/partisan constraint)")

                district = list()
                for i in DH.nodes:
                    if m._x[i].x > 0.5:
                        district += coarsen_partition[i]
                new_unassigned_nodes = [ i for i in unassigned_nodes if i not in district ]

                # Carve's own MISOCP already tries to enforce complement-
                # contiguity itself, via a lazy-cut callback
                # (complement_contiguity='cut' above) -- but that callback
                # can only prevent *this* solve from introducing a *new*
                # split relative to whichever root it happens to pick; it
                # cannot detect or repair a remainder that was *already*
                # split into separate pieces before this solve even started
                # (from an earlier carve elsewhere, or -- confirmed directly
                # on CA -- a disconnected-island bridge edge getting
                # captured by a prior district). Three different graph-side
                # bridging fixes all still hit this exact case, at different
                # district counts each time, which is what pointed at this
                # being the real gap, not the bridging.
                #
                # SHP (gerrypy_daniel/optimize/generate.py) hits the
                # structurally identical situation constantly on the same
                # kind of data and never crashes: it checks connectivity of
                # every split result, discards the ones that fail
                # ("WARNING: PARTITION NOT CONNECTED", counted in its own
                # "Number of infeasible partitions" reporting), and moves
                # on. Do the same thing here instead of asserting: treat a
                # disconnecting solve as a failed attempt for this
                # split_fips (same as the solCount==0 case above), not a
                # fatal error -- discard it and move on to the next
                # split_fips/num_split combination, which usually carves a
                # different, still-valid district instead.
                if len(new_unassigned_nodes) > 1 and not nx.is_connected(G.subgraph(new_unassigned_nodes)):
                    print(f"  WARNING: this district would disconnect the remaining "
                          f"{len(new_unassigned_nodes)} unassigned nodes -- discarding it "
                          f"and moving on (not a fatal error).")
                    break

                districts.append(district)
                unassigned_nodes = new_unassigned_nodes

    return districts


# same idea, but without county coarsening/decomposition
#
def carving_heuristic_simple(G, minority, complement_contiguity='cut', complement_compactness=False, deviation_penalty=0.0, 
                             mvap_lower=0.5, mvap_upper=1.0, mvap_excess_penalty=0.001, polsby_popper_cutoff=0.125, verbose=False,
                             split_counties_limit=2):
    
    districts = list()
    unassigned_nodes = list(G.nodes)
    print(f"Seeking districts that split <= {split_counties_limit} counties.")

    while len(districts) < G._k:

        # create coarsened graph instance
        H = subgraph(G, unassigned_nodes)
        DH = nx.DiGraph(H)
        DH._L = G._L
        DH._U = G._U
        DH._CL = G._L * ( G._k - len(districts) - 1)
        DH._CU = G._U * ( G._k - len(districts) - 1)

        # build and solve MISOCP
        my_penalty = 1 / ( G._k - len(districts) - 1 ) if complement_compactness else 0
        m = build_single_district_mip(DH, contiguity='cut', complement_contiguity='cut',
                                      deviation_penalty=deviation_penalty, minority=minority, 
                                      mvap_lower=mvap_lower, mvap_upper=mvap_upper, 
                                      mvap_excess_penalty=mvap_excess_penalty,
                                      split_counties_limit=split_counties_limit,
                                      complement_compactness_penalty=my_penalty, verbose=verbose)

        m._z.UB = 1 / polsby_popper_cutoff
        m.Params.TimeLimit = 3600
        m.optimize(m._callback)
        if m.solCount == 0:
            break

        print(f"District {1+len(districts)} with {minority} VAP {round(100*m._mvap.x/m._vap.x,2)}% and Polsby-Popper score {round(1/m._z.x,2)}")

        district = [ i for i in DH.nodes if m._x[i].x > 0.5 ]
        districts.append(district)
        unassigned_nodes = [ i for i in unassigned_nodes if i not in district ]
        assert len(unassigned_nodes)<=1 or nx.is_connected(G.subgraph(unassigned_nodes)), "Remaining subgraph is disconnected."
             
    return districts


# two helper functions for get_ordering()
def sort_by_second(val):
    return val[1]

def fips_edge(G, i, j):
    fi = G.nodes[i]['GEOID20'][0:5]
    fj = G.nodes[j]['GEOID20'][0:5]
    return ( min(fi, fj), max(fi, fj) )

# Connected subsets of exactly `size` counties in the county-adjacency
# graph CG, via level-by-level frontier expansion (start from every
# singleton, grow by one adjacent county at a time). Deduped by frozenset
# at EVERY level (not just at the target size), so this stays polynomial
# rather than re-exploring the same partial set via every possible
# expansion order -- the naive "dedupe only at the leaf" version blows up
# combinatorially even for small county counts. Fine for small-county
# states (SC: 46); not intended for TX-scale (254) without a tighter bound.
def _connected_county_subsets(CG, size):
    level = { frozenset([n]): frozenset(CG.neighbors(n)) for n in CG.nodes }
    for _ in range(size - 1):
        next_level = {}
        for current, frontier in level.items():
            for nxt in frontier:
                new_set = frozenset(current | {nxt})
                if new_set in next_level:
                    continue
                new_frontier = frozenset((frontier | set(CG.neighbors(nxt))) - new_set)
                next_level[new_set] = new_frontier
        level = next_level
    return list(level.keys())

def _county_adjacency_graph(G):
    CG = nx.Graph()
    for i in G.nodes:
        CG.add_node(G.nodes[i]['GEOID20'][0:5])
    for i, j in G.edges:
        fi = G.nodes[i]['GEOID20'][0:5]
        fj = G.nodes[j]['GEOID20'][0:5]
        if fi != fj:
            CG.add_edge(fi, fj)
    return CG

# by default, sort counties (or adjacent county groups) from smallest pop to largest pop
def get_ordering(G, num):
    if num==0:
        return list()

    fips_pop = { G.nodes[i]['GEOID20'][0:5] : 0 for i in G.nodes }
    for i in G.nodes:
        f = G.nodes[i]['GEOID20'][0:5]
        fips_pop[f] += G.nodes[i]['TOTPOP']

    if num==1:
        fips_pop_combos = [ ( [f], fips_pop[f] ) for f in fips_pop.keys() ]
    elif num==2:
        fips_edges = { fips_edge(G,i,j) for i,j in G.edges if G.nodes[i]['GEOID20'][0:5] != G.nodes[j]['GEOID20'][0:5] }
        fips_pop_combos = [ ( [f1,f2], fips_pop[f1]+fips_pop[f2] ) for (f1,f2) in fips_edges ]
    else:
        # num >= 3: not in the paper's own design (they only ever go up to
        # 2) -- genuine extension, enumerating connected groups of `num`
        # counties via the county-adjacency graph.
        CG = _county_adjacency_graph(G)
        combos = _connected_county_subsets(CG, num)
        fips_pop_combos = [ (list(c), sum(fips_pop[f] for f in c)) for c in combos ]

    fips_pop_combos.sort( key=sort_by_second )
    return [ f for (f,pop) in fips_pop_combos ]
