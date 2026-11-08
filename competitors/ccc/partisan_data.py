# Added for simulated_MEWing in 2026: loads this repository's dual graphs for CCC.
# Licensed under the GNU General Public License v3; see LICENSE in this folder.
import json
import math
import networkx as nx
from networkx.readwrite import json_graph


def _sanitize(v):
    """See the Comparison methods section of README.md."""
    if isinstance(v, float) and math.isnan(v):
        return 0.0
    return v


def _fixup_discontiguities(G, county_col):
    """Bridge every graph component beyond the largest into the main
    component, via edges to a spread sample of same-county nodes, generic
    across all states, not CA-specific. Mirrors `graph.rs`'s
    `fixup_discontiguities` (Rust) and `prepare_state_data.py`'s
    `_fixup_discontiguities` (gerrypy_daniel SHP), both of which hit the
    identical issue on this same `ca.json` (9 small components, 11 nodes
    total -- real offshore islands/harbor slivers never adjacency-connected
    to the mainland in this source file).

    **This bridging is not, on its own, what actually stops `carve.py`
    from crashing** -- three versions of it (one fixed anchor, one
    same-county node, then this spread sample) all still hit `carve.py`'s
    "remaining subgraph is connected" assertion at various district counts,
    because that check can only ever be as robust as whichever specific
    edges happen to still connect an island at the moment it fires, and
    Carve's own lazy-cut complement-contiguity mechanism can't retroactively
    repair a remainder that was *already* disconnected before a given
    solve started (see `carve.py`'s `carving_heuristic` docstring for the
    actual fix -- treating a disconnected result as a failed attempt to
    discard and retry, the same way SHP already does, rather than a fatal
    assert). This bridging just keeps the *initial* graph connected and the
    islands geographically sensible (same-county, not an arbitrary distant
    node) -- necessary but not sufficient on its own."""
    MAX_BRIDGES_PER_COUNTY = 25
    components = list(nx.connected_components(G))
    if len(components) <= 1:
        return
    components.sort(key=len, reverse=True)
    largest = components[0]
    by_county = {}
    for i in largest:
        c = G.nodes[i].get(county_col)
        by_county.setdefault(c, []).append(i)
    fallback_anchor = next(iter(largest))
    total_bridge_edges = 0
    for comp in components[1:]:
        sample = next(iter(comp))
        county = G.nodes[sample].get(county_col)
        county_nodes = by_county.get(county)
        if county_nodes:
            stride = max(1, len(county_nodes) // MAX_BRIDGES_PER_COUNTY)
            targets = county_nodes[::stride][:MAX_BRIDGES_PER_COUNTY]
        else:
            targets = [fallback_anchor]
        for node in comp:
            for target in targets:
                G.add_edge(target, node, shared_perim=0.0)
                total_bridge_edges += 1
    print(f"  Bridged {len(components) - 1} disconnected component(s) "
          f"({sum(len(c) for c in components[1:])} nodes total) into the main graph "
          f"via {total_bridge_edges} edges to every same-county node.")

def load_state_graph(json_path, k, epsilon, d_col, r_col, target_party,
                     population_col='TOTPOP', county_col=None, rescale_distance=False):
    with open(json_path) as f:
        data = json.load(f)
    G = json_graph.adjacency_graph(data)
    _fixup_discontiguities(G, county_col)

    assert target_party in {'R', 'D'}
    target_col = r_col if target_party == 'R' else d_col
    other_col = d_col if target_party == 'R' else r_col

    for i in G.nodes:
        n = G.nodes[i]
        n['TOTPOP'] = _sanitize(n[population_col])
        # 'area' has the same NaN-for-zero-population issue as TOTPOP above
        # (3/20799 CA nodes -- the same precincts that also have NaN
        # TOTPOP/null shapefile geometry) -- a NaN area would corrupt the
        # Polsby-Popper SOCP constraint the same way the units-rescale bug
        # did (see the rescale_distance note below).
        if 'area' in n:
            n['area'] = _sanitize(n['area'])

        # GEOID20 is only ever sliced [0:5] elsewhere in this codebase to
        # group precincts by county -- any unique-per-county 5+ char string
        # works, so this doesn't need to be a real census GEOID.
        county = n.get(county_col, '00000') if county_col else '00000'
        n['GEOID20'] = str(county).zfill(5)

        if 'boundary_perim' not in n:
            n['boundary_perim'] = 0.0

        n['VAP'] = _sanitize(n.get(target_col, 0.0)) + _sanitize(n.get(other_col, 0.0))
        n['MVAP'] = _sanitize(n.get(target_col, 0.0))

    if rescale_distance:
        ht = 100000
        for i in G.nodes:
            G.nodes[i]['area'] /= (ht * ht)
            if G.nodes[i]['boundary_node']:
                G.nodes[i]['boundary_perim'] /= ht
        for u, v in G.edges:
            G.edges[u, v]['shared_perim'] /= ht

    total_pop = sum(G.nodes[i]['TOTPOP'] for i in G.nodes)
    ideal = total_pop / k
    G._k = k
    G._L = ideal * (1 - epsilon)
    G._U = ideal * (1 + epsilon)

    return G
