"""See the Comparison methods section of README.md."""

import json
import math
import os
import pickle
import sys
import argparse

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from shapely.geometry import Point

sys.path.append(".")
import constants
from data.config import StateConfig

# ── Repository data folder ──────────────────────────────────────────────────

REPO_DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data"))

# ── Per-state configuration ───────────────────────────────────────────────────
# json_rel: path relative to DSO_BASE/{state_dir}/
# fmt: "links" (source/target) or "adjacency" (list-of-adjacency-lists)
# geoid_fn: callable(node_dict, node_index) → str GEOID (used for stable sorting)
# dem_cols: dict mapping target column name → source column name in the JSON node
# election_cols: list of election column names to carry through as-is
# bounds: (lat_min, lat_max, lon_min, lon_max) for synthetic shapefile

def _geoid_from_vtd20(n, idx):
    """STATEFP20 + COUNTYFP20.zfill(3) + VTDST20"""
    return (
        str(n.get("STATEFP20", "00")).zfill(2)
        + str(n.get("COUNTYFP20", "000")).zfill(3)
        + str(n.get("VTDST20", ""))
    )

def _geoid_from_geoid20(n, idx):
    return str(n.get("GEOID20", idx)).zfill(11)

def _geoid_from_geoid18(n, idx):
    return str(n.get("GEOID18", idx)).zfill(11)

def _geoid_from_va(n, idx):
    """Virginia: state FIPS 51 + COUNTYFP20.zfill(3) + VTDST20"""
    return (
        "51"
        + str(n.get("COUNTYFP20", "000")).zfill(3)
        + str(n.get("VTDST20", str(idx).zfill(6)))
    )

def _geoid_from_mn(n, idx):
    """Minnesota: state FIPS 27 + COUNTYFIPS.zfill(3) + VTDID20"""
    return (
        "27"
        + str(n.get("COUNTYFIPS", "000")).zfill(3)
        + str(n.get("VTDID20", str(idx).zfill(6)))
    )

def _geoid_index(n, idx):
    """Fallback: zero-padded integer index."""
    return str(idx).zfill(7)


_STANDARD_DEMO_COLS = {
    "TOTPOP": "TOTPOP",
    "VAP": "VAP",
    "HVAP": "HVAP",
    "WVAP": "WVAP",
    "BVAP": "BVAP",
    "AMINVAP": "AMINVAP",
    "ASIANVAP": "ASIANVAP",
    "NHPIVAP": "NHPIVAP",
    "OTHERVAP": "OTHERVAP",
}

# Redistricting Data Hub "Processed Precincts" files (GA_Processed_Precincts,
# SC_Processed_Precincts) use a simplified race breakdown -- no
# AMINVAP/ASIANVAP/NHPIVAP/2MOREVAP columns exist in the source, so those
# default to 0 via `.get(src_col, 0)` in `_build_demographics_df`. Fine for
# the seats/safe-seats objective (majority-minority IPs aren't in scope for
# this comparison); revisit if a BVAP-style objective is ever run against
# these states.
_RDH_DEMO_COLS = {
    "TOTPOP": "population",
    "VAP": "population_vap",
    "BVAP": "NH_Black_VAP",
    "HVAP": "Hispanic_VAP",
    "WVAP": "NH_White_VAP",
    "OTHERVAP": "NH_Other_VAP",
}

STATE_CFG = {
    "GA": dict(
        json_abs_path=os.path.join(REPO_DATA, "GA/GA_Processed_Precincts.json"),
        fmt="adjacency_idkeyed",
        geoid_fn=lambda n, idx: str(n.get("id", idx)),
        demo_cols=_RDH_DEMO_COLS,
        election_cols=["G20PREDBID", "G20PRERTRU"],
        bounds=(30.3, 35.0, -85.6, -80.8),
    ),
    "SC": dict(
        json_abs_path=os.path.join(REPO_DATA, "SC/SC_Processed_Precincts.json"),
        fmt="adjacency_idkeyed",
        geoid_fn=lambda n, idx: str(n.get("id", idx)),
        demo_cols=_RDH_DEMO_COLS,
        election_cols=["G24PREDHAR", "G24PRERTRU"],
        bounds=(32.0, 35.2, -83.4, -78.5),
    ),
    "TX": dict(
        json_abs_path=os.path.join(REPO_DATA, "TX/tx.json"),
        fmt="adjacency",
        geoid_fn=lambda n, idx: str(n.get("PCTKEY18", idx)),
        demo_cols=_STANDARD_DEMO_COLS,
        election_cols=["PRE20D", "PRE20R"],
        bounds=(25.8, 36.6, -106.7, -93.5),
    ),
    # ── Democrat targets ────────────────────────────────────────────────────
    "CO": dict(
        state_dir="colorado",
        json_rel="Colorado/co.json",
        fmt="adjacency",
        geoid_fn=_geoid_from_vtd20,
        demo_cols=_STANDARD_DEMO_COLS,
        election_cols=["PRE20D", "PRE20R"],
        bounds=(37.0, 41.0, -109.1, -102.0),
    ),
    "IL": dict(
        json_abs_path=os.path.join(REPO_DATA, "IL/il.json"),
        fmt="adjacency",
        geoid_fn=_geoid_from_geoid20,
        demo_cols=_STANDARD_DEMO_COLS,
        election_cols=["PRE20D", "PRE20R"],
        bounds=(36.9, 42.5, -91.5, -87.0),
    ),
    "CA": dict(
        json_abs_path=os.path.join(REPO_DATA, "CA/ca.json"),
        fmt="adjacency",
        geoid_fn=lambda n, idx: str(n.get("SRPREC_KEY", idx)),
        demo_cols=_STANDARD_DEMO_COLS,
        election_cols=["PRE20D", "PRE20R"],
        bounds=(32.5, 42.0, -124.5, -114.0),
    ),
}


# ── Core helpers ──────────────────────────────────────────────────────────────

def _load_json(json_path):
    with open(json_path) as f:
        return json.load(f)


def _build_graph_links(data, sorted_pairs):
    """Build NetworkX graph from "links" format with optional reindexing."""
    old_to_new = {old: new for new, (old, _) in enumerate(sorted_pairs)}
    G = nx.Graph()
    G.add_nodes_from(range(len(data["nodes"])))
    seen = set()
    for link in data["links"]:
        u = old_to_new[link["source"]]
        v = old_to_new[link["target"]]
        if u != v and (u, v) not in seen and (v, u) not in seen:
            G.add_edge(u, v)
            seen.add((u, v))
    return G


def _build_graph_adjacency(data, sorted_pairs):
    """Build NetworkX graph from "adjacency" (list-of-lists) format."""
    old_to_new = {old: new for new, (old, _) in enumerate(sorted_pairs)}
    G = nx.Graph()
    G.add_nodes_from(range(len(data["nodes"])))
    seen = set()
    for old_id, nbr_list in enumerate(data["adjacency"]):
        u = old_to_new[old_id]
        for nbr in nbr_list:
            v = old_to_new[nbr["id"]]
            if u != v and (u, v) not in seen and (v, u) not in seen:
                G.add_edge(u, v)
                seen.add((u, v))
    return G


def _build_graph_adjacency_idkeyed(data, sorted_pairs):
    """Build NetworkX graph from "adjacency" format where node/neighbor
    "id" values are precinct-name strings (e.g. "0011B"), not array-position
    integers -- the Redistricting Data Hub "Processed Precincts" shape used
    by GA/SC's canonical data. Same idea as `_build_graph_adjacency`, but
    resolves neighbor ids through a string->original-index map first."""
    raw_id_to_old_idx = {n["id"]: i for i, n in enumerate(data["nodes"])}
    old_to_new = {old: new for new, (old, _) in enumerate(sorted_pairs)}
    G = nx.Graph()
    G.add_nodes_from(range(len(data["nodes"])))
    seen = set()
    for old_id, nbr_list in enumerate(data["adjacency"]):
        u = old_to_new[old_id]
        for nbr in nbr_list:
            v = old_to_new[raw_id_to_old_idx[nbr["id"]]]
            if u != v and (u, v) not in seen and (v, u) not in seen:
                G.add_edge(u, v)
                seen.add((u, v))
    return G


def _fixup_discontiguities(G, sorted_pairs):
    """Bridge every graph component beyond the largest to the largest with a
    plain edge, generic across all states (not CA-specific) -- mirrors
    `graph.rs`'s `fixup_discontiguities` on the Rust side, which fixed the
    identical issue for CA's `ca.json` (9 small components, 11 nodes total --
    real offshore islands/harbor slivers never adjacency-connected to the
    mainland in this source file; confirmed the same 10-component structure
    reproduces here). Unlike the Rust fix (which needed a zero-`shared_perim`
    bridge edge specifically to not distort Polsby-Popper), this graph has no
    edge-perimeter attribute at all -- SHP's compactness cost is population-
    distance-based (`lengths.npy`), not edge-based, so a plain unweighted
    edge is sufficient here. Left unfixed, algorithms assuming a single
    connected component (tree-splitting, IP contiguity constraints) could
    silently misbehave or error on a genuinely disconnected root region."""
    components = list(nx.connected_components(G))
    if len(components) <= 1:
        return
    components.sort(key=len, reverse=True)
    largest = components[0]
    anchor = next(iter(largest))
    for comp in components[1:]:
        bridge_node = next(iter(comp))
        G.add_edge(anchor, bridge_node)
    print(f"  Bridged {len(components) - 1} disconnected component(s) "
          f"({sum(len(c) for c in components[1:])} nodes total) into the main graph.")


def _build_sorted_pairs(nodes, geoid_fn):
    """Return list of (old_index, geoid) sorted by geoid."""
    pairs = [(i, geoid_fn(n, i)) for i, n in enumerate(nodes)]
    return sorted(pairs, key=lambda x: x[1])


def _sanitize_numeric(v):
    """Bare `NaN` tokens (valid for Python's own json.dump, not standard     JSON, and silently parsed by Python's json.load into float('nan') --     e.g."""
    if isinstance(v, float) and math.isnan(v):
        return 0
    return v


def _build_demographics_df(nodes, sorted_pairs, demo_cols, election_cols):
    """Build the pops_any_part.csv DataFrame from JSON nodes."""
    rows = []
    for new_id, (old_id, geoid) in enumerate(sorted_pairs):
        n = nodes[old_id]
        row = {"GEOID": geoid}
        for target_col, src_col in demo_cols.items():
            row[target_col] = _sanitize_numeric(n.get(src_col, 0))
        for ecol in election_cols:
            row[ecol] = _sanitize_numeric(n.get(ecol, 0))
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.rename(columns={"TOTPOP": "POP"})
    df["POCVAP"] = df["VAP"] - df["WVAP"]
    df = df.set_index("GEOID")
    return df


def _build_centroid_shapefile(state_code, sorted_pairs, shp_path):
    """SHP only ever uses precinct centroids, so data/<ST>/centroids.csv
    (EPSG:3078 metres, one row per JSON node) stands in for precinct polygons.
    The resulting distances match those from the original polygons."""
    df = pd.read_csv(os.path.join(REPO_DATA, state_code, "centroids.csv")).set_index("node")
    points = [Point(df.at[old_id, "x"], df.at[old_id, "y"]) for old_id, _ in sorted_pairs]
    gdf = gpd.GeoDataFrame({"GEOID20": [g for _, g in sorted_pairs]}, geometry=points, crs="EPSG:3078")
    os.makedirs(os.path.dirname(shp_path), exist_ok=True)
    gdf.to_file(shp_path)
    return gdf


def _build_lengths(gdf, lengths_path):
    gdf_proj = gdf.to_crs("EPSG:3078")
    pts = pd.DataFrame({"x": gdf_proj.centroid.x, "y": gdf_proj.centroid.y})
    lengths = squareform(pdist(pts))
    np.save(lengths_path, lengths)
    return lengths


# ── Main entry point ──────────────────────────────────────────────────────────

def prepare(state_code: str, year: int = 2020, force: bool = False):
    """Prepare all gerrypy cache files for the given state.

    Args:
        state_code: Two-letter state abbreviation, e.g. "GA".
        year: Census year label (default 2020).
        force: Re-build even if cached files already exist.
    """
    if state_code not in STATE_CFG:
        raise ValueError(
            f"Unknown state '{state_code}'. Available: {sorted(STATE_CFG)}"
        )

    cfg = STATE_CFG[state_code]
    sc = StateConfig(state_code, year, "vtd")
    opt_dir = os.path.join(constants.OPT_DATA_PATH, sc.get_dirname())
    shape_dir = os.path.join(constants.CENSUS_SHAPE_PATH, sc.get_dirname())
    demo_dir = os.path.join(constants.DEMO_DATA_PATH, sc.get_dirname())

    gpickle_path = os.path.join(opt_dir, "G.gpickle")
    lengths_path = os.path.join(opt_dir, "lengths.npy")
    csv_path = os.path.join(demo_dir, "pops_any_part.csv")
    shp_path = os.path.join(shape_dir, f"{state_code.lower()}_vtd_synth.shp")

    all_cached = all(os.path.exists(p) for p in [gpickle_path, lengths_path, csv_path, shp_path])
    if all_cached and not force:
        print(f"[{state_code}] All cache files already exist — skipping. "
              "Pass force=True to rebuild.")
        return

    # ── Locate the JSON file ─────────────────────────────────────────────────
    json_path = cfg["json_abs_path"]

    print(f"[{state_code}] Loading {json_path} …")
    data = _load_json(json_path)
    nodes = data["nodes"]

    # ── Sort nodes by GEOID ──────────────────────────────────────────────────
    sorted_pairs = _build_sorted_pairs(nodes, cfg["geoid_fn"])
    print(f"[{state_code}] {len(nodes)} nodes loaded.")

    # ── Adjacency graph ──────────────────────────────────────────────────────
    os.makedirs(opt_dir, exist_ok=True)
    if not os.path.exists(gpickle_path) or force:
        print(f"[{state_code}] Building adjacency graph …")
        if cfg["fmt"] == "links":
            G = _build_graph_links(data, sorted_pairs)
        elif cfg["fmt"] == "adjacency_idkeyed":
            G = _build_graph_adjacency_idkeyed(data, sorted_pairs)
        else:
            G = _build_graph_adjacency(data, sorted_pairs)
        _fixup_discontiguities(G, sorted_pairs)
        with open(gpickle_path, "wb") as f:
            pickle.dump(G, f)
        print(f"[{state_code}]   Saved {G.number_of_nodes()} nodes, "
              f"{G.number_of_edges()} edges → {gpickle_path}")
    else:
        print(f"[{state_code}] G.gpickle already exists — skipping.")

    # ── Demographics CSV ─────────────────────────────────────────────────────
    os.makedirs(demo_dir, exist_ok=True)
    if not os.path.exists(csv_path) or force:
        print(f"[{state_code}] Building demographics CSV …")
        demo_df = _build_demographics_df(
            nodes, sorted_pairs, cfg["demo_cols"], cfg["election_cols"]
        )
        demo_df.to_csv(csv_path)
        print(f"[{state_code}]   Wrote {len(demo_df)} rows → {csv_path}")
    else:
        print(f"[{state_code}] pops_any_part.csv already exists — skipping.")

    # ── Precinct centroids → point shapefile ────────────────────────────────
    os.makedirs(shape_dir, exist_ok=True)
    if not os.path.exists(shp_path) or force:
        gdf = _build_centroid_shapefile(state_code, sorted_pairs, shp_path)
        print(f"[{state_code}]   Saved {len(gdf)} centroids → {shp_path}")
    else:
        print(f"[{state_code}] Shapefile already exists — skipping.")
        gdf = gpd.read_file(shp_path)

    # ── Lengths matrix ───────────────────────────────────────────────────────
    if not os.path.exists(lengths_path) or force:
        print(f"[{state_code}] Computing lengths matrix …")
        _build_lengths(gdf, lengths_path)
        print(f"[{state_code}]   Saved lengths → {lengths_path}")
    else:
        print(f"[{state_code}] lengths.npy already exists — skipping.")

    print(f"[{state_code}] Data preparation complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare gerrypy VTD data from dual-graph JSON.")
    parser.add_argument("state", help="Two-letter state code, e.g. GA")
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument("--force", action="store_true", help="Rebuild even if cached")
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    prepare(args.state.upper(), args.year, args.force)
