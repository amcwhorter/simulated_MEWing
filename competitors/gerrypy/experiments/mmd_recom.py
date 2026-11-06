"""Multi-member (uneven-magnitude) ReCom, for comparison against mmd.rs's MEW results and gerrymandering_mmd's SHP results on the same magnitude schemes."""
import random
from typing import Dict, Sequence

import networkx as nx
from gerrychain import Partition
from gerrychain.tree import (
    bipartition_tree, PopulatedGraph, Cut,
    predecessors, successors, _calc_pops, _part_nodes,
)


def make_two_sided_balance_fn(target_a: float, target_b: float, epsilon: float):
    """A `balance_edge_fn` for `bipartition_tree` that accepts a tree edge only     if BOTH resulting sides land inside their OWN epsilon band (side A near     `target_a`, side B near `target_b`), and returns the side-A node set."""
    def ok(pop, target):
        return abs(pop - target) <= epsilon * target

    def fn(h, choice=random.choice):
        root = choice([x for x in h if h.degree(x) > 1])
        pred = predecessors(h.graph, root)
        succ = successors(h.graph, root)
        total_pop = h.tot_pop
        subtree_pops = _calc_pops(succ, root, h)
        cuts = []
        for node, tree_pop in subtree_pops.items():
            rest = total_pop - tree_pop
            if ok(tree_pop, target_a) and ok(rest, target_b):
                subset = frozenset(_part_nodes(node, succ))
            elif ok(rest, target_a) and ok(tree_pop, target_b):
                subset = frozenset(set(h.graph.nodes) - _part_nodes(node, succ))
            else:
                continue
            e = (node, pred[node])
            cuts.append(Cut(edge=e, weight=h.graph.edges[e].get("random_weight", random.random()), subset=subset))
        return cuts

    return fn


def recursive_tree_part_multimember(
    graph: nx.Graph,
    magnitudes: Sequence[int],
    pop_col: str,
    epsilon: float,
    node_repeats: int = 1,
    max_attempts: int = 500,
) -> Dict:
    """
    Builds an initial partition into `len(magnitudes)` districts, district i
    getting `magnitudes[i]` seats' worth of population -- the direct Python
    analog of mmd.rs's `recursive_tree_part_multimember`/`bisect_multimember`.
    Recurses by splitting the magnitude list at its midpoint each level (not
    a balanced-sum search -- real magnitude lists are all small integers
    3-5, so any split is already near-balanced, same reasoning the Rust
    version uses), calling `bipartition_tree` with a `pop_target` set to the
    left half's own seat-weighted population share.

    Returns {node: district_label}, labels 0..len(magnitudes)-1 in the same
    order as the input `magnitudes` list.

    **Final re-verification, matching the Rust version's own design**: per-
    level `one_sided_cut` checks only bound each split relative to *that
    level's* own sub-target -- error can compound across levels (e.g. a
    4-way split done as two nested 2-way splits), so a leaf can end up
    outside its own global epsilon band even though every individual split
    along the way looked valid. Re-checks every leaf against
    `pop_per_seat * magnitudes[label]` before returning, retrying the whole
    attempt (fresh random spanning trees throughout) if any leaf fails --
    exactly mmd.rs's own `MAX_RESTARTS` pattern.
    """
    total_pop = sum(graph.nodes[n][pop_col] for n in graph.nodes)
    total_seats = sum(magnitudes)
    pop_per_seat = total_pop / total_seats

    for attempt in range(max_attempts):
        try:
            assignment: Dict = {}
            # per-level error compounds with recursion depth; for large K use a
            # tighter per-split epsilon so leaves land inside the global band
            # (K<=5 unchanged, keeps earlier SC/CO/GA runs reproducible)
            import math
            eps_split = epsilon if len(magnitudes) <= 5 else epsilon / math.ceil(math.log2(len(magnitudes)))
            _recurse(graph, list(range(len(magnitudes))), list(magnitudes), pop_col, pop_per_seat, eps_split, node_repeats, assignment)
            leaf_pops = [0.0] * len(magnitudes)
            for n, label in assignment.items():
                leaf_pops[label] += graph.nodes[n][pop_col]
            for label, mag in enumerate(magnitudes):
                target = pop_per_seat * mag
                if abs(leaf_pops[label] - target) > epsilon * target:
                    raise RuntimeError(f"leaf {label} population {leaf_pops[label]:.0f} outside epsilon of target {target:.0f}")
            return assignment
        except Exception:
            if attempt == max_attempts - 1:
                raise
            continue


def _recurse(graph, labels, magnitudes, pop_col, pop_per_seat, epsilon, node_repeats, assignment):
    if len(labels) == 1:
        for n in graph.nodes:
            assignment[n] = labels[0]
        return

    mid = len(labels) // 2
    left_labels, right_labels = labels[:mid], labels[mid:]
    left_mags, right_mags = magnitudes[:mid], magnitudes[mid:]
    left_seats, right_seats = sum(left_mags), sum(right_mags)
    total_seats_here = left_seats + right_seats
    pop_target = pop_per_seat * left_seats

    nodes = bipartition_tree(
        graph,
        pop_col=pop_col,
        pop_target=pop_target,
        epsilon=epsilon,
        node_repeats=node_repeats,
        one_sided_cut=True,
        max_attempts=200,
    )
    if nodes is None:
        raise RuntimeError("bipartition_tree returned None")

    left_nodes = set(nodes)
    right_nodes = set(graph.nodes) - left_nodes
    if not left_nodes or not right_nodes:
        raise RuntimeError("degenerate split")

    left_graph = graph.subgraph(left_nodes)
    right_graph = graph.subgraph(right_nodes)
    _recurse(left_graph, left_labels, left_mags, pop_col, pop_per_seat, epsilon, node_repeats, assignment)
    _recurse(right_graph, right_labels, right_mags, pop_col, pop_per_seat, epsilon, node_repeats, assignment)


def recom_multimember(
    partition: Partition,
    pop_col: str,
    magnitudes: Dict,
    pop_per_seat: float,
    epsilon: float,
    node_repeats: int = 1,
    max_bad_pairs_frac: float = 1.0,
) -> Partition:
    """One ReCom step for uneven-magnitude multi-member districts -- the direct     analog of gerrychain.proposals.recom, but computing each merge's     `pop_target` from the ACTUAL magnitude of the district label being     resolved (`magnitudes[a]`), not a shared scalar."""
    cut_edges = tuple(partition["cut_edges"])
    actual_pairs = {
        tuple(sorted((partition.assignment.mapping[e[0]], partition.assignment.mapping[e[1]])))
        for e in cut_edges
    }
    bad_pairs = set()
    tot_pairs = len(actual_pairs)

    while len(bad_pairs) < tot_pairs:
        edge = random.choice(cut_edges)
        a, b = partition.assignment.mapping[edge[0]], partition.assignment.mapping[edge[1]]
        pair = tuple(sorted((a, b)))
        if pair in bad_pairs:
            continue

        subgraph = partition.graph.subgraph(partition.parts[a] | partition.parts[b])
        pop_target_a = pop_per_seat * magnitudes[a]

        try:
            nodes = bipartition_tree(
                subgraph.graph if hasattr(subgraph, "graph") else subgraph,
                pop_col=pop_col,
                pop_target=pop_target_a,
                epsilon=epsilon,
                node_repeats=node_repeats,
                balance_edge_fn=make_two_sided_balance_fn(
                    pop_target_a, pop_per_seat * magnitudes[b], epsilon
                ),
                max_attempts=200,
            )
            if nodes is None:
                raise RuntimeError("no balanced cut found")
            side_a = set(nodes)
            all_nodes = set(subgraph.nodes)
            side_b = all_nodes - side_a
            if not side_a or not side_b:
                raise RuntimeError("degenerate split")
            # one_sided_cut=True only bounds side_a against pop_target_a;
            # explicitly re-check side_b against ITS own target too (the
            # same asymmetric-epsilon risk recursive_tree_part_multimember's
            # own re-verification guards against, just single-level here).
            pop_target_b = pop_per_seat * magnitudes[b]
            pop_b = sum(subgraph.nodes[n][pop_col] for n in side_b)
            if abs(pop_b - pop_target_b) > epsilon * pop_target_b:
                raise RuntimeError(f"side_b population {pop_b:.0f} outside epsilon of target {pop_target_b:.0f}")
        except Exception:
            bad_pairs.add(pair)
            continue

        flips = {n: a for n in side_a}
        flips.update({n: b for n in side_b})
        return partition.flip(flips)

    raise RuntimeError(f"Bipartitioning failed for all {int(tot_pairs)} district pairs -- rerun with a different seed.")
