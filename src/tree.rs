use crate::graph::Graph;
use rand::Rng;
use rand::RngExt;
use rand::seq::IndexedRandom;
use crate::det::{HashMap, HashSet};

pub fn canon(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

/// A set of undirected edges supporting O(1) amortized insert/remove/random-pick,
/// used for `nontree_edges` (the MEW "edge+" proposal pool).
#[derive(Clone)]
pub struct EdgeSet {
    items: Vec<(usize, usize)>,
    index: HashMap<(usize, usize), usize>,
}

impl EdgeSet {
    pub fn new() -> Self {
        EdgeSet { items: Vec::new(), index: HashMap::default() }
    }

    pub fn insert(&mut self, e: (usize, usize)) {
        let e = canon(e.0, e.1);
        if self.index.contains_key(&e) {
            return;
        }
        self.index.insert(e, self.items.len());
        self.items.push(e);
    }

    pub fn remove(&mut self, e: (usize, usize)) {
        let e = canon(e.0, e.1);
        if let Some(&idx) = self.index.get(&e) {
            let last = self.items.len() - 1;
            self.items.swap(idx, last);
            self.items.pop();
            self.index.remove(&e);
            if idx < self.items.len() {
                self.index.insert(self.items[idx], idx);
            }
        }
    }

    pub fn random_pick(&self, rng: &mut impl Rng) -> (usize, usize) {
        *self.items.choose(rng).expect("nontree_edges is empty")
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}

/// Wilson's algorithm: an exact uniform random spanning tree of the subgraph
/// induced on `nodes` (must be connected). `adj` is the full graph's
/// adjacency list; only neighbors present in `in_set` are considered.
pub fn random_spanning_tree_wilson(
    graph: &Graph,
    nodes: &[usize],
    rng: &mut impl Rng,
) -> HashSet<(usize, usize)> {
    let in_set: HashSet<usize> = nodes.iter().copied().collect();
    assert!(!nodes.is_empty());

    let mut in_tree: HashSet<usize> = HashSet::default();
    let mut tree_edges: HashSet<(usize, usize)> = HashSet::default();

    let root = nodes[0];
    in_tree.insert(root);

    for &start in nodes {
        if in_tree.contains(&start) {
            continue;
        }
        // loop-erased random walk from `start` until hitting the tree
        let mut path: Vec<usize> = vec![start];
        let mut pos: HashMap<usize, usize> = HashMap::default();
        pos.insert(start, 0);
        let mut current = start;
        while !in_tree.contains(&current) {
            let neighbors: Vec<usize> = graph.adj[current]
                .iter()
                .copied()
                .filter(|w| in_set.contains(w))
                .collect();
            let next = *neighbors.choose(rng).unwrap_or_else(|| {
                panic!("node {current} has no in-subgraph neighbors; induced subgraph not connected")
            });
            if let Some(&loop_idx) = pos.get(&next) {
                // erase the loop
                for v in path.drain(loop_idx + 1..) {
                    pos.remove(&v);
                }
                current = next;
            } else {
                pos.insert(next, path.len());
                path.push(next);
                current = next;
            }
        }
        for w in path.windows(2) {
            tree_edges.insert(canon(w[0], w[1]));
        }
        for v in path {
            in_tree.insert(v);
        }
    }

    tree_edges
}

/// Weighted variant of Wilson's algorithm: same loop-erased-random-walk
/// construction, but each step's next-node choice is proportional to
/// `weight(current, candidate)` instead of uniform. This produces a random
/// spanning tree with probability proportional to the *product* of its own
/// edge weights (not the uniform distribution `random_spanning_tree_wilson`
/// gives) -- the mechanism DeFord/Herschlag/Mattingly's "Cycle Walk" paper
/// (arXiv, Section 10.4, "Weighted Graphs") uses to bias sampling toward
/// county-preserving spanning trees: up-weight edges whose endpoints share a
/// county, and trees with more of their structure concentrated inside single
/// counties become exponentially more likely as the weight ratio grows.
pub fn random_spanning_tree_wilson_weighted(
    graph: &Graph,
    nodes: &[usize],
    weight: &dyn Fn(usize, usize) -> f64,
    rng: &mut impl Rng,
) -> HashSet<(usize, usize)> {
    let in_set: HashSet<usize> = nodes.iter().copied().collect();
    assert!(!nodes.is_empty());

    let mut in_tree: HashSet<usize> = HashSet::default();
    let mut tree_edges: HashSet<(usize, usize)> = HashSet::default();

    let root = nodes[0];
    in_tree.insert(root);

    for &start in nodes {
        if in_tree.contains(&start) {
            continue;
        }
        let mut path: Vec<usize> = vec![start];
        let mut pos: HashMap<usize, usize> = HashMap::default();
        pos.insert(start, 0);
        let mut current = start;
        while !in_tree.contains(&current) {
            let neighbors: Vec<usize> = graph.adj[current]
                .iter()
                .copied()
                .filter(|w| in_set.contains(w))
                .collect();
            if neighbors.is_empty() {
                panic!("node {current} has no in-subgraph neighbors; induced subgraph not connected");
            }
            let weights: Vec<f64> = neighbors.iter().map(|&w| weight(current, w)).collect();
            let total: f64 = weights.iter().sum();
            let mut draw = rng.random::<f64>() * total;
            let mut chosen_idx = neighbors.len() - 1;
            for (i, &w) in weights.iter().enumerate() {
                if draw < w {
                    chosen_idx = i;
                    break;
                }
                draw -= w;
            }
            let next = neighbors[chosen_idx];
            if let Some(&loop_idx) = pos.get(&next) {
                for v in path.drain(loop_idx + 1..) {
                    pos.remove(&v);
                }
                current = next;
            } else {
                pos.insert(next, path.len());
                path.push(next);
                current = next;
            }
        }
        for w in path.windows(2) {
            tree_edges.insert(canon(w[0], w[1]));
        }
        for v in path {
            in_tree.insert(v);
        }
    }

    tree_edges
}

fn tree_adj_from_edges(n: usize, edges: &HashSet<(usize, usize)>) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    adj
}

/// Recursive tree-partitioning by **bisection**: to split a node set into
/// `k` districts, draw a random spanning tree of it and look for a cut
/// whose two sides are population-balanced against `k_left`/`k_right`
/// districts' worth (`k_left = k/2`), then recurse independently on each
/// side. Standard technique (cf. GerryChain/MGGG's `recursive_tree_part`) —
/// used only to build a valid, population-balanced *initial* partition, not
/// the MEW proposal mechanism itself.
///
/// This is bisection, not sequential single-district peeling: each level's
/// two targets are computed from *that subset's own actual population*
/// (`target_left = subset_pop * k_left/k`, `target_right = subset_pop -
/// target_left`), so they always sum exactly to the subset's population --
/// no systematic drift is possible, only the stochastic tree-cut
/// granularity contributes error, and that only compounds across
/// O(log k) recursion levels instead of O(k) sequential peels. An earlier
/// sequential-peeling version compounded error across k-1 splits, which
/// worked fine for SC/GA (k=7/14) but made the final split's joint
/// feasibility essentially unsatisfiable for CA (k=52) -- not bad luck,
/// every single restart failed identically. Bisection fixes this at the
/// root instead of special-casing the last split.
const MAX_RESTARTS: usize = 500;
const MAX_ATTEMPTS_PER_SPLIT: usize = 2000;

pub fn recursive_tree_part(
    graph: &Graph,
    populations: &[f64],
    k: usize,
    epsilon: f64,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let all_nodes: Vec<usize> = (0..graph.n).collect();
    let total_pop: f64 = populations.iter().sum();
    let target = total_pop / k as f64;

    // Each level's own epsilon-tolerance check is independent, so errors
    // compound *multiplicatively* across the ~log2(k) recursion depth (a
    // leaf could land up to (1+eps_level)^levels off target in the worst
    // case) -- tighten the per-level tolerance so that compounding still
    // lands within the *overall* epsilon by the time we reach individual
    // districts. This was the actual bug in the first bisection version:
    // it split fast (no repeated restarts, unlike the old sequential-peel
    // bug) but individual CA districts ended up up to 15% off target
    // because epsilon=0.05 was applied independently at all ~6 levels.
    let levels = libm::ceil(libm::log2(k as f64)).max(1.0);
    let split_epsilon = epsilon / levels;

    for restart in 0..MAX_RESTARTS {
        let mut node_to_dist = vec![usize::MAX; graph.n];
        let mut next_label = 0usize;
        let split_ok = bisect(graph, &all_nodes, populations, k, split_epsilon, rng, &mut node_to_dist, &mut next_label);
        if split_ok {
            // Belt-and-suspenders: verify every leaf actually landed within
            // the *true* epsilon of the global target, not just each split's
            // own (tighter) local tolerance -- don't trust the compounding
            // math alone.
            let mut pops = vec![0.0; k];
            for (v, &d) in node_to_dist.iter().enumerate() {
                pops[d] += populations[v];
            }
            if pops.iter().all(|&p| (p - target).abs() / target < epsilon) {
                return node_to_dist;
            }
        }
        eprintln!("  recursive_tree_part: restart {restart} (a split was infeasible, or a leaf missed the overall epsilon)");
    }
    panic!(
        "recursive_tree_part: failed to find a population-balanced {k}-way partition within \
         epsilon={epsilon} after {MAX_RESTARTS} restarts -- epsilon is likely too tight for this \
         graph/k, not a transient issue"
    );
}

/// Splits `nodes` into `k` population-balanced, contiguous groups, assigning
/// each a distinct label via `next_label`. Returns `false` (leaving
/// `node_to_dist` partially written -- the caller restarts from scratch on
/// failure, it doesn't try to resume) if no cut satisfying both sides could
/// be found within `MAX_ATTEMPTS_PER_SPLIT` fresh random trees.
fn bisect(
    graph: &Graph,
    nodes: &[usize],
    populations: &[f64],
    k: usize,
    epsilon: f64,
    rng: &mut impl Rng,
    node_to_dist: &mut [usize],
    next_label: &mut usize,
) -> bool {
    if k == 1 {
        let label = *next_label;
        *next_label += 1;
        for &v in nodes {
            node_to_dist[v] = label;
        }
        return true;
    }

    let k_left = k / 2;
    let k_right = k - k_left;
    let subset_pop: f64 = nodes.iter().map(|&v| populations[v]).sum();
    let target_left = subset_pop * (k_left as f64 / k as f64);
    let target_right = subset_pop - target_left;

    for _ in 0..MAX_ATTEMPTS_PER_SPLIT {
        let tree_edges = random_spanning_tree_wilson(graph, nodes, rng);
        let tree_adj = tree_adj_from_edges(graph.n, &tree_edges);
        let in_set: HashSet<usize> = nodes.iter().copied().collect();

        // root the tree at nodes[0], compute subtree population via
        // post-order DFS, and look for an edge whose child-side subtree is
        // balanced against target_left (equivalently, its complement
        // against target_right).
        let root = nodes[0];
        let mut parent = HashMap::default();
        let mut order = Vec::with_capacity(nodes.len());
        let mut visited = HashSet::default();
        let mut stack = vec![root];
        visited.insert(root);
        while let Some(v) = stack.pop() {
            order.push(v);
            for &w in &tree_adj[v] {
                if in_set.contains(&w) && !visited.contains(&w) {
                    visited.insert(w);
                    parent.insert(w, v);
                    stack.push(w);
                }
            }
        }
        let mut subtree_pop: HashMap<usize, f64> = HashMap::default();
        for &v in nodes {
            subtree_pop.insert(v, populations[v]);
        }
        for &v in order.iter().rev() {
            if let Some(&p) = parent.get(&v) {
                let add = *subtree_pop.get(&v).unwrap();
                *subtree_pop.get_mut(&p).unwrap() += add;
            }
        }

        let mut found = None;
        for &v in &order {
            if v == root {
                continue;
            }
            let pop = *subtree_pop.get(&v).unwrap();
            let complement = subset_pop - pop;
            let left_ok = (pop - target_left).abs() / target_left < epsilon;
            let right_ok = (complement - target_right).abs() / target_right < epsilon;
            if left_ok && right_ok {
                found = Some(v);
                break;
            }
        }

        let Some(cut_child) = found else {
            continue; // retry with a fresh random spanning tree
        };

        // everything in cut_child's subtree is the "left" side; DFS from
        // cut_child, excluding the edge back to its parent (redundant with
        // the visited-set check, since a node's parent is always visited
        // before it in this walk, but kept explicit for clarity).
        let mut left_nodes = HashSet::default();
        left_nodes.insert(cut_child);
        let mut piece_stack = vec![cut_child];
        while let Some(v) = piece_stack.pop() {
            for &w in &tree_adj[v] {
                if w == *parent.get(&v).unwrap_or(&usize::MAX) {
                    continue;
                }
                if in_set.contains(&w) && !left_nodes.contains(&w) {
                    left_nodes.insert(w);
                    piece_stack.push(w);
                }
            }
        }
        let left: Vec<usize> = left_nodes.iter().copied().collect();
        let right: Vec<usize> = nodes.iter().copied().filter(|v| !left_nodes.contains(v)).collect();

        return bisect(graph, &left, populations, k_left, epsilon, rng, node_to_dist, next_label)
            && bisect(graph, &right, populations, k_right, epsilon, rng, node_to_dist, next_label);
    }
    false
}

pub fn recursive_tree_part_multimember(
    graph: &Graph,
    populations: &[f64],
    magnitudes: &[usize],
    epsilon: f64,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let all_nodes: Vec<usize> = (0..graph.n).collect();
    let total_pop: f64 = populations.iter().sum();
    let total_seats: usize = magnitudes.iter().sum();

    let levels = libm::ceil(libm::log2(magnitudes.len() as f64)).max(1.0);
    let split_epsilon = epsilon / levels;

    for restart in 0..MAX_RESTARTS {
        let mut node_to_dist = vec![usize::MAX; graph.n];
        let mut next_label = 0usize;
        let split_ok = bisect_multimember(graph, &all_nodes, populations, magnitudes, split_epsilon, rng, &mut node_to_dist, &mut next_label);
        if split_ok {
            // Belt-and-suspenders, same discipline as recursive_tree_part:
            // verify every leaf landed within the *true* overall epsilon of
            // its own per-seat-scaled target, not just each split's own
            // (tighter) local tolerance.
            let mut pops = vec![0.0; magnitudes.len()];
            for (v, &d) in node_to_dist.iter().enumerate() {
                pops[d] += populations[v];
            }
            let ok = pops.iter().zip(magnitudes).all(|(&p, &m)| {
                let target = total_pop * (m as f64 / total_seats as f64);
                (p - target).abs() / target < epsilon
            });
            if ok {
                return node_to_dist;
            }
        }
        eprintln!("  recursive_tree_part_multimember: restart {restart} (a split was infeasible, or a leaf missed the overall epsilon)");
    }
    panic!(
        "recursive_tree_part_multimember: failed to find a population-balanced magnitudes={magnitudes:?} \
         partition within epsilon={epsilon} after {MAX_RESTARTS} restarts -- epsilon is likely too tight \
         for this graph/magnitude split, not a transient issue"
    );
}

/// `magnitudes`-list generalization of `bisect` -- see
/// `recursive_tree_part_multimember`'s doc comment for the design.
fn bisect_multimember(
    graph: &Graph,
    nodes: &[usize],
    populations: &[f64],
    magnitudes: &[usize],
    epsilon: f64,
    rng: &mut impl Rng,
    node_to_dist: &mut [usize],
    next_label: &mut usize,
) -> bool {
    if magnitudes.len() == 1 {
        let label = *next_label;
        *next_label += 1;
        for &v in nodes {
            node_to_dist[v] = label;
        }
        return true;
    }

    let mid = magnitudes.len() / 2;
    let left_magnitudes = &magnitudes[..mid];
    let right_magnitudes = &magnitudes[mid..];
    let left_seats: usize = left_magnitudes.iter().sum();
    let total_seats: usize = magnitudes.iter().sum();
    let subset_pop: f64 = nodes.iter().map(|&v| populations[v]).sum();
    let target_left = subset_pop * (left_seats as f64 / total_seats as f64);
    let target_right = subset_pop - target_left;

    for _ in 0..MAX_ATTEMPTS_PER_SPLIT {
        let tree_edges = random_spanning_tree_wilson(graph, nodes, rng);
        let tree_adj = tree_adj_from_edges(graph.n, &tree_edges);
        let in_set: HashSet<usize> = nodes.iter().copied().collect();

        let root = nodes[0];
        let mut parent = HashMap::default();
        let mut order = Vec::with_capacity(nodes.len());
        let mut visited = HashSet::default();
        let mut stack = vec![root];
        visited.insert(root);
        while let Some(v) = stack.pop() {
            order.push(v);
            for &w in &tree_adj[v] {
                if in_set.contains(&w) && !visited.contains(&w) {
                    visited.insert(w);
                    parent.insert(w, v);
                    stack.push(w);
                }
            }
        }
        let mut subtree_pop: HashMap<usize, f64> = HashMap::default();
        for &v in nodes {
            subtree_pop.insert(v, populations[v]);
        }
        for &v in order.iter().rev() {
            if let Some(&p) = parent.get(&v) {
                let add = *subtree_pop.get(&v).unwrap();
                *subtree_pop.get_mut(&p).unwrap() += add;
            }
        }

        let mut found = None;
        for &v in &order {
            if v == root {
                continue;
            }
            let pop = *subtree_pop.get(&v).unwrap();
            let complement = subset_pop - pop;
            let left_ok = (pop - target_left).abs() / target_left < epsilon;
            let right_ok = (complement - target_right).abs() / target_right < epsilon;
            if left_ok && right_ok {
                found = Some(v);
                break;
            }
        }

        let Some(cut_child) = found else {
            continue;
        };

        let mut left_nodes = HashSet::default();
        left_nodes.insert(cut_child);
        let mut piece_stack = vec![cut_child];
        while let Some(v) = piece_stack.pop() {
            for &w in &tree_adj[v] {
                if w == *parent.get(&v).unwrap_or(&usize::MAX) {
                    continue;
                }
                if in_set.contains(&w) && !left_nodes.contains(&w) {
                    left_nodes.insert(w);
                    piece_stack.push(w);
                }
            }
        }
        let left: Vec<usize> = left_nodes.iter().copied().collect();
        let right: Vec<usize> = nodes.iter().copied().filter(|v| !left_nodes.contains(v)).collect();

        return bisect_multimember(graph, &left, populations, left_magnitudes, epsilon, rng, node_to_dist, next_label)
            && bisect_multimember(graph, &right, populations, right_magnitudes, epsilon, rng, node_to_dist, next_label);
    }
    false
}

/// Builds an initial global spanning tree + k-1 marked edges from a valid
/// (contiguous, population-balanced) node_to_dist assignment: a random
/// spanning tree per district, joined by a random spanning tree of the
/// district-adjacency ("quotient") graph, picking one boundary edge per
/// quotient-tree edge to serve as the marked edge.
pub fn build_state_from_assignment(
    graph: &Graph,
    node_to_dist: &[usize],
    k: usize,
    rng: &mut impl Rng,
) -> (Vec<HashSet<usize>>, Vec<(usize, usize)>) {
    let mut tree_edges: HashSet<(usize, usize)> = HashSet::default();

    let mut district_nodes: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (v, &d) in node_to_dist.iter().enumerate() {
        district_nodes[d].push(v);
    }
    for d in 0..k {
        let sub_tree = random_spanning_tree_wilson(graph, &district_nodes[d], rng);
        tree_edges.extend(sub_tree);
    }

    // boundary edges grouped by district pair
    let mut boundary: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::default();
    for &(u, v) in &graph.edges {
        let (du, dv) = (node_to_dist[u], node_to_dist[v]);
        if du != dv {
            boundary.entry(canon(du, dv)).or_default().push((u, v));
        }
    }

    // random spanning tree of the quotient graph (district ids 0..k-1)
    let quotient_nodes: Vec<usize> = (0..k).collect();
    let mut quotient_adj = vec![Vec::new(); k];
    for &(du, dv) in boundary.keys() {
        quotient_adj[du].push(dv);
        quotient_adj[dv].push(du);
    }
    let quotient_graph = Graph {
        n: k,
        adj: quotient_adj,
        edges: boundary.keys().copied().collect(),
        edge_perim: HashMap::default(),
    };
    let quotient_tree = random_spanning_tree_wilson(&quotient_graph, &quotient_nodes, rng);

    let mut marked_edges = Vec::with_capacity(k - 1);
    for &(du, dv) in &quotient_tree {
        let candidates = &boundary[&canon(du, dv)];
        let &chosen = candidates.choose(rng).expect("nonempty boundary");
        marked_edges.push(chosen);
        tree_edges.insert(canon(chosen.0, chosen.1));
    }

    let tree_adj = tree_adj_from_edges(graph.n, &tree_edges)
        .into_iter()
        .map(|v| v.into_iter().collect::<HashSet<usize>>())
        .collect();

    (tree_adj, marked_edges)
}

/// Weighted counterpart of `build_state_from_assignment` -- identical
/// structure (a spanning tree per district, joined by a spanning tree of
/// the district-adjacency quotient graph), except every spanning tree
/// (both the per-district sub-trees and the quotient-graph tree) is drawn
/// via `random_spanning_tree_wilson_weighted` instead of the uniform
/// version. `weight` should already encode the desired county up-weighting
/// (e.g. `same_county_weight` if the two endpoints share a county, `1.0`
/// otherwise) -- the quotient graph's own "nodes" are district ids, not
/// precincts, so its own tree draw is effectively unweighted regardless
/// (there's no county to compare between two districts), which is correct:
/// the bias only needs to apply where it can actually change which
/// precinct-level edges end up in the tree.
pub fn build_state_from_assignment_weighted(
    graph: &Graph,
    node_to_dist: &[usize],
    k: usize,
    weight: &dyn Fn(usize, usize) -> f64,
    rng: &mut impl Rng,
) -> (Vec<HashSet<usize>>, Vec<(usize, usize)>) {
    let mut tree_edges: HashSet<(usize, usize)> = HashSet::default();

    let mut district_nodes: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (v, &d) in node_to_dist.iter().enumerate() {
        district_nodes[d].push(v);
    }
    for d in 0..k {
        let sub_tree = random_spanning_tree_wilson_weighted(graph, &district_nodes[d], weight, rng);
        tree_edges.extend(sub_tree);
    }

    let mut boundary: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::default();
    for &(u, v) in &graph.edges {
        let (du, dv) = (node_to_dist[u], node_to_dist[v]);
        if du != dv {
            boundary.entry(canon(du, dv)).or_default().push((u, v));
        }
    }

    let quotient_nodes: Vec<usize> = (0..k).collect();
    let mut quotient_adj = vec![Vec::new(); k];
    for &(du, dv) in boundary.keys() {
        quotient_adj[du].push(dv);
        quotient_adj[dv].push(du);
    }
    let quotient_graph = Graph {
        n: k,
        adj: quotient_adj,
        edges: boundary.keys().copied().collect(),
        edge_perim: HashMap::default(),
    };
    // Quotient-graph "nodes" are district ids, not precincts -- no county
    // comparison applies, so this draw is uniform (weight always 1.0).
    let quotient_tree = random_spanning_tree_wilson(&quotient_graph, &quotient_nodes, rng);

    let mut marked_edges = Vec::with_capacity(k - 1);
    for &(du, dv) in &quotient_tree {
        let candidates = &boundary[&canon(du, dv)];
        let &chosen = candidates.choose(rng).expect("nonempty boundary");
        marked_edges.push(chosen);
        tree_edges.insert(canon(chosen.0, chosen.1));
    }

    let tree_adj = tree_adj_from_edges(graph.n, &tree_edges)
        .into_iter()
        .map(|v| v.into_iter().collect::<HashSet<usize>>())
        .collect();

    (tree_adj, marked_edges)
}

/// BFS over `tree_adj`, treating `marked_edges` as cut. Labels components
/// 0..k-1 in discovery order starting from node 0. Mirrors the Julia/Rust
/// convention that district labels are NOT stable across calls — only the
/// partition structure (which nodes share a label) is meaningful.
pub fn compute_node_to_dist(
    tree_adj: &[HashSet<usize>],
    marked_edges: &[(usize, usize)],
    n: usize,
) -> Vec<usize> {
    let marked_set: HashSet<(usize, usize)> = marked_edges.iter().map(|&(u, v)| canon(u, v)).collect();
    let mut node_to_dist = vec![usize::MAX; n];
    let mut dist = 0usize;
    for start in 0..n {
        if node_to_dist[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        node_to_dist[start] = dist;
        while let Some(v) = stack.pop() {
            for &w in &tree_adj[v] {
                if node_to_dist[w] == usize::MAX && !marked_set.contains(&canon(v, w)) {
                    node_to_dist[w] = dist;
                    stack.push(w);
                }
            }
        }
        dist += 1;
    }
    node_to_dist
}
