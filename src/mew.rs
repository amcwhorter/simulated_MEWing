use crate::graph::Graph;
use crate::tree::{canon, compute_node_to_dist, EdgeSet};
use rand::Rng;
use rand::RngExt;
use rand::seq::IndexedRandom;
use crate::det::HashSet;

#[derive(Clone)]
pub struct MewState {
    pub tree_adj: Vec<HashSet<usize>>,
    pub marked_edges: Vec<(usize, usize)>,
    pub nontree_edges: EdgeSet,
    pub node_to_dist: Vec<usize>,
}

impl MewState {
    pub fn new(graph: &Graph, tree_adj: Vec<HashSet<usize>>, marked_edges: Vec<(usize, usize)>) -> Self {
        let tree_edge_set: HashSet<(usize, usize)> = tree_adj
            .iter()
            .enumerate()
            .flat_map(|(u, ws)| ws.iter().map(move |&w| canon(u, w)))
            .collect();
        let mut nontree_edges = EdgeSet::new();
        for &(u, v) in &graph.edges {
            if !tree_edge_set.contains(&canon(u, v)) {
                nontree_edges.insert((u, v));
            }
        }
        let n = graph.n;
        let node_to_dist = compute_node_to_dist(&tree_adj, &marked_edges, n);
        MewState { tree_adj, marked_edges, nontree_edges, node_to_dist }
    }

    fn link_edge(&mut self, e: (usize, usize)) {
        self.tree_adj[e.0].insert(e.1);
        self.tree_adj[e.1].insert(e.0);
        self.nontree_edges.remove(e);
    }

    fn cut_edge(&mut self, e: (usize, usize)) {
        self.tree_adj[e.0].remove(&e.1);
        self.tree_adj[e.1].remove(&e.0);
        self.nontree_edges.insert(e);
    }

    fn tree_path_edges(&self, u: usize, v: usize) -> Vec<(usize, usize)> {
        let mut parent = vec![usize::MAX; self.tree_adj.len()];
        let mut visited = vec![false; self.tree_adj.len()];
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(u);
        visited[u] = true;
        while let Some(x) = queue.pop_front() {
            if x == v {
                break;
            }
            for &w in &self.tree_adj[x] {
                if !visited[w] {
                    visited[w] = true;
                    parent[w] = x;
                    queue.push_back(w);
                }
            }
        }
        let mut path = Vec::new();
        let mut cur = v;
        while cur != u {
            let p = parent[cur];
            assert_ne!(p, usize::MAX, "no tree path from {u} to {v}");
            path.push(canon(cur, p));
            cur = p;
        }
        path
    }
}

#[allow(clippy::too_many_arguments)]
fn transition_probability(
    cycle_edges: &[(usize, usize)], // includes edge_plus, per the call sites below
    edge_plus: (usize, usize),
    old_marked: (usize, usize),
    new_marked: (usize, usize),
    old_marked_edges: &[(usize, usize)],
    new_marked_edges: &[(usize, usize)],
    degree_old: &[usize],
    degree_new: &[usize],
) -> f64 {
    if canon(new_marked.0, new_marked.1) == canon(edge_plus.0, edge_plus.1) {
        return 0.0;
    }

    let (w, x) = old_marked;
    let (u, v) = new_marked;

    let pm = if HashSet::from_iter([u, v]) == HashSet::from_iter([w, x]) {
        let (d_u, d_u_p) = (degree_old[u] as f64, degree_new[u] as f64);
        let (d_v, d_v_p) = (degree_old[v] as f64, degree_new[v] as f64);
        (d_u + d_v) / (d_u_p + d_v_p) * d_u_p / d_u * d_v_p / d_v
    } else {
        let shared = [u, v].into_iter().find(|n| *n == w || *n == x).expect("old/new marked share a vertex");
        degree_new[shared] as f64 / degree_old[shared] as f64
    };

    let cycle: HashSet<(usize, usize)> = cycle_edges.iter().map(|&(a, b)| canon(a, b)).collect();
    let old_marked_set: HashSet<(usize, usize)> = old_marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
    let new_marked_set: HashSet<(usize, usize)> = new_marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
    let l = cycle.difference(&old_marked_set).count() as f64;
    let l_p = cycle.difference(&new_marked_set).count() as f64;
    if l_p == 0.0 {
        return 0.0;
    }

    (l / l_p) * pm
}

#[allow(clippy::too_many_arguments)]
pub fn mew_step_optimize(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_ideal: f64,
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().all(|&p| (p - pop_ideal).abs() / pop_ideal < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

pub fn mew_step_optimize_multimember(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_targets: &[f64],
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();
    debug_assert_eq!(pop_targets.len(), k);

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().zip(pop_targets).all(|(&p, &target)| (p - target).abs() / target < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

/// Same as `mew_step_optimize`, but targets a stationary measure that also
/// includes an edge-weight bias on the spanning tree itself -- the MEW
/// analog of DeFord/Herschlag/Mattingly's "Cycle Walk" weighted-spanning-
/// tree technique (arXiv, Section 10.4), adapted from their full-tree-
/// regrowth proposal to MEW's own local cycle-basis swap. If weighted
/// spanning trees are drawn with probability proportional to the product of
/// their edge weights, then a single cycle-basis swap (remove `edge_minus`,
/// add `edge_plus`, every other edge unchanged) changes that product by
/// exactly `weight(edge_plus) / weight(edge_minus)` -- so multiplying the
/// ordinary Hastings ratio `a1` by this factor is enough to target the
/// weighted measure exactly, composed with the existing `beta*metric`
/// Boltzmann tilt (Metropolis-Hastings ratios multiply across independent
/// target-measure factors). The marked-edge move needs no such correction:
/// it only relabels which existing tree edge is a district boundary, never
/// changing `tree_adj` itself (confirmed by reading `mew_step_optimize`
/// above -- the marked-edge move never calls `link_edge`/`cut_edge`).
///
/// `edge_weight(u, v)` is expected to encode the county up-weighting (e.g.
/// `same_county_weight` if `u`/`v` share a county, `1.0` otherwise) --
/// passed as a closure rather than a `counties: &[i64]` slice directly, so
/// callers can express any per-edge weighting scheme without this function
/// needing to know what "county" means.
#[allow(clippy::too_many_arguments)]
pub fn mew_step_optimize_weighted(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_ideal: f64,
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
    edge_weight: &dyn Fn(usize, usize) -> f64,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().all(|&p| (p - pop_ideal).abs() / pop_ideal < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let weight_ratio = edge_weight(edge_plus.0, edge_plus.1) / edge_weight(edge_minus.0, edge_minus.1);
    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + libm::log(weight_ratio) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

/// Same as `mew_step_optimize_weighted`, plus the same hard `constraint_ok`
/// check `mew_step_optimize_constrained` folds in -- the combination needed
/// for `sequential.rs`'s Phase 2 (county splits, hard-reject any safe-seat
/// regression) to also get the same-county spanning-tree bias (see
/// `mew_step_optimize_weighted`'s doc comment for the underlying math).
#[allow(clippy::too_many_arguments)]
pub fn mew_step_optimize_weighted_constrained(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_ideal: f64,
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
    edge_weight: &dyn Fn(usize, usize) -> f64,
    constraint_ok: &dyn Fn(&[usize]) -> bool,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().all(|&p| (p - pop_ideal).abs() / pop_ideal < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let weight_ratio = edge_weight(edge_plus.0, edge_plus.1) / edge_weight(edge_minus.0, edge_minus.1);
    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + libm::log(weight_ratio) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log && constraint_ok(&new_ntd) {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

/// Same as `mew_step_optimize`, plus a hard `constraint_ok` check folded
/// into the acceptance test itself (`... && constraint_ok(&new_ntd)`), for
/// callers that need to hard-reject proposals violating some invariant
/// (e.g. sequential.rs's "don't let the safe-seat count decrease")
/// regardless of what the Metropolis-Hastings test alone would decide.
///
/// This exists as a separate function, not an `Option` parameter on
/// `mew_step_optimize`, to avoid changing that function's signature (five
/// other binaries call it positionally) and, more importantly, for
/// performance: an external wrapper that calls `mew_step_optimize` and then
/// reverts the *entire* `MewState` (a full `state.clone()`, including all n
/// `tree_adj` HashSets) when the constraint fails is correct but roughly
/// 2.5x slower in practice, since it cost a full-state clone on every step,
/// not just the rejected ones. Folding the check in here instead reuses the
/// *existing* cheap edge-based revert path (three `HashSet` operations) that
/// every ordinary rejection already takes — no clone, no extra allocation.
#[allow(clippy::too_many_arguments)]
pub fn mew_step_optimize_constrained(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_ideal: f64,
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
    constraint_ok: &dyn Fn(&[usize]) -> bool,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().all(|&p| (p - pop_ideal).abs() / pop_ideal < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log && constraint_ok(&new_ntd) {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

/// `mew_step_optimize_multimember` + `mew_step_optimize_constrained`,
/// combined: per-district `pop_targets` (uneven, one per multi-member
/// district) instead of a single shared `pop_ideal`, plus a hard-reject
/// `constraint_ok` gate on top of the ordinary MH test -- for a
/// multi-member "cleanup" phase (e.g. compactness) that must never let a
/// step drop below a safe-seat floor already achieved by an earlier phase,
/// mirroring sequential.rs's single-member Phase 2/3 pattern.
#[allow(clippy::too_many_arguments)]
pub fn mew_step_optimize_multimember_constrained(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_targets: &[f64],
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
    constraint_ok: &dyn Fn(&[usize]) -> bool,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();
    debug_assert_eq!(pop_targets.len(), k);

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().zip(pop_targets).all(|(&p, &target)| (p - target).abs() / target < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log && constraint_ok(&new_ntd) {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mew_step_optimize_multimember_weighted_constrained(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    metric_cur: f64,
    pop_targets: &[f64],
    metric_fn: &dyn Fn(&[usize]) -> f64,
    max_tries: usize,
    rng: &mut impl Rng,
    edge_weight: &dyn Fn(usize, usize) -> f64,
    constraint_ok: &dyn Fn(&[usize]) -> bool,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();
    debug_assert_eq!(pop_targets.len(), k);

    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();

        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();

        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v]
            .iter()
            .collect::<Vec<_>>()
            .choose(rng)
            .expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().zip(pop_targets).all(|(&p, &target)| (p - target).abs() / target < epsilon) {
            found = true;
            break;
        }

        // undo this attempt
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;

    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);

    let a1 = transition_probability(
        &full_cycle,
        edge_plus,
        old_marked,
        new_marked,
        &old_marked_edges,
        &state.marked_edges,
        &degree_old,
        &degree_new,
    );

    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (metric_cur, false, Vec::new(), tries_used);
    }

    let weight_ratio = edge_weight(edge_plus.0, edge_plus.1) / edge_weight(edge_minus.0, edge_minus.1);
    let metric_new = metric_fn(&new_ntd);
    let a_log = libm::log(a1) + libm::log(weight_ratio) + beta * (metric_new - metric_cur);

    if libm::log(rng.random::<f64>()) < a_log && constraint_ok(&new_ntd) {
        let flip: Vec<(usize, usize)> = (0..n)
            .filter(|&v| state.node_to_dist[v] != new_ntd[v])
            .map(|v| (v, new_ntd[v]))
            .collect();
        state.node_to_dist = new_ntd;
        (metric_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (metric_cur, false, Vec::new(), tries_used)
    }
}

/// Forest-energy variant: the SA energy is a function of the *lifted* state
/// (tree + marked edges), not just the partition. Energy
/// `E = #{within-county edges in F}`, `F = T \ marked_edges` (i.e.
/// `log` of the product of forest edge weights, up to the constant
/// `ln(same_county_weight)` which beta absorbs). Target on the lifted
/// space is `exp(beta * E)` with no spanning-tree weight bias and no `a2`.
///
/// `E` changes by `within(e+) - within(e-) - within(new_marked) +
/// within(old_marked)` on a swap + marked-edge move, so it is tracked
/// incrementally: `energy_cur` in, new energy out.
#[allow(clippy::too_many_arguments)]
pub fn mew_step_forest_energy_constrained(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    energy_cur: f64,
    pop_ideal: f64,
    within: &dyn Fn(usize, usize) -> bool,
    max_tries: usize,
    rng: &mut impl Rng,
    constraint_ok: &dyn Fn(&[usize]) -> bool,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    let k = state.marked_edges.len() + 1;
    let n = state.tree_adj.len();
    let degree_old: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();

    let mut found = false;
    let mut cycle_edges = Vec::new();
    let mut edge_plus = (0, 0);
    let mut edge_minus = (0, 0);
    let mut old_marked = (0, 0);
    let mut new_marked = (0, 0);
    let mut new_ntd = Vec::new();
    let mut m_idx = 0usize;
    let mut tries_used = 0usize;

    for _ in 0..max_tries {
        tries_used += 1;
        edge_plus = state.nontree_edges.random_pick(rng);
        let path = state.tree_path_edges(edge_plus.0, edge_plus.1);
        cycle_edges = path.clone();
        let marked_set: HashSet<(usize, usize)> = state.marked_edges.iter().map(|&(a, b)| canon(a, b)).collect();
        let possible: Vec<(usize, usize)> = path.into_iter().filter(|e| !marked_set.contains(e)).collect();
        if possible.is_empty() {
            continue;
        }
        edge_minus = *possible.choose(rng).unwrap();
        state.cut_edge(edge_minus);
        state.link_edge(edge_plus);

        m_idx = rng.random_range(0..state.marked_edges.len());
        old_marked = state.marked_edges[m_idx];
        let (v1, v2) = old_marked;
        let chosen_v = *[v1, v2].choose(rng).unwrap();
        let neighbor = *state.tree_adj[chosen_v].iter().collect::<Vec<_>>().choose(rng).expect("chosen_v has a tree neighbor");
        new_marked = (chosen_v, *neighbor);
        state.marked_edges[m_idx] = new_marked;

        new_ntd = compute_node_to_dist(&state.tree_adj, &state.marked_edges, n);
        let mut pops = vec![0.0; k];
        for (v, &d) in new_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        if pops.iter().all(|&p| (p - pop_ideal).abs() / pop_ideal < epsilon) {
            found = true;
            break;
        }
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
    }

    if !found {
        return (energy_cur, false, Vec::new(), tries_used);
    }

    let degree_new: Vec<usize> = state.tree_adj.iter().map(|s| s.len()).collect();
    let mut old_marked_edges = state.marked_edges.clone();
    old_marked_edges[m_idx] = old_marked;
    let mut full_cycle = cycle_edges;
    full_cycle.push(edge_plus);
    let a1 = transition_probability(
        &full_cycle, edge_plus, old_marked, new_marked, &old_marked_edges, &state.marked_edges, &degree_old, &degree_new,
    );
    if a1 == 0.0 {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        return (energy_cur, false, Vec::new(), tries_used);
    }

    let ind = |e: (usize, usize)| if within(e.0, e.1) { 1.0 } else { 0.0 };
    let energy_new = energy_cur + ind(edge_plus) - ind(edge_minus) - ind(new_marked) + ind(old_marked);
    let a_log = libm::log(a1) + beta * (energy_new - energy_cur);

    if libm::log(rng.random::<f64>()) < a_log && constraint_ok(&new_ntd) {
        let flip: Vec<(usize, usize)> = (0..n).filter(|&v| state.node_to_dist[v] != new_ntd[v]).map(|v| (v, new_ntd[v])).collect();
        state.node_to_dist = new_ntd;
        (energy_new, true, flip, tries_used)
    } else {
        state.marked_edges[m_idx] = old_marked;
        state.cut_edge(edge_plus);
        state.link_edge(edge_minus);
        (energy_cur, false, Vec::new(), tries_used)
    }
}

/// Unconstrained `mew_step_forest_energy_constrained` (no hard reject).
#[allow(clippy::too_many_arguments)]
pub fn mew_step_forest_energy(
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    beta: f64,
    energy_cur: f64,
    pop_ideal: f64,
    within: &dyn Fn(usize, usize) -> bool,
    max_tries: usize,
    rng: &mut impl Rng,
) -> (f64, bool, Vec<(usize, usize)>, usize) {
    mew_step_forest_energy_constrained(state, populations, epsilon, beta, energy_cur, pop_ideal, within, max_tries, rng, &|_| true)
}
