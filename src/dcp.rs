
use crate::energy::Party;
use crate::graph::Graph;
use crate::det::HashSet;

/// A pairing cost so large it can never be worth taking over any real
/// (adjacent-subdistrict) pair, whose cost is always 0 or 1 -- used to mark
/// "these two subdistricts are not actually adjacent, don't combine them"
/// in the dense cost matrix `min_weight_perfect_matching` requires (that
/// function assumes a complete graph; there is no "no edge" sentinel, only
/// cost). If the returned matching ever uses one of these forced pairs, no
/// legal combiner move exists for this subdistrict plan at all -- exactly
/// the case the DCP paper requires the definer to avoid ("we require the
/// definer to draw plans such that the combiner has at least one possible
/// move").
const NO_ADJACENCY_PENALTY: i64 = 1_000_000;

/// Every unordered pair of subdistricts connected by at least one cut edge
/// in `graph`, given a `2k`-valued subdistrict assignment `ntd`. This is the
/// DCP "quotient graph" (Definition 2 in the writeup): the combiner may only
/// pair subdistricts that are actually geographically adjacent.
pub fn quotient_adjacency(graph: &Graph, ntd: &[usize]) -> HashSet<(usize, usize)> {
    let mut adj = HashSet::default();
    for &(u, v) in &graph.edges {
        let (du, dv) = (ntd[u], ntd[v]);
        if du != dv {
            adj.insert(if du < dv { (du, dv) } else { (dv, du) });
        }
    }
    adj
}

/// `combiner_optimal_combine_ex`'s result: the combined district assignment
/// (or `None` if no legal combiner matching exists), plus the quotient
/// graph's edge count -- exposed alongside `combined` rather than requiring
/// a second `quotient_adjacency` pass to get it, since both are computed
/// from the same adjacency set. `quotient_edges` is a cheap, always-defined
/// proxy for "how much freedom the combiner has": the theoretical minimum is
/// `two_k / 2` (each subdistrict touching only its own partner, i.e. the
/// quotient graph *is* a perfect matching, which trivially has exactly one
/// perfect matching -- itself). Exact perfect-matching *counting* is
/// polynomial for planar graphs (FKT/Kasteleyn's algorithm, via a Pfaffian
/// orientation) since the quotient graph is planar (a contraction of the
/// planar precinct dual graph), but that needs a fresh combinatorial planar
/// embedding rebuilt every MEW step -- real extra engineering, and O(n^3)
/// per step still adds up over millions of steps. `quotient_edges` captures
/// the same "how rigid is this matching" intuition at effectively zero
/// extra cost, as a per-step SA reward term (see `src/bin/dcp.rs`'s
/// `quotient_penalty`).
pub struct CombineResult {
    pub combined: Option<Vec<usize>>,
    pub quotient_edges: usize,
    pub subdistrict_to_combined: Option<Vec<usize>>,
}

/// Given the 2k-subdistrict assignment `ntd` (n-length, values in
/// `0..two_k`), find the combiner's optimal (for the *combiner*, i.e.
/// worst-case for `target`) perfect matching of subdistricts into `two_k/2`
/// combined districts, and return the resulting combined district
/// assignment (n-length, values in `0..two_k/2`) -- or `None` if the
/// subdistrict plan's quotient graph has no perfect matching at all (no
/// legal combiner move exists, so this subdistrict plan is illegal under
/// DCP's own rules and must be rejected, not scored).
///
/// The combiner is whichever party is *not* `target` (the definer's party):
/// pairing two adjacent subdistricts costs 1 if the definer's two-party share
/// of the combined district is above `combiner_threshold` and 0 otherwise, so
/// the matching minimizes the number of combined districts above that
/// threshold. With `combiner_threshold` = the safe threshold (0.55), the
/// combiner minimizes the definer's safe seats; with 0.5, its wins. Cost is and `NO_ADJACENCY_PENALTY` for any pair that isn't actually
/// adjacent. `min_weight_perfect_matching` (Edmonds' blossom algorithm,
/// `integer-blossom` crate) always returns *some* complete pairing since it
/// assumes a complete graph -- so a returned pairing that uses any
/// `NO_ADJACENCY_PENALTY` edge means no legal all-adjacent perfect matching
/// exists, which we detect and report as `None`.
pub fn combiner_optimal_combine_ex(
    graph: &Graph,
    ntd: &[usize],
    two_k: usize,
    d_votes: &[f64],
    r_votes: &[f64],
    target: &Party,
    combiner_threshold: f64,
) -> CombineResult {
    debug_assert!(two_k % 2 == 0);

    let mut d = vec![0.0; two_k];
    let mut r = vec![0.0; two_k];
    for (v, &dist) in ntd.iter().enumerate() {
        d[dist] += d_votes[v];
        r[dist] += r_votes[v];
    }

    let adjacency = quotient_adjacency(graph, ntd);
    let quotient_edges = adjacency.len();

    let mut cost = vec![NO_ADJACENCY_PENALTY; two_k * two_k];
    for &(i, j) in &adjacency {
        let (dd, rr) = (d[i] + d[j], r[i] + r[j]);
        let tot = dd + rr;
        // A combined subdistrict pair with zero recorded two-party vote
        // (shouldn't happen for real precinct data, but not structurally
        // impossible) has no well-defined winner -- treat as a combiner win
        // (cost 0), the same "ties go to the combiner" convention used for
        // an exact 0.5 tie below, rather than dividing by zero.
        let target_share = if tot <= 0.0 {
            0.0
        } else {
            match target {
                Party::Rep => rr / tot,
                Party::Dem => dd / tot,
            }
        };
        let c = if target_share > combiner_threshold { 1 } else { 0 };
        cost[i * two_k + j] = c;
        cost[j * two_k + i] = c;
    }

    let mate = integer_blossom::min_weight_perfect_matching(&cost, two_k);

    for i in 0..two_k {
        if cost[i * two_k + mate[i]] >= NO_ADJACENCY_PENALTY {
            return CombineResult { combined: None, quotient_edges, subdistrict_to_combined: None }; // no legal all-adjacent perfect matching exists
        }
    }

    // Assign each matched pair {i, mate[i]} its own combined-district id,
    // then remap every node from its subdistrict id to that combined id.
    let mut combined_id = vec![usize::MAX; two_k];
    let mut next_id = 0usize;
    for i in 0..two_k {
        if combined_id[i] != usize::MAX {
            continue;
        }
        let j = mate[i];
        combined_id[i] = next_id;
        combined_id[j] = next_id;
        next_id += 1;
    }
    debug_assert_eq!(next_id, two_k / 2);

    CombineResult {
        combined: Some(ntd.iter().map(|&sub| combined_id[sub]).collect()),
        quotient_edges,
        subdistrict_to_combined: Some(combined_id),
    }
}

/// Thin wrapper over `combiner_optimal_combine_ex` for callers (reporting,
/// non-hot-path code) that only need the combined assignment, not the
/// quotient edge count -- kept separate from the `_ex` form used in
/// `src/bin/dcp.rs`'s per-step metric so that hot path doesn't need to
/// destructure a struct it partly ignores, and this one doesn't need updating
/// if `CombineResult` grows more fields later.
pub fn combiner_optimal_combine(
    graph: &Graph,
    ntd: &[usize],
    two_k: usize,
    d_votes: &[f64],
    r_votes: &[f64],
    target: &Party,
    combiner_threshold: f64,
) -> Option<Vec<usize>> {
    combiner_optimal_combine_ex(graph, ntd, two_k, d_votes, r_votes, target, combiner_threshold).combined
}
