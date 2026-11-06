pub fn droop_quota_seats(target_votes: f64, other_votes: f64, magnitude: usize) -> (usize, usize) {
    if magnitude == 0 {
        return (0, 0);
    }
    let total = target_votes + other_votes;
    if total <= 0.0 {
        return (0, 0);
    }
    let quota = (total / (magnitude as f64 + 1.0)).floor() + 1.0;
    let target_whole = (target_votes / quota).floor();
    let other_whole = (other_votes / quota).floor();
    let mut target_seats = target_whole as usize;
    let mut other_seats = other_whole as usize;
    let mut target_rem = target_votes - target_whole * quota;
    let mut other_rem = other_votes - other_whole * quota;

    let mut remaining = magnitude.saturating_sub(target_seats + other_seats);
    while remaining > 0 {
        if target_rem >= other_rem {
            target_seats += 1;
            target_rem -= quota;
        } else {
            other_seats += 1;
            other_rem -= quota;
        }
        remaining -= 1;
    }
    (target_seats, other_seats)
}

pub fn fractional_droop_seats(target_votes: f64, other_votes: f64, magnitude: usize) -> f64 {
    if magnitude == 0 {
        return 0.0;
    }
    let total = target_votes + other_votes;
    if total <= 0.0 {
        return 0.0;
    }
    let quota = (total / (magnitude as f64 + 1.0)).floor() + 1.0;
    (target_votes / quota).min(magnitude as f64)
}

pub fn safe_seats(target_votes: f64, other_votes: f64, magnitude: usize, swing: f64) -> (usize, usize) {
    let (current_seats, _) = droop_quota_seats(target_votes, other_votes, magnitude);
    let total = target_votes + other_votes;
    let shift = swing * total;
    let swung_target = (target_votes - shift).max(0.0);
    let swung_other = other_votes + (target_votes - swung_target);
    let (swung_seats, _) = droop_quota_seats(swung_target, swung_other, magnitude);
    (current_seats.min(swung_seats), current_seats)
}

pub fn district_score(share: f64, threshold: f64, slope_down: f64) -> f64 {
    if share <= threshold {
        share / threshold
    } else {
        1.0 - slope_down * (share - threshold)
    }
}

#[derive(Clone, Copy)]
pub enum Party {
    Rep,
    Dem,
}

/// One group of consecutively-ranked districts (ranked by ascending
/// target-party share, i.e. worst-for-target-party first) sharing a
/// threshold. `threshold <= 0.0` marks a "sacrifice" group: those districts
/// are unconditionally rewarded for packing the *opposing* party in
/// (mirrors Julia's `*_voteshare_score_ranked`'s single-sacrifice-district
/// pattern, generalized to an arbitrary count/position here) rather than
/// scored against a tent.
pub struct ThresholdGroup {
    pub count: usize,
    pub threshold: f64,
}

/// The metric_fn used by the SA driver: sum of per-district tent scores
/// (with sacrifice-group support), ranked ascending by the target party's
/// share so the worst districts for that party are the ones grouped/
/// sacrificed first. This is the Rust generalization of
/// `rep_voteshare_score`/`rep_voteshare_score_ranked`/`rep_voteshare_score_topn`
/// (or their `dem_` mirrors) into one configurable function — e.g. Texas's
/// "3 districts sacrificed at 0%, the rest at 55% R" is
/// `groups = [ThresholdGroup{count:3, threshold:0.0}, ThresholdGroup{count:k-3, threshold:0.55}]`
/// with `target = Party::Rep`.
/// `safe_threshold`/`bump_size`: the tent above is fully continuous (at
/// `share == threshold` both branches equal exactly 1.0 -- confirmed
/// identical to the original Julia `_district_score`), so it gives no
/// particular incentive to actually clear any specific bar, only to
/// approach the tent's own peak. `bump_size` adds a flat, discontinuous
/// reward the moment a district's share clears `safe_threshold`,
/// independent of the tent's target -- Metropolis-Hastings acceptance only
/// ever needs metric_new - metric_cur, so a discontinuity here is fine, and
/// it gives the walk an actual reason to finish crossing the counted bar
/// instead of being indifferent to which side it's on. Set `bump_size` to
/// 0.0 to recover the original behavior exactly.
#[allow(clippy::too_many_arguments)]
pub fn voteshare_score_grouped(
    node_to_dist: &[usize],
    k: usize,
    d_votes: &[f64],
    r_votes: &[f64],
    groups: &[ThresholdGroup],
    slope_down: f64,
    target: &Party,
    safe_threshold: f64,
    bump_size: f64,
) -> f64 {
    let mut d = vec![0.0; k];
    let mut r = vec![0.0; k];
    for (v, &dist) in node_to_dist.iter().enumerate() {
        d[dist] += d_votes[v];
        r[dist] += r_votes[v];
    }
    let mut shares: Vec<f64> = (0..k)
        .filter_map(|i| {
            let tot = d[i] + r[i];
            if tot <= 0.0 {
                None
            } else {
                Some(match target {
                    Party::Rep => r[i] / tot,
                    Party::Dem => d[i] / tot,
                })
            }
        })
        .collect();
    shares.sort_by(|a, b| a.partial_cmp(b).unwrap()); // ascending: worst-for-target first

    let mut score = 0.0;
    let mut idx = 0;
    for g in groups {
        for _ in 0..g.count {
            if idx >= shares.len() {
                break;
            }
            if g.threshold <= 0.0 {
                // sacrifice: reward packing the opposing party in, unconditionally
                score += 1.0 - shares[idx];
            } else {
                score += district_score(shares[idx], g.threshold, slope_down);
                if shares[idx] > safe_threshold {
                    score += bump_size;
                }
            }
            idx += 1;
        }
    }
    score
}

pub fn count_seats_above(node_to_dist: &[usize], k: usize, d_votes: &[f64], r_votes: &[f64], target: &Party, threshold: f64) -> usize {
    let mut d = vec![0.0; k];
    let mut r = vec![0.0; k];
    for (v, &dist) in node_to_dist.iter().enumerate() {
        d[dist] += d_votes[v];
        r[dist] += r_votes[v];
    }
    (0..k)
        .filter(|&i| {
            let tot = d[i] + r[i];
            if tot <= 0.0 {
                return false;
            }
            let share = match target {
                Party::Rep => r[i] / tot,
                Party::Dem => d[i] / tot,
            };
            share > threshold
        })
        .count()
}

pub fn county_splits(node_to_dist: &[usize], counties: &[i64]) -> usize {
    use std::collections::{HashMap, HashSet};
    let mut per_county: HashMap<i64, HashSet<usize>> = HashMap::new();
    for (v, &c) in counties.iter().enumerate() {
        per_county.entry(c).or_default().insert(node_to_dist[v]);
    }
    per_county.values().filter(|dists| dists.len() > 1).count()
}

pub fn total_county_splits(node_to_dist: &[usize], counties: &[i64]) -> usize {
    use std::collections::{HashMap, HashSet};
    let mut per_county: HashMap<i64, HashSet<usize>> = HashMap::new();
    for (v, &c) in counties.iter().enumerate() {
        per_county.entry(c).or_default().insert(node_to_dist[v]);
    }
    per_county.values().map(|dists| dists.len() - 1).sum()
}

/// Shahmizad & Buchanan's Proposition 1 "obvious lower bound": a county with
/// population `p_c` must have its vertices spread across at least
/// `ceil(p_c / pop_max)` districts (each district can hold at most
/// `pop_max` people), so it is split at least `ceil(p_c/pop_max) - 1` times
/// regardless of plan. Summing over counties gives a lower bound on
/// `total_county_splits` for any population-balanced plan using the same
/// `pop_max` cap.
pub fn county_splits_lower_bound(counties: &[i64], populations: &[f64], pop_max: f64) -> usize {
    use std::collections::HashMap;
    let mut per_county: HashMap<i64, f64> = HashMap::new();
    for (v, &c) in counties.iter().enumerate() {
        *per_county.entry(c).or_insert(0.0) += populations[v];
    }
    per_county.values().map(|&p| ((p / pop_max).ceil() as usize).saturating_sub(1)).sum()
}

pub fn cut_edges(edges: &[(usize, usize)], node_to_dist: &[usize]) -> usize {
    edges.iter().filter(|&&(u, v)| node_to_dist[u] != node_to_dist[v]).count()
}

/// Polsby-Popper score per district: `4*pi*Area/Perimeter^2`, in [0,1], 1.0
/// for a perfect circle (Belotti, Buchanan & Ezazipour). A district's area
/// is the sum of its precincts' `area`; its perimeter is the sum of each
/// member precinct's `boundary_perim` (its share of the *state's own* outer
/// border) plus the `shared_perim` of every cut edge touching it (an edge
/// whose two endpoints land in different districts -- an uncut internal
/// edge contributes nothing, since that boundary sits inside the district,
/// not on its edge).
pub fn district_polsby_popper(
    graph: &crate::graph::Graph,
    areas: &[f64],
    boundary_perims: &[f64],
    node_to_dist: &[usize],
    k: usize,
) -> Vec<f64> {
    let mut area = vec![0.0; k];
    let mut perim = vec![0.0; k];
    for (v, &d) in node_to_dist.iter().enumerate() {
        area[d] += areas[v];
        perim[d] += boundary_perims[v];
    }
    for &(u, v) in &graph.edges {
        let (du, dv) = (node_to_dist[u], node_to_dist[v]);
        if du != dv {
            let key = if u < v { (u, v) } else { (v, u) };
            let p = graph.edge_perim.get(&key).copied().unwrap_or(0.0);
            perim[du] += p;
            perim[dv] += p;
        }
    }
    (0..k)
        .map(|i| if perim[i] <= 0.0 { 0.0 } else { 4.0 * std::f64::consts::PI * area[i] / (perim[i] * perim[i]) })
        .collect()
}

/// Which plan-level aggregate of the per-district Polsby-Popper scores to
/// optimize -- the three "scorers" from Belotti/Buchanan/Ezazipour, each of
/// which ranks *plans* differently even though they all rank a *single*
/// district's shape identically (all are monotonic transforms of PP for one
/// district; they diverge once you aggregate across k districts, since the
/// transform is applied before averaging -- Jensen's inequality).
pub enum CompactnessScoreType {
    /// Straight average of PP -- "the usual number reported in court."
    AvgPp,
    /// Average of 1/PP ("L^-1 average" -- Duchin 2018, Chikina et al. 2017).
    /// Buchanan's own MISOCP optimizes this, not straight-average PP,
    /// specifically because it "attach[es] a heavier penalty to plans with
    /// one extremely low score among the districts" and is convex (usable
    /// directly in their cone program).
    AvgInvPp,
    /// Average Schwartzberg score, `P/sqrt(4*pi*A) = sqrt(1/PP)` (Schwartzberg
    /// 1965) -- the square root sits *between* AvgPp and AvgInvPp in how
    /// harshly it penalizes a single bad district.
    Schwartzberg,
}

/// Returns a value to *maximize* regardless of `score_type`, even though
/// AvgInvPp/Schwartzberg are naturally "lower is better" in the paper's own
/// framing (1/PP and sqrt(1/PP) are both minimized at 1.0, for a circle,
/// and grow for less compact shapes) -- negated here so every score_type
/// plugs into the same maximizing SA loop without a sign flip at the call
/// site. A degenerate (non-positive) PP is treated as an arbitrarily bad
/// district rather than dividing by zero/producing NaN, which would corrupt
/// the log-acceptance test.
pub fn compactness_score(pp: &[f64], score_type: &CompactnessScoreType) -> f64 {
    let k = pp.len() as f64;
    const DEGENERATE_PENALTY: f64 = 1e6;
    match score_type {
        CompactnessScoreType::AvgPp => pp.iter().sum::<f64>() / k,
        CompactnessScoreType::AvgInvPp => {
            -pp.iter().map(|&p| if p <= 0.0 { DEGENERATE_PENALTY } else { 1.0 / p }).sum::<f64>() / k
        }
        CompactnessScoreType::Schwartzberg => {
            -pp.iter().map(|&p| if p <= 0.0 { DEGENERATE_PENALTY } else { (1.0 / p).sqrt() }).sum::<f64>() / k
        }
    }
}
