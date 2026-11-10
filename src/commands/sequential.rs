use crate::energy::{
    CompactnessScoreType, Party, ThresholdGroup, compactness_score, count_seats_above, cut_edges,
    district_polsby_popper, total_county_splits, voteshare_score_grouped,
};
use crate::mew::{
    MewState, mew_step_optimize, mew_step_optimize_constrained, mew_step_optimize_weighted,
    mew_step_optimize_weighted_constrained, mew_step_forest_energy_constrained,
};
use crate::sa::{Schedule, scheduled_beta};
use crate::cli::{Common, resolve, load_state, print_result, require_counties, require_geometry};
use clap::Args as ClapArgs;
use crate::tree::{build_state_from_assignment, recursive_tree_part};
use rand::Rng;
use std::fs::{self, File};
use std::io::Write;

fn min_target_share(ntd: &[usize], k: usize, d_votes: &[f64], r_votes: &[f64], target_party: &Party) -> f64 {
    let mut d = vec![0.0; k];
    let mut r = vec![0.0; k];
    for (v, &dist) in ntd.iter().enumerate() {
        d[dist] += d_votes[v];
        r[dist] += r_votes[v];
    }
    (0..k)
        .map(|i| {
            let tot = d[i] + r[i];
            if tot <= 0.0 {
                return 0.0;
            }
            match target_party {
                Party::Rep => r[i] / tot,
                Party::Dem => d[i] / tot,
            }
        })
        .fold(f64::INFINITY, f64::min)
}

// Hard-reject constraints are implemented via `mew_step_optimize_constrained`
// (mew.rs), which folds the check into the existing cheap edge-based revert
// path instead of cloning the full MewState every step -- an earlier
// version here did a full `state.clone()` (all n `tree_adj` HashSets) per
// step regardless of outcome, which measured ~2.5x slower than the
// unconstrained phase. See that function's doc comment for the full
// rationale.
//
// Per-step constraints are built as `count_seats_above(new_ntd) >=
// pre_step_safe_count` (a scalar captured by value, not a full pre-state
// snapshot) -- district *labels* are not stable across steps
// (`compute_node_to_dist` relabels by BFS order from node 0 every time), so
// "did district 3 specifically regress" isn't meaningful; "did the *count*
// of districts satisfying some property decrease" is the label-invariant
// version, and only needs one integer from before the step, not the whole
// prior partition.

fn report(label: &str, ntd: &[usize], k: usize, d_votes: &[f64], r_votes: &[f64], target_party: &Party, safe_threshold: f64, counties: &[i64], graph_edges: &[(usize, usize)], areas: &[f64], boundary_perims: &[f64], graph: &crate::graph::Graph) {
    let safe = count_seats_above(ntd, k, d_votes, r_votes, target_party, safe_threshold);
    let maj = count_seats_above(ntd, k, d_votes, r_votes, target_party, 0.50);
    let min_share = min_target_share(ntd, k, d_votes, r_votes, target_party);
    let splits = total_county_splits(ntd, counties);
    let pp = district_polsby_popper(graph, areas, boundary_perims, ntd, k);
    let avg_pp = pp.iter().sum::<f64>() / k as f64;
    let cuts = cut_edges(graph_edges, ntd);
    println!(
        "[{label}] safe={safe}/{k} majority={maj}/{k} min_share={min_share:.4} splits={splits} avg_pp={avg_pp:.4} cut_edges={cuts}"
    );
}

fn run_phase(
    phase_name: &str,
    state: &mut MewState,
    populations: &[f64],
    epsilon: f64,
    pop_ideal: f64,
    beta_start: f64,
    beta_end: f64,
    n_iters: usize,
    metric_fn: &dyn Fn(&[usize]) -> f64,
    // (count_fn, constraint(pre_count, post_count, proposed_ntd)) -- count_fn
    // computes the one scalar whose *regression* the constraint guards
    // against (e.g. safe-seat count). The *pre*-step value is tracked as
    // running state (a Cell, updated only on actual accept) rather than
    // recomputed by a fresh full scan every iteration -- it only ever
    // changes when the state changes. count_fn is still called once per
    // step regardless, but only on the *proposed* partition, and that
    // single call's result does double duty: it feeds the constraint check
    // AND (if accepted) becomes next iteration's cached pre-value, so
    // there's exactly one scan per step for this signal, not two.
    // `proposed_ntd` is also handed to the constraint for any OTHER
    // (non-regression, e.g. absolute-cap) checks it needs to make, like
    // Phase 3's splits ceiling -- those aren't cacheable the same way since
    // they're compared against a fixed constant, not a changing prior
    // value, so there's no redundant scan to eliminate there.
    step_constraint: Option<(&dyn Fn(&[usize]) -> usize, &dyn Fn(usize, usize, &[usize]) -> bool)>,
    // Same-county spanning-tree edge-weight bias (see mew.rs's
    // `mew_step_optimize_weighted`'s doc comment) -- None means plain
    // (unweighted) behavior, unchanged from before this parameter existed.
    // Only meaningful for the county-splits phase; every other phase in
    // this file passes None.
    edge_weight: Option<&dyn Fn(usize, usize) -> f64>,
    rng: &mut impl Rng,
    trace_file: &mut File,
    record_every: usize,
    reporters: &dyn Fn(&[usize]) -> String,
) -> Vec<usize> {
    let mut metric_cur = metric_fn(&state.node_to_dist);
    let mut best_metric = metric_cur;
    let mut best_ntd = state.node_to_dist.clone();
    let mut accepts = 0usize;
    let t_start = std::time::Instant::now();
    let progress_every = (n_iters / 50).max(1).min(2000);
    let pre_count_cache = step_constraint.map(|(count_fn, _)| std::cell::Cell::new(count_fn(&state.node_to_dist)));
    snap(phase_name, 0, &state.node_to_dist);

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &Schedule::Cosine);
        let (new_metric, accepted, _flip, _tries) = match (step_constraint, edge_weight) {
            (Some((count_fn, constraint_fn)), Some(w)) => {
                let cache = pre_count_cache.as_ref().unwrap();
                let c = |ntd: &[usize]| {
                    let post_count = count_fn(ntd);
                    let ok = constraint_fn(cache.get(), post_count, ntd);
                    if ok {
                        cache.set(post_count);
                    }
                    ok
                };
                mew_step_optimize_weighted_constrained(state, populations, epsilon, beta_cur, metric_cur, pop_ideal, metric_fn, 200, rng, w, &c)
            }
            (Some((count_fn, constraint_fn)), None) => {
                let cache = pre_count_cache.as_ref().unwrap();
                let c = |ntd: &[usize]| {
                    let post_count = count_fn(ntd);
                    let ok = constraint_fn(cache.get(), post_count, ntd);
                    // Safe to cache here even though the surrounding
                    // Metropolis-Hastings test hasn't been checked yet:
                    // mew_step_optimize_constrained only calls this closure
                    // as the second half of `mh_test && constraint_ok(..)`,
                    // so `ok == true` here always means the step as a whole
                    // is about to be accepted.
                    if ok {
                        cache.set(post_count);
                    }
                    ok
                };
                mew_step_optimize_constrained(state, populations, epsilon, beta_cur, metric_cur, pop_ideal, metric_fn, 200, rng, &c)
            }
            (None, Some(w)) => mew_step_optimize_weighted(state, populations, epsilon, beta_cur, metric_cur, pop_ideal, metric_fn, 200, rng, w),
            (None, None) => mew_step_optimize(state, populations, epsilon, beta_cur, metric_cur, pop_ideal, metric_fn, 200, rng),
        };
        metric_cur = new_metric;
        snap(phase_name, i, &state.node_to_dist);
        if accepted {
            accepts += 1;
            if metric_cur > best_metric {
                best_metric = metric_cur;
                best_ntd = state.node_to_dist.clone();
            }
        }
        if i % record_every == 0 || i == n_iters {
            writeln!(trace_file, "{phase_name},{i},{beta_cur:.4},{metric_cur:.4},{}", reporters(&state.node_to_dist)).unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!("  [{phase_name}] step {i}/{n_iters} beta={beta_cur:.2} metric={metric_cur:.4} accept_rate={:.3} steps/sec={steps_per_sec:.1}", accepts as f64 / i as f64);
        }
    }
    println!("  [{phase_name}] done: {accepts}/{n_iters} accepted ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);
    best_ntd
}


/// Optional animation support: if SNAPSHOT_DIR is set, append the current assignment
/// (one line "step,l0,l1,...") to <dir>/snapshots_<phase>.csv every SNAPSHOT_EVERY steps
/// (default 30000) plus a few early steps and step 0. District labels are NOT stable
/// across steps (BFS relabeling), so consumers should color by district-level
/// quantities (e.g. vote share), not by label.
fn snap(phase: &str, i: usize, ntd: &[usize]) {
    use std::io::Write as _;
    static CFG: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
    let cfg = CFG.get_or_init(|| {
        std::env::var("SNAPSHOT_DIR").ok().map(|d| {
            let every = std::env::var("SNAPSHOT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(30000);
            (d, every)
        })
    });
    if let Some((dir, every)) = cfg {
        let early = matches!(i, 0 | 1000 | 3000 | 10000);
        if early || (i > 0 && i % *every == 0) {
            let _ = std::fs::create_dir_all(dir);
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/snapshots_{phase}.csv")) {
                let labels: Vec<String> = ntd.iter().map(|d| d.to_string()).collect();
                let _ = writeln!(f, "{i},{}", labels.join(","));
            }
        }
    }
}

#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Steps per chain.
    #[arg(long = "n-steps", default_value_t = 10_000_000)]
    pub n_iters: usize,
    /// Peak of the tent function.
    #[arg(long, default_value_t = 0.55)]
    pub target_threshold: f64,
    /// A district is safe at or above this share.
    #[arg(long, default_value_t = 0.55)]
    pub safe_threshold: f64,
    /// Tent slope above the peak.
    #[arg(long, default_value_t = 0.5)]
    pub slope_down: f64,
    /// Tent bonus at the peak.
    #[arg(long, default_value_t = 0.1)]
    pub bump_size: f64,
    /// Districts to concede (packed with the other party).
    #[arg(long, default_value_t = 0)]
    pub n_sacrifice: usize,
    #[arg(long, default_value_t = 500.0)]
    pub compact_beta_start: f64,
    #[arg(long, default_value_t = 5000.0)]
    pub compact_beta_end: f64,
    /// Default 1 for tree-weight, 10 for forest.
    #[arg(long)]
    pub splits_beta_start: Option<f64>,
    /// Default 15 for tree-weight, 100 for forest.
    #[arg(long)]
    pub splits_beta_end: Option<f64>,
    /// Tree-weight bias toward same-county edges in the splits phase.
    #[arg(long, default_value_t = 10.0)]
    pub same_county_weight: f64,
    /// tree-weight (the paper table) or forest.
    #[arg(long, default_value = "tree-weight")]
    pub phase2_energy: String,
    /// vsc, svc or combined.
    #[arg(long, default_value = "vsc")]
    pub phase_order: String,
    /// Weight of the splits term for --phase-order combined.
    #[arg(long, default_value_t = 1.0)]
    pub splits_weight: f64,
    /// Start from this plan instead of a random one.
    #[arg(long)]
    pub warm_start: Option<String>,
    /// With --warm-start, skip the safe-seat phase.
    #[arg(long)]
    pub skip_phase1: bool,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, target_threshold, safe_threshold, slope_down, bump_size, n_sacrifice, compact_beta_start, compact_beta_end, same_county_weight, phase_order, splits_weight, skip_phase1, splits_beta_start, splits_beta_end, phase2_energy, warm_start, .. } = a;
    assert!(phase2_energy == "tree-weight" || phase2_energy == "forest", "--phase2-energy must be tree-weight or forest");
    let forest = phase2_energy == "forest";
    let splits_beta_start = splits_beta_start.unwrap_or(if forest { 10.0 } else { 1.0 });
    let splits_beta_end = splits_beta_end.unwrap_or(if forest { 100.0 } else { 15.0 });
    let warm_start_path = warm_start;
    // The splits cap is always the value the splits phase itself reached.
    let enacted_splits: usize = 0;
    let strict_splits_cap = true;
    let score_type = CompactnessScoreType::AvgPp;

    let spec = resolve(&common);
    let k = spec.k;

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    require_counties(&spec);
    let (graph, node_data) = load_state(&spec);
    require_geometry(&graph, &node_data);
    println!("n={}, edges={}, k={k}", graph.n, graph.edges.len());

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let d_votes: Vec<f64> = node_data.iter().map(|d| d.d_votes).collect();
    let r_votes: Vec<f64> = node_data.iter().map(|d| d.r_votes).collect();
    let counties: Vec<i64> = node_data.iter().map(|d| d.county).collect();
    let areas: Vec<f64> = node_data.iter().map(|d| d.area).collect();
    let boundary_perims: Vec<f64> = node_data.iter().map(|d| d.boundary_perim).collect();

    let total_pop: f64 = populations.iter().sum();
    let pop_ideal = total_pop / k as f64;
    let epsilon = spec.epsilon;

    let mut rng = crate::cli::make_rng(&common, "");

    let initial_ntd = if let Some(path) = &warm_start_path {
        println!("Loading warm-start partition from {path}...");
        let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
        let mut ntd = vec![usize::MAX; graph.n];
        for line in text.lines().skip(1) {
            let mut parts = line.split(',');
            let node: usize = parts.next().unwrap().parse().unwrap();
            let dist: usize = parts.next().unwrap().parse().unwrap();
            ntd[node] = dist;
        }
        assert!(ntd.iter().all(|&d| d != usize::MAX), "warm-start file missing some nodes");
        assert_eq!(ntd.iter().collect::<crate::det::HashSet<_>>().len(), k, "warm-start file doesn't have exactly k districts");
        ntd
    } else {
        println!("Building initial population-balanced partition (recursive tree part)...");
        recursive_tree_part(&graph, &populations, k, epsilon, &mut rng)
    };
    println!("Building initial spanning tree + marked edges...");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &initial_ntd, k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

    let party_label = match spec.target_party {
        Party::Rep => "max_rep",
        Party::Dem => "max_dem",
    };
    let label = format!(
        "sequential_{party_label}_target{}_safe{}_slope{}_bump{}_sac{n_sacrifice}_enacted{enacted_splits}_order{phase_order}_sw{}_ccw{}",
        (target_threshold * 10000.0).round() as i64,
        (safe_threshold * 10000.0).round() as i64,
        (slope_down * 10000.0).round() as i64,
        (bump_size * 10000.0).round() as i64,
        (splits_weight * 100.0).round() as i64,
        same_county_weight as i64,
    );
    let run_dir = format!("{out}/{}/{label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "phase,step,beta,metric,safe_seats,majority_seats,min_share,total_splits,avg_pp,cut_edges").unwrap();

    let reporters = |ntd: &[usize]| -> String {
        let safe = count_seats_above(ntd, k, &d_votes, &r_votes, &spec.target_party, safe_threshold);
        let maj = count_seats_above(ntd, k, &d_votes, &r_votes, &spec.target_party, 0.50);
        let min_share = min_target_share(ntd, k, &d_votes, &r_votes, &spec.target_party);
        let splits = total_county_splits(ntd, &counties);
        let pp = district_polsby_popper(&graph, &areas, &boundary_perims, ntd, k);
        let avg_pp = pp.iter().sum::<f64>() / k as f64;
        let cuts = cut_edges(&graph.edges, ntd);
        format!("{safe},{maj},{min_share:.4},{splits},{avg_pp:.4},{cuts}")
    };

    report("start", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);

    // ---- Order-independent objective definitions ----
    assert!(n_sacrifice < k, "n_sacrifice must leave at least one non-sacrificed district");
    let groups = if n_sacrifice > 0 {
        vec![
            ThresholdGroup { count: n_sacrifice, threshold: 0.0 },
            ThresholdGroup { count: k - n_sacrifice, threshold: target_threshold },
        ]
    } else {
        vec![ThresholdGroup { count: k, threshold: target_threshold }]
    };
    let voteshare_metric = |ntd: &[usize]| -> f64 {
        voteshare_score_grouped(ntd, k, &d_votes, &r_votes, &groups, slope_down, &spec.target_party, safe_threshold, bump_size)
    };
    let splits_metric = |ntd: &[usize]| -> f64 { -(total_county_splits(ntd, &counties) as f64) };
    let edge_weight = |u: usize, v: usize| -> f64 {
        if counties[u] == counties[v] { same_county_weight } else { 1.0 }
    };
    let safe_count = |ntd: &[usize]| -> usize { count_seats_above(ntd, k, &d_votes, &r_votes, &spec.target_party, safe_threshold) };
    let splits_count = |ntd: &[usize]| -> usize { total_county_splits(ntd, &counties) };
    let compactness_metric = |ntd: &[usize]| -> f64 {
        let pp = district_polsby_popper(&graph, &areas, &boundary_perims, ntd, k);
        compactness_score(&pp, &score_type)
    };

    #[allow(unused_assignments)]
    let mut best_ntd_final: Vec<usize> = Vec::new();

    let save_phase_best = |phase_name: &str, ntd: &[usize]| {
        let mut f = File::create(format!("{run_dir}/best_assignment_{phase_name}.csv")).expect("create phase best assignment file");
        writeln!(f, "node,district").unwrap();
        for (v, &d) in ntd.iter().enumerate() {
            writeln!(f, "{v},{d}").unwrap();
        }
    };

    if phase_order == "combined" {
        // ---- Phase 1: voteshare + splits combined, splits-calibrated
        // schedule (chosen over the standard voteshare schedule because
        // splits improvements need the lower beta_end to keep finding rare
        // configurations -- see splits_beta_start/end's doc comment; the
        // voteshare tent term still improves fine at this schedule, just
        // via the same beta path as splits rather than its own), no hard
        // reject (first phase). ----
        let combined_metric = |ntd: &[usize]| -> f64 { voteshare_metric(ntd) + splits_weight * splits_metric(ntd) };
        println!("\n=== Phase 1: voteshare + splits combined (splits_weight={splits_weight}), same-county tree weight={same_county_weight}, splits-calibrated schedule beta {splits_beta_start}->{splits_beta_end}, no hard reject (first phase) ===");
        let phase1_best = run_phase("phase1_combined", &mut state, &populations, epsilon, pop_ideal, splits_beta_start, splits_beta_end, n_iters, &combined_metric, None, Some(&edge_weight), &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
        save_phase_best("phase1_combined", &phase1_best);
        report("after phase 1 (combined)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);

        // ---- Phase 2: compactness only, compactness schedule, hard reject
        // if splits > max(enacted, Phase 1's actual ending value) OR the
        // safe-seat count would decrease -- same cap logic as the other
        // orders' final phase. ----
        let phase1_ending_splits = splits_count(&state.node_to_dist);
        let phase2_splits_cap = if strict_splits_cap { phase1_ending_splits } else { enacted_splits.max(phase1_ending_splits) };
        if strict_splits_cap {
            println!("  NOTE: strict_splits_cap set -- Phase 2's cap held at Phase 1's own result ({phase1_ending_splits}), not maxed with enacted ({enacted_splits}).");
        } else if phase1_ending_splits > enacted_splits {
            println!("  NOTE: Phase 1 ended at {phase1_ending_splits} splits, above the enacted baseline of {enacted_splits} -- Phase 2's cap set to {phase2_splits_cap} (Phase 1's own result) instead of freezing.");
        }
        let phase2_constraint = |pre_count: usize, post_count: usize, ntd: &[usize]| -> bool {
            post_count >= pre_count && total_county_splits(ntd, &counties) <= phase2_splits_cap
        };
        println!("\n=== Phase 2: compactness (avg_pp) only, compactness schedule beta {compact_beta_start}->{compact_beta_end}, hard reject if splits > {phase2_splits_cap} OR safe-seat count would decrease ===");
        best_ntd_final = run_phase("phase2_compactness", &mut state, &populations, epsilon, pop_ideal, compact_beta_start, compact_beta_end, n_iters, &compactness_metric, Some((&safe_count, &phase2_constraint)), None, &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
        report("after phase 2 (final)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);
    } else if phase_order == "svc" {
        // ---- Phase A: county splits only, splits-calibrated schedule, NO
        // hard reject -- nothing to protect yet, so this can search as
        // freely as the standalone splits.rs runs did. ----
        println!("\n=== Phase A: county splits only (splits-first order), splits-calibrated schedule beta {splits_beta_start}->{splits_beta_end}, no hard reject (first phase) ===");
        let phase_a_best = run_phase("phaseA_splits", &mut state, &populations, epsilon, pop_ideal, splits_beta_start, splits_beta_end, n_iters, &splits_metric, None, Some(&edge_weight), &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
        save_phase_best("phaseA_splits", &phase_a_best);
        report("after phase A (splits)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);

        // ---- Phase B: voteshare only, standard schedule, hard reject any
        // increase in splits beyond Phase A's ending count. ----
        let phase_a_ending_splits = splits_count(&state.node_to_dist);
        let phase_b_constraint = |_pre_count: usize, post_count: usize, _ntd: &[usize]| -> bool { post_count <= phase_a_ending_splits };
        println!("\n=== Phase B: voteshare only (target={target_threshold}, safe={safe_threshold}), standard schedule beta {}->{}, hard reject if splits > {phase_a_ending_splits} ===", spec.beta_start, spec.beta_end);
        let phase_b_best = run_phase("phaseB_voteshare", &mut state, &populations, epsilon, pop_ideal, spec.beta_start, spec.beta_end, n_iters, &voteshare_metric, Some((&splits_count, &phase_b_constraint)), None, &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
        save_phase_best("phaseB_voteshare", &phase_b_best);
        report("after phase B (voteshare)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);

        // ---- Phase C: compactness only, compactness schedule, hard reject
        // if splits > max(enacted, Phase B's actual ending value) OR the
        // safe-seat count would decrease -- same cap logic as vsc's Phase 3
        // (see that branch's comment for the min()-vs-max() history). ----
        let phase_b_ending_splits = splits_count(&state.node_to_dist);
        let phase_c_splits_cap = if strict_splits_cap { phase_b_ending_splits } else { enacted_splits.max(phase_b_ending_splits) };
        if strict_splits_cap {
            println!("  NOTE: strict_splits_cap set -- Phase C's cap held at Phase B's own result ({phase_b_ending_splits}), not maxed with enacted ({enacted_splits}).");
        } else if phase_b_ending_splits > enacted_splits {
            println!("  NOTE: Phase B ended at {phase_b_ending_splits} splits, above the enacted baseline of {enacted_splits} -- Phase C's cap set to {phase_c_splits_cap} (Phase B's own result) instead of freezing.");
        }
        let phase_c_constraint = |pre_count: usize, post_count: usize, ntd: &[usize]| -> bool {
            post_count >= pre_count && total_county_splits(ntd, &counties) <= phase_c_splits_cap
        };
        println!("\n=== Phase C: compactness (avg_pp) only, compactness schedule beta {compact_beta_start}->{compact_beta_end}, hard reject if splits > {phase_c_splits_cap} OR safe-seat count would decrease ===");
        best_ntd_final = run_phase("phaseC_compactness", &mut state, &populations, epsilon, pop_ideal, compact_beta_start, compact_beta_end, n_iters, &compactness_metric, Some((&safe_count, &phase_c_constraint)), None, &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
        report("after phase C (final)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);
    } else {
        // ---- Phase 1: voteshare only, standard schedule, no hard reject ----
        if skip_phase1 && warm_start_path.is_some() {
            println!("\n=== Phase 1: SKIPPED (skip_phase1=1) -- using warm-started partition directly as Phase 1's output ===");
            report("after phase 1 (skipped, warm start)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);
        } else {
            println!("\n=== Phase 1: voteshare only (target={target_threshold}, safe={safe_threshold}), standard schedule beta {}->{} ===", spec.beta_start, spec.beta_end);
            let phase1_best = run_phase("phase1_voteshare", &mut state, &populations, epsilon, pop_ideal, spec.beta_start, spec.beta_end, n_iters, &voteshare_metric, None, None, &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
            save_phase_best("phase1_voteshare", &phase1_best);
            report("after phase 1", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);
        }

        // ---- Phase 2: county splits only, splits-calibrated schedule (NOT
        // spec.beta_start/beta_end -- see splits_beta_start/end's doc comment
        // above), hard reject if the safe-seat COUNT would decrease ----
        let phase2_constraint = |pre_count: usize, post_count: usize, _ntd: &[usize]| -> bool { post_count >= pre_count };
        println!("\n=== Phase 2: county splits only, splits-calibrated schedule beta {splits_beta_start}->{splits_beta_end}, hard reject if safe-seat count would decrease ===");
        let phase2_best = if phase2_energy == "forest" {
            println!("  (phase 2 energy = forest: within-county edges in T \\ marked, no tree-weight bias)");
            let within = |u: usize, v: usize| -> bool { counties[u] == counties[v] };
            let forest_energy = |st: &MewState| -> f64 {
                let marked: crate::det::HashSet<(usize, usize)> = st.marked_edges.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
                let mut e = 0.0;
                for u in 0..st.tree_adj.len() {
                    for &v in &st.tree_adj[u] {
                        if u < v && !marked.contains(&(u, v)) && within(u, v) {
                            e += 1.0;
                        }
                    }
                }
                e
            };
            let mut energy_cur = forest_energy(&state);
            let mut best_energy = energy_cur;
            let mut best_ntd = state.node_to_dist.clone();
            let cache = std::cell::Cell::new(safe_count(&state.node_to_dist));
            let t_start = std::time::Instant::now();
            snap("phase2_splits", 0, &state.node_to_dist);
            let mut accepts = 0usize;
            let record_every = (n_iters / 200).max(1);
            let progress_every = (n_iters / 50).max(1).min(2000);
            for i in 1..=n_iters {
                let beta_cur = scheduled_beta(i, n_iters, splits_beta_start, splits_beta_end, &Schedule::Cosine);
                let c = |ntd: &[usize]| {
                    let post = safe_count(ntd);
                    let ok = phase2_constraint(cache.get(), post, ntd);
                    if ok {
                        cache.set(post);
                    }
                    ok
                };
                let (e_new, accepted, _f, _t) = mew_step_forest_energy_constrained(&mut state, &populations, epsilon, beta_cur, energy_cur, pop_ideal, &within, 200, &mut rng, &c);
                energy_cur = e_new;
                snap("phase2_splits", i, &state.node_to_dist);
                if accepted {
                    accepts += 1;
                    if energy_cur > best_energy {
                        best_energy = energy_cur;
                        best_ntd = state.node_to_dist.clone();
                    }
                }
                if i % record_every == 0 || i == n_iters {
                    writeln!(trace_file, "phase2_splits,{i},{beta_cur:.4},{energy_cur:.4},{}", reporters(&state.node_to_dist)).unwrap();
                }
                if i % progress_every == 0 && crate::cli::progress_due() {
                    println!("  [phase2_splits/forest] step {i}/{n_iters} beta={beta_cur:.2} energy={energy_cur:.0} splits={} best_energy={best_energy:.0} accept_rate={:.3} steps/sec={:.1}", splits_count(&state.node_to_dist), accepts as f64 / i as f64, i as f64 / t_start.elapsed().as_secs_f64());
                }
            }
            println!("  [phase2_splits/forest] done: {accepts}/{n_iters} accepted");
            best_ntd
        } else {
            run_phase("phase2_splits", &mut state, &populations, epsilon, pop_ideal, splits_beta_start, splits_beta_end, n_iters, &splits_metric, Some((&safe_count, &phase2_constraint)), Some(&edge_weight), &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters)
        };
        save_phase_best("phase2_splits", &phase2_best);
        report("after phase 2", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);

        let phase2_ending_splits = total_county_splits(&state.node_to_dist, &counties);
        let phase3_splits_cap = if strict_splits_cap { phase2_ending_splits } else { enacted_splits.max(phase2_ending_splits) };
        if strict_splits_cap {
            println!("  NOTE: strict_splits_cap set -- Phase 3's cap held at Phase 2's own result ({phase2_ending_splits}), not maxed with enacted ({enacted_splits}).");
        } else if phase2_ending_splits > enacted_splits {
            println!("  NOTE: Phase 2 ended at {phase2_ending_splits} splits, above the enacted baseline of {enacted_splits} -- Phase 3's cap set to {phase3_splits_cap} (Phase 2's own result) instead of freezing.");
        }
        let phase3_constraint = |pre_count: usize, post_count: usize, ntd: &[usize]| -> bool {
            post_count >= pre_count && total_county_splits(ntd, &counties) <= phase3_splits_cap
        };
        println!("\n=== Phase 3: compactness (avg_pp) only, compactness schedule beta {compact_beta_start}->{compact_beta_end}, hard reject if splits > {phase3_splits_cap} OR safe-seat count would decrease ===");
        best_ntd_final = run_phase("phase3_compactness", &mut state, &populations, epsilon, pop_ideal, compact_beta_start, compact_beta_end, n_iters, &compactness_metric, Some((&safe_count, &phase3_constraint)), None, &mut rng, &mut trace_file, (n_iters / 200).max(1), &reporters);
        report("after phase 3 (final)", &state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold, &counties, &graph.edges, &areas, &boundary_perims, &graph);
    }

    let mut shares: Vec<f64> = {
        let mut d = vec![0.0; k];
        let mut r = vec![0.0; k];
        for (v, &dist) in state.node_to_dist.iter().enumerate() {
            d[dist] += d_votes[v];
            r[dist] += r_votes[v];
        }
        (0..k).map(|i| match spec.target_party { Party::Rep => r[i] / (d[i] + r[i]), Party::Dem => d[i] / (d[i] + r[i]) }).collect()
    };
    shares.sort_by(|a, b| a.partial_cmp(b).unwrap());
    print!("Final target-party shares (ascending): ");
    for s in &shares {
        print!("{s:.4} ");
    }
    println!();

    let mut assign_file = File::create(format!("{run_dir}/final_assignment.csv")).expect("create assignment file");
    writeln!(assign_file, "node,district").unwrap();
    for (v, &d) in state.node_to_dist.iter().enumerate() {
        writeln!(assign_file, "{v},{d}").unwrap();
    }

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd_final.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }

    println!("Trace: {run_dir}/sa_trace.csv, final assignment: {run_dir}/final_assignment.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd_final, k, safe_threshold, None);
}
