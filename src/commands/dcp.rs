
use crate::dcp::{combiner_optimal_combine, combiner_optimal_combine_ex};
use crate::energy::{Party, ThresholdGroup, count_seats_above, voteshare_score_grouped};
use crate::mew::{MewState, mew_step_optimize_constrained};
use crate::sa::scheduled_beta;
use crate::cli::{flips_writer, Common, resolve, load_state, print_result};
use clap::Args as ClapArgs;
use crate::tree::{build_state_from_assignment, recursive_tree_part};
use std::cell::RefCell;
use std::fs::{self, File};
use std::io::Write;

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
    /// Weight of the subdistrict tent sum.
    #[arg(long, default_value_t = 1.0)]
    pub subdistrict_weight: f64,
    /// Weight of the combined-district tent sum.
    #[arg(long, default_value_t = 0.5)]
    pub combined_weight: f64,
    /// Penalty per quotient-graph edge.
    #[arg(long, default_value_t = 0.0)]
    pub quotient_penalty: f64,
    /// Weight of the seat count after the combine.
    #[arg(long, default_value_t = 0.0)]
    pub combiner_seats_weight: f64,
    /// Districts to concede (packed with the other party).
    #[arg(long, default_value_t = 0)]
    pub n_sacrifice: usize,
    /// Also concede 2n subdistricts.
    #[arg(long)]
    pub symmetric_sacrifice: bool,
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 100.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 1000.0)]
    pub beta_end: f64,
    /// The combiner minimizes the number of combined districts where the
    /// definer's share is above this. Default: the safe threshold, so the
    /// combiner minimizes the definer's safe seats. 0.5 minimizes wins.
    #[arg(long)]
    pub combiner_threshold: Option<f64>,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, target_threshold, safe_threshold, slope_down, bump_size, subdistrict_weight, combined_weight, quotient_penalty, combiner_seats_weight, n_sacrifice, symmetric_sacrifice, beta_start, beta_end, combiner_threshold, .. } = a;
    let combiner_threshold = combiner_threshold.unwrap_or(safe_threshold);

    let spec = resolve(&common);
    let k = spec.k;
    let two_k = 2 * k;

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    println!("n={}, edges={}, k={k} (DCP subdistricts=2k={two_k})", graph.n, graph.edges.len());

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let d_votes: Vec<f64> = node_data.iter().map(|d| d.d_votes).collect();
    let r_votes: Vec<f64> = node_data.iter().map(|d| d.r_votes).collect();

    let total_pop: f64 = populations.iter().sum();
    // Population balance is enforced at the *subdistrict* level (2k pieces,
    // each targeting half a normal district's population) -- the combine
    // step then automatically produces population-balanced final districts
    // too, since it only ever sums two already-balanced subdistricts.
    let pop_ideal = total_pop / two_k as f64;
    let epsilon = spec.epsilon;

    let mut rng = crate::cli::make_rng(&common, "");

    println!("Building initial population-balanced {two_k}-subdistrict partition (recursive tree part)...");
    let initial_ntd = recursive_tree_part(&graph, &populations, two_k, epsilon, &mut rng);

    println!("Building initial spanning tree + marked edges...");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &initial_ntd, two_k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

    assert!(n_sacrifice < k, "n_sacrifice must leave at least one non-sacrificed district");
    let groups = if n_sacrifice > 0 {
        vec![
            ThresholdGroup { count: n_sacrifice, threshold: 0.0 },
            ThresholdGroup { count: k - n_sacrifice, threshold: target_threshold },
        ]
    } else {
        vec![ThresholdGroup { count: k, threshold: target_threshold }]
    };
    let n_sub_sacrifice = if symmetric_sacrifice { 2 * n_sacrifice } else { 0 };
    assert!(
        n_sub_sacrifice < two_k,
        "symmetric n_sacrifice must leave at least one non-sacrificed subdistrict"
    );
    let subdistrict_groups = if n_sub_sacrifice > 0 {
        vec![
            ThresholdGroup { count: n_sub_sacrifice, threshold: 0.0 },
            ThresholdGroup { count: two_k - n_sub_sacrifice, threshold: target_threshold },
        ]
    } else {
        vec![ThresholdGroup { count: two_k, threshold: target_threshold }]
    };

    // Cache of the last `combiner_optimal_combine_ex` result, keyed
    // implicitly by call order: `mew_step_optimize_constrained` always calls
    // `metric_fn(&new_ntd)` immediately before `constraint_ok(&new_ntd)` for
    // the same `new_ntd`, so `constraint_ok` can read this instead of
    // re-running the blossom matching a second time per step.
    let last_combine_valid: RefCell<bool> = RefCell::new(true);

    let metric_fn = |ntd: &[usize]| -> f64 {
        let result = combiner_optimal_combine_ex(&graph, ntd, two_k, &d_votes, &r_votes, &spec.target_party, combiner_threshold);
        // Free (already-computed): quotient_edges' theoretical minimum is
        // two_k/2 (the quotient graph *being* a perfect matching), so
        // there's nothing to penalize at or below it.
        let quotient_bonus = -quotient_penalty * (result.quotient_edges as f64 - (two_k / 2) as f64).max(0.0);
        match result.combined {
            Some(combined) => {
                *last_combine_valid.borrow_mut() = true;
                let mut base = 0.0;
                if subdistrict_weight != 0.0 {
                    base += subdistrict_weight
                        * voteshare_score_grouped(ntd, two_k, &d_votes, &r_votes, &subdistrict_groups, slope_down, &spec.target_party, safe_threshold, bump_size);
                }
                if combined_weight != 0.0 {
                    base += combined_weight
                        * voteshare_score_grouped(&combined, k, &d_votes, &r_votes, &groups, slope_down, &spec.target_party, safe_threshold, bump_size);
                }
                // The paper's own "add one half of the number of seats won
                // by the defining party" term -- plain majority (>0.5), the
                // combiner's *actual* resulting matching, not the tent's own
                // (possibly different) target/safe threshold.
                let seats_bonus = if combiner_seats_weight != 0.0 {
                    combiner_seats_weight * count_seats_above(&combined, k, &d_votes, &r_votes, &spec.target_party, 0.5) as f64
                } else {
                    0.0
                };
                base + quotient_bonus + seats_bonus
            }
            None => {
                *last_combine_valid.borrow_mut() = false;
                f64::NEG_INFINITY
            }
        }
    };
    let constraint_ok = |_ntd: &[usize]| -> bool { *last_combine_valid.borrow() };

    // For reporting only (not perf-critical, called just at record points) --
    // reruns the combine step fresh rather than relying on the cache above,
    // since reporting happens outside the metric_fn/constraint_ok call pair.
    let combined_shares_sorted = |ntd: &[usize]| -> Option<Vec<f64>> {
        combiner_optimal_combine(&graph, ntd, two_k, &d_votes, &r_votes, &spec.target_party, combiner_threshold).map(|combined| {
            let mut d = vec![0.0; k];
            let mut r = vec![0.0; k];
            for (v, &dist) in combined.iter().enumerate() {
                d[dist] += d_votes[v];
                r[dist] += r_votes[v];
            }
            let mut shares: Vec<f64> = (0..k)
                .map(|i| match spec.target_party {
                    Party::Rep => r[i] / (d[i] + r[i]),
                    Party::Dem => d[i] / (d[i] + r[i]),
                })
                .collect();
            shares.sort_by(|a, b| a.partial_cmp(b).unwrap());
            shares
        })
    };

    let record_every = (n_iters / 200).max(1);
    let party_label = match spec.target_party {
        Party::Rep => "max_rep",
        Party::Dem => "max_dem",
    };
    let target_label = format!(
        "{party_label}_target{}_safe{}_slope{}_bump{}_sw{}_cw{}_qp{}_csw{}_ct{}_sac{n_sacrifice}{}",
        (target_threshold * 10000.0).round() as i64,
        (safe_threshold * 10000.0).round() as i64,
        (slope_down * 10000.0).round() as i64,
        (bump_size * 10000.0).round() as i64,
        (subdistrict_weight * 10000.0).round() as i64,
        (combined_weight * 10000.0).round() as i64,
        (quotient_penalty * 10000.0).round() as i64,
        (combiner_seats_weight * 10000.0).round() as i64,
        (combiner_threshold * 10000.0).round() as i64,
        if symmetric_sacrifice { "_symsac" } else { "" }
    );
    let run_dir = format!("{out}/{}_dcp/{target_label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,metric,definer_safe_seats,definer_majority_seats,subdistrict_safe").unwrap();
    let mut flips_file = flips_writer(&common, &run_dir);
    writeln!(flips_file, "step,node,new_subdistrict").unwrap();

    let mut metric_cur = metric_fn(&state.node_to_dist);
    let mut accepts = 0usize;
    let start_metric = metric_cur;
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_shares = combined_shares_sorted(&state.node_to_dist);
    let mut best_sub_ntd = state.node_to_dist.clone();
    let party_name = match spec.target_party {
        Party::Rep => "rep",
        Party::Dem => "dem",
    };

    println!(
        "Starting {} DCP SA run {run_id}: {n_iters} steps, beta {}->{} (cosine), definer={party_name}.",
        spec.name, beta_start, beta_end
    );
    println!(
        "target={target_threshold} safe={safe_threshold} slope={slope_down} bump={bump_size} subdistrict_weight={subdistrict_weight} combined_weight={combined_weight} quotient_penalty={quotient_penalty} combiner_seats_weight={combiner_seats_weight} combiner_threshold={combiner_threshold}"
    );
    println!("Initial metric: {start_metric:.4}");

    let progress_every = (n_iters / 100).max(1).min(500);
    let mut tries_since_last = 0u64;
    let mut steps_since_last = 0u64;
    let mut accepts_since_last = 0u64;
    let t_start = std::time::Instant::now();

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &spec.schedule);
        let (new_metric, accepted, flip, tries_used) = mew_step_optimize_constrained(
            &mut state, &populations, epsilon, beta_cur, metric_cur, pop_ideal, &metric_fn, 200, &mut rng, &constraint_ok,
        );
        metric_cur = new_metric;
        tries_since_last += tries_used as u64;
        steps_since_last += 1;
        if accepted {
            accepts += 1;
            accepts_since_last += 1;
            for (node, dist) in &flip {
                writeln!(flips_file, "{i},{node},{dist}").unwrap();
            }
            if metric_cur > best_metric {
                best_metric = metric_cur;
                best_step = i;
                best_shares = combined_shares_sorted(&state.node_to_dist);
                best_sub_ntd = state.node_to_dist.clone();
            }
        }

        if i % record_every == 0 || i == n_iters {
            let (safe, maj) = match combined_shares_sorted(&state.node_to_dist) {
                Some(shares) => (
                    shares.iter().filter(|&&s| s > safe_threshold).count(),
                    shares.iter().filter(|&&s| s > 0.50).count(),
                ),
                None => (0, 0),
            };
            let sub_safe = count_seats_above(&state.node_to_dist, two_k, &d_votes, &r_votes, &spec.target_party, safe_threshold);
            writeln!(trace_file, "{i},{beta_cur:.4},{metric_cur:.4},{safe},{maj},{sub_safe}").unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let avg_tries = tries_since_last as f64 / steps_since_last as f64;
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            let quotient_edges = combiner_optimal_combine_ex(&graph, &state.node_to_dist, two_k, &d_votes, &r_votes, &spec.target_party, combiner_threshold).quotient_edges;
            println!(
                "step {i}/{n_iters} beta={beta_cur:.2} metric={metric_cur:.4} avg_tries={avg_tries:.1} local_accept={local_accept_rate:.3} steps/sec={steps_per_sec:.1} quotient_edges={quotient_edges} (min={}) sub_safe={}/{two_k}",
                two_k / 2,
                count_seats_above(&state.node_to_dist, two_k, &d_votes, &r_votes, &spec.target_party, safe_threshold)
            );
            tries_since_last = 0;
            steps_since_last = 0;
            accepts_since_last = 0;
        }
    }

    let final_shares = combined_shares_sorted(&state.node_to_dist);
    let (final_safe, final_maj) = match &final_shares {
        Some(shares) => (
            shares.iter().filter(|&&s| s > safe_threshold).count(),
            shares.iter().filter(|&&s| s > 0.50).count(),
        ),
        None => (0, 0),
    };
    // Sanity cross-check against energy::count_seats_above on the actual
    // combined assignment (not just the sorted-shares vector above) --
    // cheap, and catches a shares/assignment mismatch bug immediately
    // rather than silently reporting a wrong number.
    if let Some(combined) = combiner_optimal_combine(&graph, &state.node_to_dist, two_k, &d_votes, &r_votes, &spec.target_party, combiner_threshold) {
        let cross_check = count_seats_above(&combined, k, &d_votes, &r_votes, &spec.target_party, safe_threshold);
        assert_eq!(cross_check, final_safe, "final safe-seat count mismatch between reporting paths");
    }

    println!(
        "Done. metric {start_metric:.4} -> {metric_cur:.4}; {party_name} safe seats (>{:.0}%, post-combine) = {final_safe}/{k}; {party_name} seats (>50%, post-combine) = {final_maj}/{k}",
        safe_threshold * 100.0
    );
    print!("Final combined {party_name}-shares (ascending): ");
    match &final_shares {
        Some(shares) => {
            for s in shares {
                print!("{s:.4} ");
            }
        }
        None => print!("(no legal combiner move exists for the final subdistrict plan)"),
    }
    println!();
    print!("Best-metric combined {party_name}-shares (ascending, step {best_step}, metric {best_metric:.4}): ");
    match &best_shares {
        Some(shares) => {
            for s in shares {
                print!("{s:.4} ");
            }
        }
        None => print!("(none recorded)"),
    }
    println!();
    println!("accepts: {accepts}/{n_iters} ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);

    let mut best_sub_assign_file = File::create(format!("{run_dir}/best_subdistrict_assignment.csv")).expect("create best subdistrict assignment file");
    writeln!(best_sub_assign_file, "node,subdistrict").unwrap();
    for (v, &d) in best_sub_ntd.iter().enumerate() {
        writeln!(best_sub_assign_file, "{v},{d}").unwrap();
    }
    let mut best_combined_assign_file = File::create(format!("{run_dir}/best_combined_assignment.csv")).expect("create best combined assignment file");
    writeln!(best_combined_assign_file, "node,district").unwrap();
    let mut best_matching_file = File::create(format!("{run_dir}/best_subdistrict_to_combined.csv")).expect("create best subdistrict-to-combined matching file");
    writeln!(best_matching_file, "subdistrict,combined_district").unwrap();
    let combine_result = combiner_optimal_combine_ex(&graph, &best_sub_ntd, two_k, &d_votes, &r_votes, &spec.target_party, combiner_threshold);
    match (combine_result.combined, combine_result.subdistrict_to_combined) {
        (Some(combined), Some(sub_to_combined)) => {
            print_result(&spec, &graph, &node_data, &combined, k, safe_threshold, None);
            for (v, &d) in combined.iter().enumerate() {
                writeln!(best_combined_assign_file, "{v},{d}").unwrap();
            }
            for (sub, &d) in sub_to_combined.iter().enumerate() {
                writeln!(best_matching_file, "{sub},{d}").unwrap();
            }
        }
        _ => println!("(no legal combiner move exists for the best subdistrict plan -- best_combined_assignment.csv/best_subdistrict_to_combined.csv left header-only)"),
    }

    println!("Trace: {run_dir}/sa_trace.csv, best subdistrict assignment: {run_dir}/best_subdistrict_assignment.csv, best combined assignment: {run_dir}/best_combined_assignment.csv, best matching: {run_dir}/best_subdistrict_to_combined.csv");
}
