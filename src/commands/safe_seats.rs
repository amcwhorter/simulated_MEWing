use crate::energy::{
    Party, ThresholdGroup, count_seats_above, county_splits, cut_edges, voteshare_score_grouped,
};
use crate::mew::{MewState, mew_step_optimize};
use crate::sa::scheduled_beta;
use crate::cli::{flips_writer, Common, resolve, load_state, print_result};
use clap::Args as ClapArgs;
use crate::tree::{build_state_from_assignment, recursive_tree_part};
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
    /// Districts to concede (packed with the other party).
    #[arg(long, default_value_t = 0)]
    pub n_sacrifice: usize,
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 100.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 1000.0)]
    pub beta_end: f64,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, target_threshold, safe_threshold, slope_down, bump_size, n_sacrifice, beta_start, beta_end, .. } = a;

    let spec = resolve(&common);
    let k = spec.k;

    // Optional beta-range override (args 9/10), for exploratory runs (e.g.
    // the state-space flip-size-vs-beta analysis) that want a wider dynamic
    // range than a state's own tuned production schedule -- defaults to
    // spec's own values so every existing positional call site (which never
    // passes these) is unaffected.

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    println!(
        "n={}, edges={}, k={k}, edges_with_perim={}/{}",
        graph.n,
        graph.edges.len(),
        graph.edge_perim.len(),
        graph.edges.len()
    );

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let d_votes: Vec<f64> = node_data.iter().map(|d| d.d_votes).collect();
    let r_votes: Vec<f64> = node_data.iter().map(|d| d.r_votes).collect();
    let counties: Vec<i64> = node_data.iter().map(|d| d.county).collect();

    let total_pop: f64 = populations.iter().sum();
    let pop_ideal = total_pop / k as f64;
    let epsilon = spec.epsilon;

    let mut rng = crate::cli::make_rng(&common, "");

    println!("Building initial population-balanced partition (recursive tree part)...");
    let initial_ntd = recursive_tree_part(&graph, &populations, k, epsilon, &mut rng);
    {
        let mut pops = vec![0.0; k];
        for (v, &d) in initial_ntd.iter().enumerate() {
            pops[d] += populations[v];
        }
        for (d, &p) in pops.iter().enumerate() {
            let dev = (p - pop_ideal) / pop_ideal;
            println!("  district {d}: pop={p:.0} deviation={dev:+.4} ({})", if dev.abs() < epsilon { "OK" } else { "OUT OF BAND" });
        }
    }

    println!("Building initial spanning tree + marked edges...");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &initial_ntd, k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

    let groups = if n_sacrifice > 0 {
        vec![
            ThresholdGroup { count: n_sacrifice, threshold: 0.0 },
            ThresholdGroup { count: k - n_sacrifice, threshold: target_threshold },
        ]
    } else {
        vec![ThresholdGroup { count: k, threshold: target_threshold }]
    };
    let metric_fn = |ntd: &[usize]| -> f64 {
        voteshare_score_grouped(ntd, k, &d_votes, &r_votes, &groups, slope_down, &spec.target_party, safe_threshold, bump_size)
    };

    let record_every = (n_iters / 200).max(1);

    let party_label = match spec.target_party {
        Party::Rep => "max_rep",
        Party::Dem => "max_dem",
    };
    // Subfolder per target config, not just per run -- once we're varying
    // target_threshold/safe_threshold/slope_down across experiments, runs
    // with different configs must not land in the same directory.
    // basis points (threshold*10000 as an integer), not whole percentage
    // points -- target=0.55 and target=0.5501 must not collide into the
    // same "target55" label.
    // Only append a beta-range suffix when it differs from the state's own
    // default -- keeps every pre-existing production run's directory name
    // byte-identical (no accidental collision/rename) when this override
    // isn't used.
    let beta_suffix = if (beta_start - spec.beta_start).abs() > 1e-9 || (beta_end - spec.beta_end).abs() > 1e-9 {
        format!("_beta{}to{}", beta_start as i64, beta_end as i64)
    } else {
        String::new()
    };
    let target_label = format!(
        "{party_label}_target{}_safe{}_slope{}_bump{}_sac{n_sacrifice}{beta_suffix}",
        (target_threshold * 10000.0).round() as i64,
        (safe_threshold * 10000.0).round() as i64,
        (slope_down * 10000.0).round() as i64,
        (bump_size * 10000.0).round() as i64
    );
    let run_dir = format!("{out}/{}/{target_label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,metric,target_safe_seats,target_majority_seats,cut_edges,county_splits").unwrap();
    let mut flips_file = flips_writer(&common, &run_dir);
    writeln!(flips_file, "step,node,new_district").unwrap();

    let sorted_target_shares = |ntd: &[usize]| -> Vec<f64> {
        let mut d = vec![0.0; k];
        let mut r = vec![0.0; k];
        for (v, &dist) in ntd.iter().enumerate() {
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
    };

    let mut metric_cur = metric_fn(&state.node_to_dist);
    let mut accepts = 0usize;
    let start_metric = metric_cur;
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_shares = sorted_target_shares(&state.node_to_dist);
    let mut best_ntd = state.node_to_dist.clone();
    let party_name = match spec.target_party {
        Party::Rep => "rep",
        Party::Dem => "dem",
    };

    println!(
        "Starting {} SA run {run_id}: {n_iters} steps, beta {}->{} (cosine). n_sacrifice={n_sacrifice}",
        spec.name, beta_start, beta_end
    );
    println!("Initial metric: {start_metric:.4}");

    let progress_every = (n_iters / 100).max(1).min(500);
    let mut tries_since_last = 0u64;
    let mut steps_since_last = 0u64;
    let mut accepts_since_last = 0u64;
    let t_start = std::time::Instant::now();

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &spec.schedule);
        let (new_metric, accepted, flip, tries_used) = mew_step_optimize(
            &mut state, &populations, epsilon, beta_cur, metric_cur, pop_ideal, &metric_fn, 200, &mut rng,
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
                best_shares = sorted_target_shares(&state.node_to_dist);
                best_ntd = state.node_to_dist.clone();
            }
        }

        if i % record_every == 0 || i == n_iters {
            let target_safe = count_seats_above(&state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold);
            let target_maj = count_seats_above(&state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, 0.50);
            let cuts = cut_edges(&graph.edges, &state.node_to_dist);
            let splits = county_splits(&state.node_to_dist, &counties);
            writeln!(trace_file, "{i},{beta_cur:.4},{metric_cur:.4},{target_safe},{target_maj},{cuts},{splits}").unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let avg_tries = tries_since_last as f64 / steps_since_last as f64;
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!(
                "step {i}/{n_iters} beta={beta_cur:.2} metric={metric_cur:.4} avg_tries={avg_tries:.1} local_accept={local_accept_rate:.3} steps/sec={steps_per_sec:.1}"
            );
            tries_since_last = 0;
            steps_since_last = 0;
            accepts_since_last = 0;
        }
    }

    let target_safe = count_seats_above(&state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, safe_threshold);
    let target_maj = count_seats_above(&state.node_to_dist, k, &d_votes, &r_votes, &spec.target_party, 0.50);
    println!(
        "Done. metric {start_metric:.4} -> {metric_cur:.4}; {party_name} safe seats (>{:.0}%) = {target_safe}/{k}; {party_name} seats (>50%) = {target_maj}/{k}",
        safe_threshold * 100.0
    );
    print!("Final {party_name}-shares (ascending): ");
    for s in &sorted_target_shares(&state.node_to_dist) {
        print!("{s:.4} ");
    }
    println!();
    print!("Best-metric {party_name}-shares (ascending, step {best_step}, metric {best_metric:.4}): ");
    for s in &best_shares {
        print!("{s:.4} ");
    }
    println!();
    println!("accepts: {accepts}/{n_iters} ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }

    println!("Trace: {run_dir}/sa_trace.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd, k, safe_threshold, None);
}
