use crate::energy::{
    compactness_score, district_polsby_popper, droop_quota_seats, safe_seats, total_county_splits, CompactnessScoreType, Party,
};
use crate::mew::{mew_step_optimize_multimember_constrained, MewState};
use crate::sa::scheduled_beta;
use crate::cli::{Common, resolve, load_state, print_result};
use clap::Args as ClapArgs;
use crate::tree::build_state_from_assignment;
use std::fs::{self, File};
use std::io::{BufRead, Write};

#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Steps per chain.
    #[arg(long = "n-steps", default_value_t = 1_000_000)]
    pub n_iters: usize,
    /// Seats per district.
    #[arg(long)]
    pub magnitudes: String,
    /// Plan from `mew multimember-sequential`.
    #[arg(long)]
    pub warm_start: String,
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 500.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 5000.0)]
    pub beta_end: f64,
    #[arg(long, default_value_t = 0.05)]
    pub swing: f64,
    /// avg_pp, avg_inv_pp or schwartzberg.
    #[arg(long, default_value = "avg_pp")]
    pub objective: String,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, beta_start, beta_end, swing, magnitudes, warm_start, objective, .. } = a;
    let mut magnitudes: Vec<usize> = magnitudes.split(',').map(|x| x.trim().parse().expect("expected comma-separated integers")).collect();
    let warm_start_path = warm_start;
    let score_type_str = objective;
    let score_type = match score_type_str.as_str() {
        "avg_pp" => CompactnessScoreType::AvgPp,
        "avg_inv_pp" => CompactnessScoreType::AvgInvPp,
        "schwartzberg" => CompactnessScoreType::Schwartzberg,
        other => panic!("unknown score_type: {other}"),
    };

    let spec = resolve(&common);
    let k = magnitudes.len();
    let total_seats: usize = magnitudes.iter().sum();
    assert_eq!(total_seats, spec.k, "magnitudes {magnitudes:?} sum to {total_seats}, expected {}", spec.k);

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    println!("n={}, edges={}, magnitudes={magnitudes:?} (k={k} districts, {total_seats} seats total)", graph.n, graph.edges.len());

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let d_votes: Vec<f64> = node_data.iter().map(|d| d.d_votes).collect();
    let r_votes: Vec<f64> = node_data.iter().map(|d| d.r_votes).collect();
    let areas: Vec<f64> = node_data.iter().map(|d| d.area).collect();
    let boundary_perims: Vec<f64> = node_data.iter().map(|d| d.boundary_perim).collect();
    let counties: Vec<i64> = node_data.iter().map(|d| d.county).collect();

    let total_pop: f64 = populations.iter().sum();
    let pop_per_seat = total_pop / total_seats as f64;
    let epsilon = spec.epsilon;

    println!("Reading warm start from {warm_start_path}...");
    let file = File::open(&warm_start_path).expect("open warm start csv");
    let mut warm_ntd = vec![0usize; graph.n];
    for (i, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.unwrap();
        if i == 0 {
            continue; // header
        }
        let mut parts = line.split(',');
        let node: usize = parts.next().unwrap().parse().unwrap();
        let dist: usize = parts.next().unwrap().parse().unwrap();
        warm_ntd[node] = dist;
    }

    let mut rng = crate::cli::make_rng(&common, "");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &warm_ntd, k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

    // Same relabel-correction pattern as mmd.rs: MewState::new relabels via
    // BFS from node 0, decoupling the new labels from warm_ntd's original
    // ones. Derive the mapping, then infer each NEW label's magnitude from
    // its actual population (paired against the sorted magnitude multiset,
    // see module doc comment).
    let mut new_label_to_orig = vec![None; k];
    for v in 0..graph.n {
        let new_label = state.node_to_dist[v];
        new_label_to_orig[new_label].get_or_insert(warm_ntd[v]);
    }
    let new_label_to_orig: Vec<usize> = new_label_to_orig.into_iter().map(|o| o.expect("every new label must contain at least one node")).collect();

    let mut pops_by_orig = vec![0.0; k];
    for (v, &d) in warm_ntd.iter().enumerate() {
        pops_by_orig[d] += populations[v];
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| pops_by_orig[a].partial_cmp(&pops_by_orig[b]).unwrap());
    magnitudes.sort();
    let mut magnitude_by_orig = vec![0usize; k];
    for (rank, &orig) in order.iter().enumerate() {
        magnitude_by_orig[orig] = magnitudes[rank];
    }
    let magnitudes: Vec<usize> = new_label_to_orig.iter().map(|&o| magnitude_by_orig[o]).collect();
    let pop_targets: Vec<f64> = magnitudes.iter().map(|&m| pop_per_seat * m as f64).collect();
    println!("Relabel-corrected + inferred magnitudes={magnitudes:?}");

    {
        let mut pops = vec![0.0; k];
        for (v, &d) in state.node_to_dist.iter().enumerate() {
            pops[d] += populations[v];
        }
        for d in 0..k {
            let dev = (pops[d] - pop_targets[d]) / pop_targets[d];
            println!("  district {d}: pop={:.0} target={:.0} deviation={:.4} (epsilon={epsilon})", pops[d], pop_targets[d], dev);
        }
    }

    let (target_votes, other_votes): (&[f64], &[f64]) = match spec.target_party {
        Party::Dem => (&d_votes, &r_votes),
        Party::Rep => (&r_votes, &d_votes),
    };

    let safe_seat_count = |ntd: &[usize]| -> usize {
        let mut t = vec![0.0; k];
        let mut o = vec![0.0; k];
        for (v, &d) in ntd.iter().enumerate() {
            t[d] += target_votes[v];
            o[d] += other_votes[v];
        }
        (0..k).map(|d| safe_seats(t[d], o[d], magnitudes[d], swing).0).sum()
    };
    let raw_seats = |ntd: &[usize]| -> usize {
        let mut t = vec![0.0; k];
        let mut o = vec![0.0; k];
        for (v, &d) in ntd.iter().enumerate() {
            t[d] += target_votes[v];
            o[d] += other_votes[v];
        }
        (0..k).map(|d| droop_quota_seats(t[d], o[d], magnitudes[d]).0).sum()
    };

    let safe_floor = safe_seat_count(&state.node_to_dist);
    let splits_ceiling = total_county_splits(&state.node_to_dist, &counties);
    println!("Safe-seat floor (from warm start, held as a hard constraint): {safe_floor}/{total_seats}");
    println!("Splits ceiling (from warm start, held as a hard constraint): {splits_ceiling}");

    let metric_fn = |ntd: &[usize]| -> f64 {
        let pp = district_polsby_popper(&graph, &areas, &boundary_perims, ntd, k);
        compactness_score(&pp, &score_type)
    };
    let constraint_ok = |ntd: &[usize]| -> bool {
        safe_seat_count(ntd) >= safe_floor && total_county_splits(ntd, &counties) <= splits_ceiling
    };

    let record_every = (n_iters / 200).max(1);
    let mag_label = magnitudes.iter().map(|m| m.to_string()).collect::<Vec<_>>().join("_");
    let label = format!("mmd_cleanup_mag{mag_label}_beta{}to{}", beta_start as i64, beta_end as i64);
    let run_dir = format!("{out}/{}/{label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,metric,raw_seats,safe_seats,avg_pp").unwrap();

    let mut metric_cur = metric_fn(&state.node_to_dist);
    let start_avg_pp = compactness_score(&district_polsby_popper(&graph, &areas, &boundary_perims, &state.node_to_dist, k), &CompactnessScoreType::AvgPp);
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_ntd = state.node_to_dist.clone();
    let mut accepts = 0usize;

    println!(
        "Starting {} multi-member cleanup (compactness, {score_type_str}) run {run_id}: {n_iters} steps, beta {beta_start}->{beta_end} (cosine)",
        spec.name
    );
    println!("Initial: safe_seats={safe_floor}/{total_seats} avg_pp={start_avg_pp:.4}");

    let progress_every = (n_iters / 100).max(1).min(2000);
    let t_start = std::time::Instant::now();
    let mut accepts_since_last = 0u64;
    let mut steps_since_last = 0u64;

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &spec.schedule);
        let (new_metric, accepted, _flip, _tries) = mew_step_optimize_multimember_constrained(
            &mut state, &populations, epsilon, beta_cur, metric_cur, &pop_targets, &metric_fn, 200, &mut rng, &constraint_ok,
        );
        metric_cur = new_metric;
        steps_since_last += 1;
        if accepted {
            accepts += 1;
            accepts_since_last += 1;
            if metric_cur > best_metric {
                best_metric = metric_cur;
                best_step = i;
                best_ntd = state.node_to_dist.clone();
            }
        }

        if i % record_every == 0 || i == n_iters {
            let raw = raw_seats(&state.node_to_dist);
            let safe = safe_seat_count(&state.node_to_dist);
            let avg_pp = compactness_score(&district_polsby_popper(&graph, &areas, &boundary_perims, &state.node_to_dist, k), &CompactnessScoreType::AvgPp);
            writeln!(trace_file, "{i},{beta_cur:.4},{metric_cur:.4},{raw},{safe},{avg_pp:.4}").unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            let safe = safe_seat_count(&state.node_to_dist);
            println!("step {i}/{n_iters} beta={beta_cur:.2} metric={metric_cur:.4} safe_seats={safe} local_accept={local_accept_rate:.3} steps/sec={steps_per_sec:.1}");
            accepts_since_last = 0;
            steps_since_last = 0;
        }
    }

    let final_safe = safe_seat_count(&state.node_to_dist);
    let best_safe = safe_seat_count(&best_ntd);
    let best_avg_pp = compactness_score(&district_polsby_popper(&graph, &areas, &boundary_perims, &best_ntd, k), &CompactnessScoreType::AvgPp);
    let best_splits = total_county_splits(&best_ntd, &counties);
    println!("Done. best_metric={best_metric:.4} at step {best_step}; safe at best step={best_safe}/{total_seats} splits={best_splits} avg_pp={best_avg_pp:.4}; final safe_seats={final_safe}");
    println!("accepts: {accepts}/{n_iters} ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }

    println!("Trace: {run_dir}/sa_trace.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd, k, 0.55, Some(best_safe));
}
