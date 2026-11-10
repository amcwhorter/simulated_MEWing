use crate::energy::{
    district_score, droop_quota_seats, safe_seats, total_county_splits, Party,
};
use crate::mew::{
    mew_step_optimize_multimember_constrained, mew_step_optimize_multimember_weighted_constrained, MewState,
};
use crate::sa::scheduled_beta;
use crate::cli::{Common, resolve, load_state, print_result};
use clap::Args as ClapArgs;
use crate::tree::build_state_from_assignment;
use std::fs::{self, File};
use std::io::{BufRead, Write};

/// Two-phase multi-member "sequential" pipeline, warm-started from an
/// already-achieved mmd.rs partisan result (Phase 1, done separately --
/// see mmd.rs): Phase 2 minimizes county splits (county-weighted spanning
/// tree, hard-reject if safe seats would drop below Phase 1's floor),
/// tracking the LOWEST splits value reached; Phase 3 re-optimizes
/// partisanship (the same per-district tent metric Phase 1 used), hard-
/// rejecting if splits would exceed Phase 2's own best value OR safe seats
/// would drop below Phase 1's floor -- i.e. splits is locked at its lowest
/// found level, never allowed to drift back up (a stricter cap than
/// single-member sequential.rs's `max(enacted, phase2_result)`, since there
/// is no "enacted" multi-member baseline to fall back on here).
///
/// Magnitude and target-seat-count per (relabeled) district are inferred
/// from the warm start the same way mmd_cleanup.rs does: sort districts by
/// population, sort the given magnitude/target multisets, pair them up --
/// safe because population scales with magnitude and the warm start is
/// already within epsilon of its own targets.
///
/// `n_iters_phase2`/`n_iters_phase3` are separate budgets -- when warm-
/// starting from a state that's already been through a real, converged
/// Phase 2 splits search (e.g. this run's own earlier output, or a
/// dedicated Phase-2-only exploration), Phase 2 here only needs a small
/// budget to confirm/hold that result rather than re-discovering it from
/// scratch, freeing the real step budget for Phase 3.
///
/// CLI: <STATE> <n_iters_phase2> <n_iters_phase3> <run_id> <magnitudes e.g. "3,3,4,4"> <target_seats e.g. "2,2,2,2"> <warm_start_csv> <splits_beta_start> <splits_beta_end> <partisan_beta_start> <partisan_beta_end> [swing=0.05] [slope_down=0.5] [bump_size=0.1] [same_county_weight=10.0]
#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Steps in the splits phase.
    #[arg(long = "n-steps-phase2", default_value_t = 1_000_000)]
    pub n_iters_phase2: usize,
    /// Steps in the second safe-seat phase.
    #[arg(long = "n-steps-phase3", default_value_t = 1_000_000)]
    pub n_iters_phase3: usize,
    /// Seats per district.
    #[arg(long)]
    pub magnitudes: String,
    /// Safe seats per district.
    #[arg(long)]
    pub targets: String,
    /// Plan from `mew multimember`.
    #[arg(long)]
    pub warm_start: String,
    #[arg(long, default_value_t = 1.0)]
    pub splits_beta_start: f64,
    #[arg(long, default_value_t = 15.0)]
    pub splits_beta_end: f64,
    #[arg(long, default_value_t = 100.0)]
    pub partisan_beta_start: f64,
    #[arg(long, default_value_t = 1000.0)]
    pub partisan_beta_end: f64,
    #[arg(long, default_value_t = 0.05)]
    pub swing: f64,
    #[arg(long, default_value_t = 0.5)]
    pub slope_down: f64,
    #[arg(long, default_value_t = 0.1)]
    pub bump_size: f64,
    #[arg(long, default_value_t = 10.0)]
    pub same_county_weight: f64,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters_phase2, n_iters_phase3, splits_beta_start, splits_beta_end, partisan_beta_start, partisan_beta_end, swing, slope_down, bump_size, same_county_weight, magnitudes, targets, warm_start, .. } = a;
    let parse = |s: &str| -> Vec<usize> { s.split(',').map(|x| x.trim().parse().expect("expected comma-separated integers")).collect() };
    let mut magnitudes = parse(&magnitudes);
    let mut target_seats = parse(&targets);
    let warm_start_path = warm_start;

    let spec = resolve(&common);
    let k = magnitudes.len();
    let total_seats: usize = magnitudes.iter().sum();
    assert_eq!(total_seats, spec.k, "magnitudes {magnitudes:?} sum to {total_seats}, expected {}", spec.k);
    assert_eq!(target_seats.len(), k);

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    println!("n={}, edges={}, magnitudes={magnitudes:?} (k={k} districts, {total_seats} seats total)", graph.n, graph.edges.len());

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let d_votes: Vec<f64> = node_data.iter().map(|d| d.d_votes).collect();
    let r_votes: Vec<f64> = node_data.iter().map(|d| d.r_votes).collect();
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
            continue;
        }
        let mut parts = line.split(',');
        let node: usize = parts.next().unwrap().parse().unwrap();
        let dist: usize = parts.next().unwrap().parse().unwrap();
        warm_ntd[node] = dist;
    }

    let mut rng = crate::cli::make_rng(&common, "");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &warm_ntd, k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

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
    target_seats.sort();
    let mut magnitude_by_orig = vec![0usize; k];
    let mut target_by_orig = vec![0usize; k];
    for (rank, &orig) in order.iter().enumerate() {
        magnitude_by_orig[orig] = magnitudes[rank];
        target_by_orig[orig] = target_seats[rank];
    }
    let magnitudes: Vec<usize> = new_label_to_orig.iter().map(|&o| magnitude_by_orig[o]).collect();
    let target_seats: Vec<usize> = new_label_to_orig.iter().map(|&o| target_by_orig[o]).collect();
    let pop_targets: Vec<f64> = magnitudes.iter().map(|&m| pop_per_seat * m as f64).collect();
    let thresholds: Vec<f64> = target_seats.iter().zip(&magnitudes).map(|(&t, &m)| t as f64 / (m as f64 + 1.0) + swing).collect();
    println!("Relabel-corrected + inferred magnitudes={magnitudes:?} target_seats={target_seats:?} thresholds={thresholds:?}");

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
    let partisan_metric_fn = |ntd: &[usize]| -> f64 {
        let mut t = vec![0.0; k];
        let mut o = vec![0.0; k];
        for (v, &d) in ntd.iter().enumerate() {
            t[d] += target_votes[v];
            o[d] += other_votes[v];
        }
        (0..k)
            .map(|d| {
                let share = t[d] / (t[d] + o[d]);
                let mut s = district_score(share, thresholds[d], slope_down);
                if share > thresholds[d] {
                    s += bump_size;
                }
                s
            })
            .sum()
    };
    let splits_metric_fn = |ntd: &[usize]| -> f64 { -(total_county_splits(ntd, &counties) as f64) };
    let edge_weight = |u: usize, v: usize| -> f64 { if counties[u] == counties[v] { same_county_weight } else { 1.0 } };

    let safe_floor = safe_seat_count(&state.node_to_dist);
    let starting_splits = total_county_splits(&state.node_to_dist, &counties);
    println!("Safe-seat floor (from warm start, held for both phases): {safe_floor}/{total_seats}");
    println!("Starting splits: {starting_splits}");

    let label_base = format!("mmd_seq_mag{}_ccw{}", magnitudes.iter().map(|m| m.to_string()).collect::<Vec<_>>().join("_"), same_county_weight as i64);
    let run_dir = format!("{out}/{}/{label_base}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "phase,step,beta,metric,raw_seats,safe_seats,splits").unwrap();

    // === Phase 2: county splits, county-weighted, hard-reject if safe < safe_floor ===
    println!("\n=== Phase 2: county splits (county-weighted, weight={same_county_weight}), schedule beta {splits_beta_start}->{splits_beta_end}, hard reject if safe_seats < {safe_floor} ===");
    let phase2_constraint = |ntd: &[usize]| -> bool { safe_seat_count(ntd) >= safe_floor };
    let mut metric_cur = splits_metric_fn(&state.node_to_dist);
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_ntd = state.node_to_dist.clone();
    let record_every = (n_iters_phase2 / 200).max(1);
    let progress_every = (n_iters_phase2 / 100).max(1).min(2000);
    let t_start = std::time::Instant::now();
    let mut accepts = 0usize;

    for i in 1..=n_iters_phase2 {
        let beta_cur = scheduled_beta(i, n_iters_phase2, splits_beta_start, splits_beta_end, &spec.schedule);
        let (new_metric, accepted, _flip, _tries) = mew_step_optimize_multimember_weighted_constrained(
            &mut state, &populations, epsilon, beta_cur, metric_cur, &pop_targets, &splits_metric_fn, 200, &mut rng, &edge_weight, &phase2_constraint,
        );
        metric_cur = new_metric;
        if accepted {
            accepts += 1;
            if metric_cur > best_metric {
                best_metric = metric_cur;
                best_step = i;
                best_ntd = state.node_to_dist.clone();
            }
        }
        if i % record_every == 0 || i == n_iters_phase2 {
            writeln!(trace_file, "2,{i},{beta_cur:.4},{metric_cur:.4},{},{},{}", raw_seats(&state.node_to_dist), safe_seat_count(&state.node_to_dist), total_county_splits(&state.node_to_dist, &counties)).unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!("[phase2_splits] step {i}/{n_iters_phase2} beta={beta_cur:.2} splits={} safe_seats={} steps/sec={steps_per_sec:.1}", total_county_splits(&state.node_to_dist, &counties), safe_seat_count(&state.node_to_dist));
        }
    }
    let phase2_splits_floor = total_county_splits(&best_ntd, &counties);
    let phase2_safe = safe_seat_count(&best_ntd);
    println!("[after phase 2] best splits={phase2_splits_floor} at step {best_step}, safe_seats={phase2_safe}/{total_seats} (accepts {accepts}/{n_iters_phase2})");
    {
        // Checkpoint Phase 2's own best result separately -- reusable as a
        // warm start for a later Phase-3-only run, so a real converged
        // splits search only has to be paid for once, not once per Phase 3
        // restart (see this binary's own doc comment on n_iters_phase2).
        let mut f = File::create(format!("{run_dir}/phase2_best_assignment.csv")).expect("create phase2 checkpoint file");
        writeln!(f, "node,district").unwrap();
        for (v, &d) in best_ntd.iter().enumerate() {
            writeln!(f, "{v},{d}").unwrap();
        }
        println!("Phase 2 checkpoint: {run_dir}/phase2_best_assignment.csv");
    }
    state.node_to_dist = best_ntd;
    // rebuild tree/marked_edges consistent with best_ntd
    let (tree_adj2, marked_edges2) = build_state_from_assignment(&graph, &state.node_to_dist, k, &mut rng);
    state = MewState::new(&graph, tree_adj2, marked_edges2);

    // === Phase 3: re-optimize partisanship, hard-reject if splits > phase2_splits_floor OR safe < safe_floor ===
    println!("\n=== Phase 3: re-optimize partisanship, schedule beta {partisan_beta_start}->{partisan_beta_end}, hard reject if splits > {phase2_splits_floor} OR safe_seats < {safe_floor} ===");
    let phase3_constraint = |ntd: &[usize]| -> bool {
        safe_seat_count(ntd) >= safe_floor && total_county_splits(ntd, &counties) <= phase2_splits_floor
    };
    let mut metric_cur = partisan_metric_fn(&state.node_to_dist);
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_ntd = state.node_to_dist.clone();
    let mut accepts = 0usize;
    let t_start = std::time::Instant::now();
    let record_every = (n_iters_phase3 / 200).max(1);
    let progress_every = (n_iters_phase3 / 100).max(1).min(2000);

    for i in 1..=n_iters_phase3 {
        let beta_cur = scheduled_beta(i, n_iters_phase3, partisan_beta_start, partisan_beta_end, &spec.schedule);
        let (new_metric, accepted, _flip, _tries) = mew_step_optimize_multimember_constrained(
            &mut state, &populations, epsilon, beta_cur, metric_cur, &pop_targets, &partisan_metric_fn, 200, &mut rng, &phase3_constraint,
        );
        metric_cur = new_metric;
        if accepted {
            accepts += 1;
            if metric_cur > best_metric {
                best_metric = metric_cur;
                best_step = i;
                best_ntd = state.node_to_dist.clone();
            }
        }
        if i % record_every == 0 || i == n_iters_phase3 {
            writeln!(trace_file, "3,{i},{beta_cur:.4},{metric_cur:.4},{},{},{}", raw_seats(&state.node_to_dist), safe_seat_count(&state.node_to_dist), total_county_splits(&state.node_to_dist, &counties)).unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!("[phase3_partisan] step {i}/{n_iters_phase3} beta={beta_cur:.2} metric={metric_cur:.4} raw_seats={} safe_seats={} splits={} steps/sec={steps_per_sec:.1}", raw_seats(&state.node_to_dist), safe_seat_count(&state.node_to_dist), total_county_splits(&state.node_to_dist, &counties));
        }
    }

    let final_raw = raw_seats(&best_ntd);
    let final_safe = safe_seat_count(&best_ntd);
    let final_splits = total_county_splits(&best_ntd, &counties);
    println!("\nDone. [after phase 3] best_metric={best_metric:.4} at step {best_step}; raw_seats={final_raw}/{total_seats} safe_seats={final_safe}/{total_seats} splits={final_splits} (accepts {accepts}/{n_iters_phase3})");

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }
    println!("Trace: {run_dir}/sa_trace.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd, k, 0.55, Some(final_safe));
}
