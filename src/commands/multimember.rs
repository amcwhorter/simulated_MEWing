use crate::energy::{district_score, droop_quota_seats, safe_seats, Party};
use crate::mew::{mew_step_optimize_multimember, MewState};
use crate::sa::scheduled_beta;
use crate::cli::{flips_writer, Common, default_magnitudes, default_targets, resolve, load_state, print_result};
use clap::Args as ClapArgs;
use crate::tree::{build_state_from_assignment, recursive_tree_part_multimember};
use std::fs::{self, File};
use std::io::Write;

#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Steps per chain.
    #[arg(long = "n-steps", default_value_t = 10_000_000)]
    pub n_iters: usize,
    /// Seats per district, e.g. 3,3,4,4 (default: as even as possible over k/3 districts).
    #[arg(long)]
    pub magnitudes: Option<String>,
    /// Safe seats to aim for per district, e.g. 2,2,2,2 (default: most even targets the vote total allows).
    #[arg(long)]
    pub targets: Option<String>,
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 100.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 1000.0)]
    pub beta_end: f64,
    /// Adverse swing a safe seat must survive.
    #[arg(long, default_value_t = 0.05)]
    pub swing: f64,
    /// Tent slope above the peak.
    #[arg(long, default_value_t = 0.5)]
    pub slope_down: f64,
    /// Tent bonus at the peak.
    #[arg(long, default_value_t = 0.1)]
    pub bump_size: f64,
    /// Stop early at this many safe seats (0 = never).
    #[arg(long, default_value_t = 0)]
    pub stop_safe: usize,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, magnitudes, targets, beta_start, beta_end, swing, slope_down, bump_size, stop_safe, .. } = a;
    // Optional early stop: quit as soon as the CURRENT state has >= this many SAFE seats (0 = disabled).

    let spec = resolve(&common);
    let (d_total, r_total): (f64, f64) = {
        let (g, nd) = load_state(&spec);
        drop(g);
        (nd.iter().map(|x| x.d_votes).sum(), nd.iter().map(|x| x.r_votes).sum())
    };
    let parse = |s: &str| -> Vec<usize> { s.split(',').map(|x| x.trim().parse().expect("expected comma-separated integers")).collect() };
    let magnitudes: Vec<usize> = magnitudes.as_deref().map(parse).unwrap_or_else(|| default_magnitudes(spec.k));
    let share = match spec.target_party { Party::Rep => r_total, Party::Dem => d_total } / (d_total + r_total);
    let target_seats: Vec<usize> = targets.as_deref().map(parse).unwrap_or_else(|| default_targets(&magnitudes, share, swing));
    println!("Magnitudes {magnitudes:?}, seat targets {target_seats:?} (statewide share {share:.4})");
    let k = magnitudes.len();
    let total_seats: usize = magnitudes.iter().sum();
    assert_eq!(total_seats, spec.k, "magnitudes {magnitudes:?} sum to {total_seats}, expected {}", spec.k);
    assert_eq!(target_seats.len(), k, "target_seats {target_seats:?} must have one entry per district (magnitudes has {k})");
    for (&t, &m) in target_seats.iter().zip(&magnitudes) {
        assert!(t <= m, "target_seats entry {t} exceeds its own district's magnitude {m}");
    }
    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    println!("n={}, edges={}, magnitudes={magnitudes:?} (k={k} districts, {total_seats} seats total)", graph.n, graph.edges.len());

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let d_votes: Vec<f64> = node_data.iter().map(|d| d.d_votes).collect();
    let r_votes: Vec<f64> = node_data.iter().map(|d| d.r_votes).collect();

    let total_pop: f64 = populations.iter().sum();
    let pop_per_seat = total_pop / total_seats as f64;
    let pop_targets: Vec<f64> = magnitudes.iter().map(|&m| pop_per_seat * m as f64).collect();
    let epsilon = spec.epsilon;

    let mut rng = crate::cli::make_rng(&common, "");

    println!("Building initial population-balanced partition (recursive tree part, per-magnitude targets)...");
    let initial_ntd = recursive_tree_part_multimember(&graph, &populations, &magnitudes, epsilon, &mut rng);
    println!("Building initial spanning tree + marked edges...");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &initial_ntd, k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

    let mut new_label_to_orig = vec![None; k];
    for v in 0..graph.n {
        let new_label = state.node_to_dist[v];
        new_label_to_orig[new_label].get_or_insert(initial_ntd[v]);
    }
    let new_label_to_orig: Vec<usize> = new_label_to_orig.into_iter().map(|o| o.expect("every new label must contain at least one node")).collect();
    let magnitudes: Vec<usize> = new_label_to_orig.iter().map(|&o| magnitudes[o]).collect();
    let target_seats: Vec<usize> = new_label_to_orig.iter().map(|&o| target_seats[o]).collect();
    let pop_targets: Vec<f64> = new_label_to_orig.iter().map(|&o| pop_targets[o]).collect();

    let thresholds: Vec<f64> = target_seats.iter().zip(&magnitudes)
        .map(|(&t, &m)| t as f64 / (m as f64 + 1.0) + swing)
        .collect();
    println!("Relabel-corrected: magnitudes={magnitudes:?} target_seats={target_seats:?} thresholds={thresholds:?}");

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

    let raw_seats = |ntd: &[usize]| -> usize {
        let mut t = vec![0.0; k];
        let mut o = vec![0.0; k];
        for (v, &d) in ntd.iter().enumerate() {
            t[d] += target_votes[v];
            o[d] += other_votes[v];
        }
        (0..k).map(|d| droop_quota_seats(t[d], o[d], magnitudes[d]).0).sum()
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
    let metric_fn = |ntd: &[usize]| -> f64 {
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

    let record_every = (n_iters / 200).max(1);
    let mag_label = magnitudes.iter().map(|m| m.to_string()).collect::<Vec<_>>().join("_");
    let label = format!("mmd_mag{mag_label}_beta{}to{}", beta_start as i64, beta_end as i64);
    let run_dir = format!("{out}/{}/{label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,metric,raw_seats,safe_seats").unwrap();
    let mut flips_file = flips_writer(&common, &run_dir);
    writeln!(flips_file, "step,node,new_district").unwrap();

    let mut metric_cur = metric_fn(&state.node_to_dist);
    let start_raw = raw_seats(&state.node_to_dist);
    let start_safe = safe_seat_count(&state.node_to_dist);
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_ntd = state.node_to_dist.clone();
    let mut accepts = 0usize;

    println!(
        "Starting {} multi-member (magnitudes={magnitudes:?}) MEW run {run_id}: {n_iters} steps, beta {beta_start}->{beta_end} (cosine)",
        spec.name
    );
    println!("Initial: raw_seats={start_raw}/{total_seats} safe_seats={start_safe}/{total_seats}");

    let progress_every = (n_iters / 100).max(1).min(2000);
    let t_start = std::time::Instant::now();
    let mut accepts_since_last = 0u64;
    let mut steps_since_last = 0u64;
    let mut tries_since_last = 0u64;

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &spec.schedule);
        let (new_metric, accepted, flip, tries) = mew_step_optimize_multimember(
            &mut state, &populations, epsilon, beta_cur, metric_cur, &pop_targets, &metric_fn, 200, &mut rng,
        );
        tries_since_last += tries as u64;
        metric_cur = new_metric;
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
                best_ntd = state.node_to_dist.clone();
            }
            if stop_safe > 0 && safe_seat_count(&state.node_to_dist) >= stop_safe {
                best_ntd = state.node_to_dist.clone();
                best_step = i;
                println!("EARLY STOP at step {i}: safe seats >= {stop_safe}");
                writeln!(trace_file, "{i},{beta_cur:.4},{metric_cur:.4},{},{}", raw_seats(&state.node_to_dist), safe_seat_count(&state.node_to_dist)).unwrap();
                break;
            }
        }

        if i % record_every == 0 || i == n_iters {
            let raw = raw_seats(&state.node_to_dist);
            let safe = safe_seat_count(&state.node_to_dist);
            writeln!(trace_file, "{i},{beta_cur:.4},{metric_cur:.4},{raw},{safe}").unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let raw = raw_seats(&state.node_to_dist);
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let avg_tries = tries_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!(
                "step {i}/{n_iters} beta={beta_cur:.2} metric={metric_cur:.4} raw_seats={raw} best_raw={} local_accept={local_accept_rate:.3} avg_tries={avg_tries:.1} steps/sec={steps_per_sec:.1}",
                raw_seats(&best_ntd)
            );
            accepts_since_last = 0;
            steps_since_last = 0;
            tries_since_last = 0;
        }
    }

    let final_raw = raw_seats(&state.node_to_dist);
    let final_safe = safe_seat_count(&state.node_to_dist);
    let best_raw = raw_seats(&best_ntd);
    let best_safe = safe_seat_count(&best_ntd);
    println!(
        "Done. raw_seats {start_raw} -> {final_raw} (best {best_raw} at step {best_step}, safe at best step = {best_safe}); final safe_seats={final_safe}"
    );
    println!("accepts: {accepts}/{n_iters} ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }

    println!("Trace: {run_dir}/sa_trace.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd, k, 0.55, Some(best_safe));
}
