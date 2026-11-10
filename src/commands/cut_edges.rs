use crate::energy::{compactness_score, county_splits, cut_edges, district_polsby_popper, CompactnessScoreType};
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
    #[arg(long = "n-steps", default_value_t = 20_000_000)]
    pub n_iters: usize,
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 1.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 5.0)]
    pub beta_end: f64,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, beta_start, beta_end, .. } = a;
    let spec = resolve(&common);

    let k = spec.k;

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    println!("n={}, edges={}, k={k}", graph.n, graph.edges.len());

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let areas: Vec<f64> = node_data.iter().map(|d| d.area).collect();
    let boundary_perims: Vec<f64> = node_data.iter().map(|d| d.boundary_perim).collect();
    let counties: Vec<i64> = node_data.iter().map(|d| d.county).collect();

    let total_pop: f64 = populations.iter().sum();
    let pop_ideal = total_pop / k as f64;
    let epsilon = spec.epsilon;

    let mut rng = crate::cli::make_rng(&common, "");

    println!("Building initial population-balanced partition (recursive tree part)...");
    let initial_ntd = recursive_tree_part(&graph, &populations, k, epsilon, &mut rng);
    println!("Building initial spanning tree + marked edges...");
    let (tree_adj, marked_edges) = build_state_from_assignment(&graph, &initial_ntd, k, &mut rng);
    let mut state = MewState::new(&graph, tree_adj, marked_edges);

    // maximize -cut_edges, i.e. minimize cut_edges
    let metric_fn = |ntd: &[usize]| -> f64 { -(cut_edges(&graph.edges, ntd) as f64) };

    // avg_pp reported alongside (not optimized) purely for context -- lets
    // us see whether cut-edge minimization incidentally helps or hurts
    // Polsby-Popper compactness, a genuinely different (correlated but not
    // identical) shape objective.
    let report_avg_pp = |ntd: &[usize]| -> f64 {
        let pp = district_polsby_popper(&graph, &areas, &boundary_perims, ntd, k);
        compactness_score(&pp, &CompactnessScoreType::AvgPp)
    };

    let record_every = (n_iters / 200).max(1);
    let label = format!("cutedges_mew_beta{}to{}", beta_start as i64, beta_end as i64);
    let run_dir = format!("{out}/{}/{label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,cut_edges,avg_pp,county_splits").unwrap();
    let mut flips_file = flips_writer(&common, &run_dir);
    writeln!(flips_file, "step,node,new_district").unwrap();

    let mut metric_cur = metric_fn(&state.node_to_dist);
    let start_metric = metric_cur;
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_ntd = state.node_to_dist.clone();
    let mut accepts = 0usize;

    println!(
        "Starting {} cut-edge-minimization (MEW+SA) run {run_id}: {n_iters} steps, beta {beta_start}->{beta_end} (cosine)",
        spec.name
    );
    println!("Initial cut_edges: {}", -start_metric as i64);

    let progress_every = (n_iters / 100).max(1).min(500);
    let t_start = std::time::Instant::now();
    let mut accepts_since_last = 0u64;
    let mut steps_since_last = 0u64;

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &spec.schedule);
        let (new_metric, accepted, flip, _tries) = mew_step_optimize(
            &mut state, &populations, epsilon, beta_cur, metric_cur, pop_ideal, &metric_fn, 200, &mut rng,
        );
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
        }

        if i % record_every == 0 || i == n_iters {
            let cuts = cut_edges(&graph.edges, &state.node_to_dist);
            let avg_pp = report_avg_pp(&state.node_to_dist);
            let splits = county_splits(&state.node_to_dist, &counties);
            writeln!(trace_file, "{i},{beta_cur:.4},{cuts},{avg_pp:.6},{splits}").unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!(
                "step {i}/{n_iters} beta={beta_cur:.2} cut_edges={} best={} local_accept={local_accept_rate:.3} steps/sec={steps_per_sec:.1}",
                -metric_cur as i64, -best_metric as i64
            );
            accepts_since_last = 0;
            steps_since_last = 0;
        }
    }

    let final_cuts = cut_edges(&graph.edges, &state.node_to_dist);
    let final_avg_pp = report_avg_pp(&state.node_to_dist);
    println!(
        "Done. cut_edges {} -> {} (best {} at step {best_step}); final avg_pp={final_avg_pp:.4}",
        -start_metric as i64, final_cuts, -best_metric as i64
    );
    println!("accepts: {accepts}/{n_iters} ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }

    println!("Trace: {run_dir}/sa_trace.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd, k, 0.55, None);
}
