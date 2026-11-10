use crate::energy::{
    CompactnessScoreType, compactness_score, county_splits, cut_edges, district_polsby_popper,
};
use crate::mew::{MewState, mew_step_optimize};
use crate::sa::scheduled_beta;
use crate::cli::{flips_writer, Common, resolve, load_state, print_result, require_geometry};
use clap::Args as ClapArgs;
use crate::tree::{build_state_from_assignment, recursive_tree_part};
use std::fs::{self, File};
use std::io::Write;

fn parse_score_type(s: &str) -> CompactnessScoreType {
    match s {
        "avg_pp" => CompactnessScoreType::AvgPp,
        "avg_inv_pp" => CompactnessScoreType::AvgInvPp,
        "schwartzberg" => CompactnessScoreType::Schwartzberg,
        other => panic!("unknown score_type: {other} (known: avg_pp, avg_inv_pp, schwartzberg)"),
    }
}

fn score_type_label(t: &CompactnessScoreType) -> &'static str {
    match t {
        CompactnessScoreType::AvgPp => "avg_pp",
        CompactnessScoreType::AvgInvPp => "avg_inv_pp",
        CompactnessScoreType::Schwartzberg => "schwartzberg",
    }
}

#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Steps per chain.
    #[arg(long = "n-steps", default_value_t = 20_000_000)]
    pub n_iters: usize,
    /// avg_pp, avg_inv_pp or schwartzberg.
    #[arg(long, default_value = "avg_pp")]
    pub objective: String,
    /// Starting inverse temperature (default depends on the objective).
    #[arg(long)]
    pub beta_start: Option<f64>,
    /// Final inverse temperature (default depends on the objective).
    #[arg(long)]
    pub beta_end: Option<f64>,
}

pub fn run(a: Args) {
    let run_id = a.common.run_id.clone();
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, objective, beta_start, beta_end, .. } = a;
    let score_type = parse_score_type(&objective);
    let (default_start, default_end) = match objective.as_str() {
        "avg_pp" => (500.0, 5000.0),
        "avg_inv_pp" => (5.0, 500.0),
        _ => (200.0, 2000.0),
    };
    let beta_start = beta_start.unwrap_or(default_start);
    let beta_end = beta_end.unwrap_or(default_end);
    let spec = resolve(&common);

    let k = spec.k;

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    require_geometry(&graph, &node_data);
    println!(
        "n={}, edges={}, k={k}, edges_with_perim={}/{}",
        graph.n,
        graph.edges.len(),
        graph.edge_perim.len(),
        graph.edges.len()
    );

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

    let metric_fn = |ntd: &[usize]| -> f64 {
        let pp = district_polsby_popper(&graph, &areas, &boundary_perims, ntd, k);
        compactness_score(&pp, &score_type)
    };

    // all three scores reported regardless of which one score_type actually
    // drives acceptance, so a run optimizing one can be checked against the
    // other two.
    let report_scores = |ntd: &[usize]| -> (f64, f64, f64) {
        let pp = district_polsby_popper(&graph, &areas, &boundary_perims, ntd, k);
        let avg_pp = pp.iter().sum::<f64>() / k as f64;
        let avg_inv_pp = pp.iter().map(|&p| if p <= 0.0 { 0.0 } else { 1.0 / p }).sum::<f64>() / k as f64;
        let avg_schwartzberg = pp.iter().map(|&p| if p <= 0.0 { 0.0 } else { (1.0 / p).sqrt() }).sum::<f64>() / k as f64;
        (avg_pp, avg_inv_pp, avg_schwartzberg)
    };

    let record_every = (n_iters / 200).max(1);
    let label = format!(
        "compactness_{}_beta{}to{}",
        score_type_label(&score_type),
        beta_start as i64,
        beta_end as i64
    );
    let run_dir = format!("{out}/{}/{label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,metric,avg_pp,avg_inv_pp,avg_schwartzberg,cut_edges,county_splits").unwrap();
    let mut flips_file = flips_writer(&common, &run_dir);
    writeln!(flips_file, "step,node,new_district").unwrap();

    let mut metric_cur = metric_fn(&state.node_to_dist);
    let mut accepts = 0usize;
    let start_metric = metric_cur;
    let mut best_metric = metric_cur;
    let mut best_step = 0usize;
    let mut best_scores = report_scores(&state.node_to_dist);
    let mut best_ntd = state.node_to_dist.clone();

    println!(
        "Starting {} compactness SA run {run_id}: {n_iters} steps, beta {beta_start}->{beta_end} (cosine), score_type={}.",
        spec.name,
        score_type_label(&score_type)
    );
    println!("Initial metric: {start_metric:.6}");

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
                best_scores = report_scores(&state.node_to_dist);
                best_ntd = state.node_to_dist.clone();
            }
        }

        if i % record_every == 0 || i == n_iters {
            let (avg_pp, avg_inv_pp, avg_schwartzberg) = report_scores(&state.node_to_dist);
            let cuts = cut_edges(&graph.edges, &state.node_to_dist);
            let splits = county_splits(&state.node_to_dist, &counties);
            writeln!(
                trace_file,
                "{i},{beta_cur:.4},{metric_cur:.6},{avg_pp:.6},{avg_inv_pp:.6},{avg_schwartzberg:.6},{cuts},{splits}"
            )
            .unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let avg_tries = tries_since_last as f64 / steps_since_last as f64;
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!(
                "step {i}/{n_iters} beta={beta_cur:.2} metric={metric_cur:.6} avg_tries={avg_tries:.1} local_accept={local_accept_rate:.3} steps/sec={steps_per_sec:.1}"
            );
            tries_since_last = 0;
            steps_since_last = 0;
            accepts_since_last = 0;
        }
    }

    let (avg_pp, avg_inv_pp, avg_schwartzberg) = report_scores(&state.node_to_dist);
    println!(
        "Done. metric {start_metric:.6} -> {metric_cur:.6}; avg_pp={avg_pp:.4} avg_inv_pp={avg_inv_pp:.4} avg_schwartzberg={avg_schwartzberg:.4}"
    );
    println!(
        "Best step {best_step}: avg_pp={:.4} avg_inv_pp={:.4} avg_schwartzberg={:.4}",
        best_scores.0, best_scores.1, best_scores.2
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
