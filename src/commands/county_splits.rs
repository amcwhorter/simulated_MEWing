use crate::energy::{
    county_splits, county_splits_lower_bound, cut_edges, total_county_splits,
};
use crate::mew::{MewState, mew_step_forest_energy};
use crate::sa::scheduled_beta;
use crate::cli::{flips_writer, Common, resolve, load_state, print_result, require_counties};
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
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 10.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 100.0)]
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
    require_counties(&spec);
    let (graph, node_data) = load_state(&spec);
    println!(
        "n={}, edges={}, k={k}, edges_with_perim={}/{}",
        graph.n,
        graph.edges.len(),
        graph.edge_perim.len(),
        graph.edges.len()
    );

    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let counties: Vec<i64> = node_data.iter().map(|d| d.county).collect();
    let n_counties = {
        use crate::det::HashSet;
        counties.iter().collect::<HashSet<_>>().len()
    };

    let total_pop: f64 = populations.iter().sum();
    let pop_ideal = total_pop / k as f64;
    let epsilon = spec.epsilon;
    let pop_max = (1.0 + epsilon) * pop_ideal;

    let lower_bound = county_splits_lower_bound(&counties, &populations, pop_max);
    println!(
        "{} counties: {n_counties}. pop_ideal={pop_ideal:.0}, pop_max={pop_max:.0} (epsilon={epsilon}).",
        spec.name
    );
    println!(
        "Shahmizad & Buchanan Proposition 1 lower bound on total county splits: {lower_bound}"
    );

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

    let within = |u: usize, v: usize| -> bool { counties[u] == counties[v] };
    let forest_energy = |state: &MewState| -> f64 {
        let marked: crate::det::HashSet<(usize, usize)> =
            state.marked_edges.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        let mut e = 0.0;
        for u in 0..state.tree_adj.len() {
            for &v in &state.tree_adj[u] {
                if u < v && !marked.contains(&(u, v)) && within(u, v) {
                    e += 1.0;
                }
            }
        }
        e
    };

    let record_every = (n_iters / 200).max(1);
    let label = format!("forest_county_beta{}to{}", beta_start as i64, beta_end as i64);
    let run_dir = format!("{out}/{}/{label}/run_{run_id}", spec.name);
    fs::create_dir_all(&run_dir).expect("create run dir");
    let mut trace_file = File::create(format!("{run_dir}/sa_trace.csv")).expect("create trace file");
    writeln!(trace_file, "step,beta,forest_energy,total_splits,split_counties,whole_counties,cut_edges").unwrap();
    let mut flips_file = flips_writer(&common, &run_dir);
    writeln!(flips_file, "step,node,new_district").unwrap();

    let mut metric_cur = forest_energy(&state);
    let mut accepts = 0usize;
    let start_metric = metric_cur;
    let mut best_splits_seen = total_county_splits(&state.node_to_dist, &counties);
    let mut best_step = 0usize;
    let mut best_total_splits = total_county_splits(&state.node_to_dist, &counties);
    let mut best_ntd = state.node_to_dist.clone();

    println!(
        "Starting {} splits-minimization SA run {run_id}: {n_iters} steps, beta {beta_start}->{beta_end} (cosine).",
        spec.name
    );
    println!("Initial forest energy: {start_metric:.0}, total_splits={}", total_county_splits(&state.node_to_dist, &counties));
    println!("Lower bound to beat: {lower_bound}");

    let progress_every = (n_iters / 100).max(1).min(500);
    let mut tries_since_last = 0u64;
    let mut steps_since_last = 0u64;
    let mut accepts_since_last = 0u64;
    let t_start = std::time::Instant::now();

    for i in 1..=n_iters {
        let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &spec.schedule);
        let (new_metric, accepted, flip, tries_used) = mew_step_forest_energy(
            &mut state, &populations, epsilon, beta_cur, metric_cur, pop_ideal, &within, 200, &mut rng,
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
            let ts = total_county_splits(&state.node_to_dist, &counties);
            if ts < best_splits_seen {
                best_splits_seen = ts;
                best_step = i;
                best_total_splits = ts;
                best_ntd = state.node_to_dist.clone();
            }
        }

        if i % record_every == 0 || i == n_iters {
            let total_splits = total_county_splits(&state.node_to_dist, &counties);
            let split_counties = county_splits(&state.node_to_dist, &counties);
            let whole_counties = n_counties - split_counties;
            let cuts = cut_edges(&graph.edges, &state.node_to_dist);
            debug_assert!((forest_energy(&state) - metric_cur).abs() < 1e-9);
            writeln!(
                trace_file,
                "{i},{beta_cur:.4},{metric_cur:.1},{total_splits},{split_counties},{whole_counties},{cuts}"
            )
            .unwrap();
        }
        if i % progress_every == 0 && crate::cli::progress_due() {
            let avg_tries = tries_since_last as f64 / steps_since_last as f64;
            let local_accept_rate = accepts_since_last as f64 / steps_since_last as f64;
            let steps_per_sec = i as f64 / t_start.elapsed().as_secs_f64();
            println!(
                "step {i}/{n_iters} beta={beta_cur:.2} forest_energy={} avg_tries={avg_tries:.1} local_accept={local_accept_rate:.3} steps/sec={steps_per_sec:.1}",
                metric_cur as i64
            );
            tries_since_last = 0;
            steps_since_last = 0;
            accepts_since_last = 0;
        }
    }

    let total_splits = total_county_splits(&state.node_to_dist, &counties);
    let split_counties = county_splits(&state.node_to_dist, &counties);
    println!(
        "Done. forest_energy {} -> {} total_splits={total_splits}; split_counties={split_counties}, whole_counties={}",
        start_metric as i64,
        metric_cur as i64,
        n_counties - split_counties
    );
    println!("Best step {best_step}: total_splits={best_total_splits} (lower bound {lower_bound})");
    println!("accepts: {accepts}/{n_iters} ({:.1}%)", 100.0 * accepts as f64 / n_iters as f64);

    let mut best_assign_file = File::create(format!("{run_dir}/best_assignment.csv")).expect("create best assignment file");
    writeln!(best_assign_file, "node,district").unwrap();
    for (v, &d) in best_ntd.iter().enumerate() {
        writeln!(best_assign_file, "{v},{d}").unwrap();
    }

    println!("Trace: {run_dir}/sa_trace.csv, best assignment: {run_dir}/best_assignment.csv");
    print_result(&spec, &graph, &node_data, &best_ntd, k, 0.55, None);
}
