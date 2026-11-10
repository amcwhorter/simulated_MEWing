use crate::energy::{county_splits, cut_edges, total_county_splits};
use crate::mew::{MewState, mew_step_optimize};
use crate::sa::{Schedule, scheduled_beta};
use crate::cli::{Common, resolve, load_state, print_result};
use clap::Args as ClapArgs;
use crate::tree::{build_state_from_assignment, recursive_tree_part};
use crate::graph::Graph;
use serde_json::Value;
use crate::det::HashMap;
use std::fs::{self, File};
use std::io::Write;

/// "Detail" via MEW: given a fixed county clustering (from
/// scripts/run_max_cluster_main.py -- Shahmizad & Buchanan's actual Cluster
/// step, vendored in scripts/external/shahmizad_buchanan/), solve each
/// cluster's own sub-partition directly with MEW/SA instead of their
/// Sketch (proportional-assignment MIP) + Detail (capacitated k-means +
/// DAG/separator-constraint MIP) pipeline. A k_j=1 cluster needs no solving
/// at all (trivially 0 splits, one district = the whole cluster); a k_j>1
/// cluster's precincts are restricted to a fresh induced subgraph and MEW
/// minimizes total_county_splits on just that subgraph, aiming for the
/// weak-duality target of exactly k_j-1 splits.
///
/// CLI: <STATE> <n_iters_per_cluster> <n_restarts_per_cluster> [beta_start] [beta_end]
/// Reads scripts/clustering_<STATE>.json, writes
/// traces/<STATE>/cluster_detail/assignment.csv (global node -> district)
/// and prints a per-cluster + statewide summary.
fn induced_subgraph(graph: &Graph, keep: &[bool]) -> (Graph, Vec<usize>) {
    let orig_of_new: Vec<usize> = (0..graph.n).filter(|&v| keep[v]).collect();
    let mut new_of_orig = vec![usize::MAX; graph.n];
    for (new_idx, &orig) in orig_of_new.iter().enumerate() {
        new_of_orig[orig] = new_idx;
    }
    let n = orig_of_new.len();
    let mut adj = vec![Vec::new(); n];
    let mut edges = Vec::new();
    let mut edge_perim = HashMap::default();
    for &(u, v) in &graph.edges {
        if keep[u] && keep[v] {
            let (nu, nv) = (new_of_orig[u], new_of_orig[v]);
            let key = if nu < nv { (nu, nv) } else { (nv, nu) };
            adj[key.0].push(key.1);
            adj[key.1].push(key.0);
            edges.push(key);
            let orig_key = if u < v { (u, v) } else { (v, u) };
            if let Some(&p) = graph.edge_perim.get(&orig_key) {
                edge_perim.insert(key, p);
            }
        }
    }
    (Graph { n, adj, edges, edge_perim }, orig_of_new)
}

#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// Steps per restart.
    #[arg(long = "n-steps", default_value_t = 1_000_000)]
    pub n_iters: usize,
    /// Restarts per cluster.
    #[arg(long, default_value_t = 5)]
    pub n_restarts: usize,
    /// Starting inverse temperature.
    #[arg(long, default_value_t = 1.0)]
    pub beta_start: f64,
    /// Final inverse temperature.
    #[arg(long, default_value_t = 15.0)]
    pub beta_end: f64,
    /// Clustering JSON (default: competitors/csd/clusterings/clustering_<STATE>.json).
    #[arg(long)]
    pub clustering: Option<String>,
}

pub fn run(a: Args) {
    let out = a.common.out.clone();
    let common = a.common.clone();
    let Args { n_iters, n_restarts, beta_start, beta_end, clustering, .. } = a;

    let spec = resolve(&common);
    let state_name = spec.name.clone();
    let clustering_path = clustering.unwrap_or_else(|| format!("competitors/csd/clusterings/clustering_{state_name}.json"));
    let clustering: Value = serde_json::from_str(&fs::read_to_string(&clustering_path).unwrap_or_else(|e| {
        panic!("failed to read {clustering_path}: {e} (run `python repro.py csd` first)")
    }))
    .expect("parse clustering json");

    println!("Loading {} dual graph from {}...", spec.name, spec.data_path);
    let (graph, node_data) = load_state(&spec);
    let populations: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    let counties: Vec<i64> = node_data.iter().map(|d| d.county).collect();
    println!("n={}, edges={}", graph.n, graph.edges.len());

    let clusters = clustering["clusters"].as_array().expect("clusters array");
    let k_total: usize = clustering["k"].as_u64().unwrap() as usize;
    let split_lower_bound: i64 = clustering["split_lower_bound"].as_i64().unwrap();
    println!(
        "{}: k={k_total}, {} clusters, split_lower_bound={split_lower_bound}",
        state_name,
        clusters.len()
    );

    let mut global_node_to_dist = vec![usize::MAX; graph.n];
    let mut next_district = 0usize;
    let epsilon = spec.epsilon;

    let total_pop: f64 = populations.iter().sum();
    let pop_ideal = total_pop / k_total as f64;

    for (ci, cluster) in clusters.iter().enumerate() {
        let k_j: usize = cluster["k_j"].as_u64().unwrap() as usize;
        let cluster_counties: Vec<i64> = cluster["counties"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().parse::<i64>().unwrap())
            .collect();
        let county_set: crate::det::HashSet<i64> = cluster_counties.iter().copied().collect();
        let keep: Vec<bool> = counties.iter().map(|c| county_set.contains(c)).collect();
        let n_precincts = keep.iter().filter(|&&b| b).count();

        if k_j == 1 {
            for v in 0..graph.n {
                if keep[v] {
                    global_node_to_dist[v] = next_district;
                }
            }
            println!(
                "cluster {ci}: {} counties, k_j=1, {n_precincts} precincts -> district {next_district} (whole, no MEW needed)",
                cluster_counties.len()
            );
            next_district += 1;
            continue;
        }

        println!(
            "cluster {ci}: {} counties, k_j={k_j}, {n_precincts} precincts -> MEW sub-run (target {} splits)",
            cluster_counties.len(),
            k_j - 1
        );
        let (sub_graph, orig_of_new) = induced_subgraph(&graph, &keep);
        let sub_pop: Vec<f64> = orig_of_new.iter().map(|&o| populations[o]).collect();
        let sub_counties: Vec<i64> = orig_of_new.iter().map(|&o| counties[o]).collect();

        let mut best_ntd: Option<Vec<usize>> = None;
        let mut best_splits = usize::MAX;
        for restart in 0..n_restarts {
            let mut rng = crate::cli::make_rng(&common, &format!("cluster{ci}_restart{restart}"));
            let initial_ntd = recursive_tree_part(&sub_graph, &sub_pop, k_j, epsilon, &mut rng);
            let (tree_adj, marked_edges) = build_state_from_assignment(&sub_graph, &initial_ntd, k_j, &mut rng);
            let mut state = MewState::new(&sub_graph, tree_adj, marked_edges);
            let metric_fn = |ntd: &[usize]| -> f64 { -(total_county_splits(ntd, &sub_counties) as f64) };
            let mut metric_cur = metric_fn(&state.node_to_dist);
            let mut best_metric = metric_cur;
            let mut best_local_splits = total_county_splits(&state.node_to_dist, &sub_counties);
            let mut best_local_ntd = state.node_to_dist.clone();
            for i in 1..=n_iters {
                let beta_cur = scheduled_beta(i, n_iters, beta_start, beta_end, &Schedule::Cosine);
                let (new_metric, accepted, _flip, _tries) = mew_step_optimize(
                    &mut state, &sub_pop, epsilon, beta_cur, metric_cur, pop_ideal, &metric_fn, 200, &mut rng,
                );
                metric_cur = new_metric;
                if accepted && metric_cur > best_metric {
                    best_metric = metric_cur;
                    best_local_splits = total_county_splits(&state.node_to_dist, &sub_counties);
                    best_local_ntd = state.node_to_dist.clone();
                }
            }
            println!("  restart {restart}: splits={best_local_splits}");
            if best_local_splits < best_splits {
                best_splits = best_local_splits;
                best_ntd = Some(best_local_ntd);
            }
            if best_splits == k_j - 1 {
                break; // hit the theoretical target, no need for more restarts
            }
        }

        let ntd = best_ntd.unwrap();
        for (new_idx, &orig) in orig_of_new.iter().enumerate() {
            global_node_to_dist[orig] = next_district + ntd[new_idx];
        }
        println!("cluster {ci}: best splits={best_splits} (target {})", k_j - 1);
        next_district += k_j;
    }

    assert_eq!(next_district, k_total, "district count mismatch");
    assert!(global_node_to_dist.iter().all(|&d| d != usize::MAX), "every precinct must be assigned");

    let total_splits = total_county_splits(&global_node_to_dist, &counties);
    let split_counties = county_splits(&global_node_to_dist, &counties);
    let cuts = cut_edges(&graph.edges, &global_node_to_dist);
    println!(
        "\n{state_name} FINAL: total_splits={total_splits} (target/lower_bound={split_lower_bound}), split_counties={split_counties}, cut_edges={cuts}"
    );

    let mut pops = vec![0.0; k_total];
    for (v, &d) in global_node_to_dist.iter().enumerate() {
        pops[d] += populations[v];
    }
    let mut n_out_of_band = 0;
    for (d, &p) in pops.iter().enumerate() {
        let dev = (p - pop_ideal) / pop_ideal;
        let flag = if dev.abs() > epsilon { n_out_of_band += 1; "  <-- OUT OF BAND" } else { "" };
        println!("  district {d}: pop={p:.0} deviation={dev:+.4}{flag}");
    }
    println!("{n_out_of_band} of {k_total} districts outside +-{:.0}% state-wide band", epsilon * 100.0);

    let out_dir = format!("{out}/{state_name}/cluster_detail");
    fs::create_dir_all(&out_dir).expect("create out dir");
    let mut f = File::create(format!("{out_dir}/assignment.csv")).expect("create assignment file");
    writeln!(f, "node,district").unwrap();
    for (v, &d) in global_node_to_dist.iter().enumerate() {
        writeln!(f, "{v},{d}").unwrap();
    }
    println!("Wrote {out_dir}/assignment.csv");
    print_result(&spec, &graph, &node_data, &global_node_to_dist, k_total, 0.55, None);
}
