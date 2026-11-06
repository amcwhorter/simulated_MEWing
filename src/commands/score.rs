//! Scores a saved `node,district` plan.
use crate::cli::{Common, load_state, print_result, resolve};
use clap::Args as ClapArgs;
use std::collections::HashMap;

#[derive(ClapArgs, Debug)]
pub struct Args {
    #[command(flatten)]
    pub common: Common,
    /// CSV with header `node,district`.
    #[arg(long)]
    pub plan: String,
    /// A district is safe at or above this share.
    #[arg(long, default_value_t = 0.55)]
    pub safe_threshold: f64,
}

pub fn run(a: Args) {
    let spec = resolve(&a.common);
    let (graph, node_data) = load_state(&spec);
    let content = std::fs::read_to_string(&a.plan).expect("failed to read plan");
    let mut by_node: HashMap<usize, usize> = HashMap::new();
    for line in content.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let (node, dist) = line.trim().split_once(',').expect("bad plan line");
        by_node.insert(node.parse().expect("bad node"), dist.parse().expect("bad district"));
    }
    let mut labels: Vec<usize> = by_node.values().copied().collect();
    labels.sort_unstable();
    labels.dedup();
    let dense: HashMap<usize, usize> = labels.iter().enumerate().map(|(i, &d)| (d, i)).collect();
    let plan: Vec<usize> = (0..graph.n).map(|v| dense[by_node.get(&v).unwrap_or_else(|| panic!("node {v} missing from plan"))]).collect();
    print_result(&spec, &graph, &node_data, &plan, labels.len(), a.safe_threshold, None);
}
