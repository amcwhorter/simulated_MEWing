//! `mew`: simulated annealing on the marked edge walk. See README.md.
use clap::{Parser, Subcommand};
use simulated_mewing::commands::*;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::process::{Command as Proc, Stdio};

#[derive(Parser)]
#[command(name = "mew", version, about = "Redistricting optimization with the marked edge walk")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Maximize safe seats for the target party.
    SafeSeats(safe_seats::Args),
    /// Minimize county splits with the forest energy.
    CountySplits(county_splits::Args),
    /// Optimize Polsby-Popper compactness.
    Compactness(compactness::Args),
    /// Minimize cut edges.
    CutEdges(cut_edges::Args),
    /// Safe seats, then county splits, then compactness.
    Sequential(sequential::Args),
    /// Define-Combine Procedure: the definer's best plan against an optimal combiner.
    Dcp(dcp::Args),
    /// Maximize safe seats under multimember districts.
    Multimember(multimember::Args),
    /// Reduce county splits in a multimember plan, holding its safe seats.
    MultimemberSequential(multimember_sequential::Args),
    /// Improve compactness of a multimember plan, holding safe seats and splits.
    MultimemberCleanup(multimember_cleanup::Args),
    /// Draw districts inside a fixed county clustering.
    ClusterDetail(cluster_detail::Args),
    /// Score a saved plan.
    Score(score::Args),
}

/// `--n_steps` and `--n-steps` both work.
fn normalized_args() -> Vec<String> {
    std::env::args()
        .map(|a| {
            if !a.starts_with("--") {
                return a;
            }
            match a.split_once('=') {
                Some((flag, value)) => format!("{}={value}", flag.replace('_', "-")),
                None => a.replace('_', "-"),
            }
        })
        .collect()
}

/// Reruns this same command once per chain, prints a throttled view of the
/// progress, and summarizes the `RESULT` lines.
fn run_chains(args: &[String], chains: usize, base_id: &str, islands: &str) {
    let exe = std::env::current_exe().expect("current exe");
    let mut rest: Vec<String> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--chains" || a == "--run-id" || a == "--report-every" || a == "--islands" {
            i += 2;
            continue;
        }
        if !(a.starts_with("--chains=") || a.starts_with("--run-id=") || a.starts_with("--report-every=") || a.starts_with("--islands=")) {
            rest.push(a.clone());
        }
        i += 1;
    }
    let mut handles = Vec::new();
    for c in 1..=chains {
        let run_id = if base_id == "01" { format!("{c:02}") } else { format!("{base_id}_{c:02}") };
        let islands = islands.to_string();
        let mut child = Proc::new(&exe)
            .args(&rest)
            .args(["--chains", "1", "--run-id", &run_id, "--report-every", "60", "--islands", &islands])
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn chain");
        let stdout = child.stdout.take().unwrap();
        handles.push(std::thread::spawn(move || {
            let mut result = None;
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                println!("[chain {run_id}] {line}");
                if line.starts_with("RESULT ") {
                    result = Some(line);
                }
            }
            let status = child.wait().expect("wait for chain");
            (result, status.success())
        }));
    }
    let mut values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut failed = 0;
    for h in handles {
        let (result, ok) = h.join().unwrap();
        failed += usize::from(!ok);
        for pair in result.unwrap_or_default().split_whitespace().skip(1) {
            if let Some((key, val)) = pair.split_once('=') {
                if let Ok(x) = val.parse() {
                    values.entry(key.to_string()).or_default().push(x);
                }
            }
        }
    }
    println!("\nSummary of {chains} chains ({failed} failed):");
    println!("  {:<15} {:>10} {:>10} {:>10}", "", "min", "mean", "max");
    for (key, xs) in &values {
        let (lo, hi) = xs.iter().fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        println!("  {key:<15} {lo:>10.4} {:>10.4} {hi:>10.4}", xs.iter().sum::<f64>() / xs.len() as f64);
    }
    if failed > 0 {
        std::process::exit(1);
    }
}

fn main() {
    let args = normalized_args();
    let cli = Cli::parse_from(&args);
    macro_rules! go {
        ($module:ident, $a:ident) => {{
            if $a.common.chains > 1 {
                // Ask about islands once, before the chains start.
                simulated_mewing::cli::islands_preflight(&$a.common);
                let islands = if $a.common.islands == "stop" { "stop" } else { "connect" };
                run_chains(&args, $a.common.chains, &$a.common.run_id, islands);
            } else {
                $module::run($a);
            }
        }};
    }
    match cli.command {
        Command::SafeSeats(a) => go!(safe_seats, a),
        Command::CountySplits(a) => go!(county_splits, a),
        Command::Compactness(a) => go!(compactness, a),
        Command::CutEdges(a) => go!(cut_edges, a),
        Command::Sequential(a) => go!(sequential, a),
        Command::Dcp(a) => go!(dcp, a),
        Command::Multimember(a) => go!(multimember, a),
        Command::MultimemberSequential(a) => go!(multimember_sequential, a),
        Command::MultimemberCleanup(a) => go!(multimember_cleanup, a),
        Command::ClusterDetail(a) => go!(cluster_detail, a),
        Command::Score(a) => score::run(a),
    }
}
