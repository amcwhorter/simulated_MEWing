//! Shared command-line options, state resolution, column auto-detection and
//! the machine-readable `RESULT` line every command ends with.
use crate::energy::{Party, count_seats_above, cut_edges, district_polsby_popper, total_county_splits};
use crate::graph::{ColumnConfig, Graph, NodeData, add_bridge, bridge_same_county, components, detect_format, load_graph, plan_bridges, read_json_file};
use crate::sa::Schedule;
use clap::Args as ClapArgs;
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(ClapArgs, Debug, Clone)]
pub struct Common {
    /// Paper state (SC, CO, GA, IL, TX, CA), or the name of a folder in data/.
    #[arg(long)]
    pub state: Option<String>,
    /// Path to a dual-graph JSON file (instead of --state).
    #[arg(long)]
    pub graph: Option<String>,
    /// Number of seats. Required for your own state.
    #[arg(long)]
    pub k: Option<usize>,
    /// Target party: D, R, or auto (the statewide two-party winner).
    #[arg(long, default_value = "auto")]
    pub party: String,
    /// Population column (auto-detected if omitted).
    #[arg(long)]
    pub pop_col: Option<String>,
    /// Democratic vote column (auto-detected if omitted).
    #[arg(long)]
    pub dem_col: Option<String>,
    /// Republican vote column (auto-detected if omitted).
    #[arg(long)]
    pub rep_col: Option<String>,
    /// County column (auto-detected if omitted).
    #[arg(long)]
    pub county_col: Option<String>,
    /// Population tolerance: each district stays within this fraction of ideal.
    #[arg(long, default_value_t = 0.05)]
    pub epsilon: f64,
    /// Label for this chain's output folder.
    #[arg(long, default_value = "01")]
    pub run_id: String,
    /// Run this many independent chains in parallel and summarize them.
    #[arg(long, default_value_t = 1)]
    pub chains: usize,
    /// Output folder.
    #[arg(long, default_value = "results")]
    pub out: String,
    /// Log every accepted move to sa_flips.csv (large: gigabytes per run).
    #[arg(long)]
    pub save_flips: bool,
    /// Random seed. Each chain combines it with its --run-id, so chains differ
    /// but every rerun with the same seed and run id is identical.
    /// Without it, a seed is drawn and printed so the run can be repeated.
    #[arg(long)]
    pub seed: Option<u64>,
    /// What to do if the graph is in several pieces (islands): ask, connect
    /// (join each to its nearest piece without asking), or stop.
    #[arg(long, default_value = "ask")]
    pub islands: String,
    /// Seconds between progress lines.
    #[arg(long, default_value_t = 30.0)]
    pub report_every: f64,
}

static REPORT_EVERY_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(30_000);
static LAST_REPORT: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// True at most once every --report-every seconds; the first call is true.
pub fn progress_due() -> bool {
    let every = std::time::Duration::from_millis(REPORT_EVERY_MS.load(std::sync::atomic::Ordering::Relaxed));
    let mut last = LAST_REPORT.lock().unwrap();
    match *last {
        Some(t) if t.elapsed() < every => false,
        _ => {
            *last = Some(std::time::Instant::now());
            true
        }
    }
}

/// The chain's random number generator, from --seed and --run-id. `extra`
/// separates independent streams inside one chain.
pub fn make_rng(common: &Common, extra: &str) -> rand::rngs::StdRng {
    use rand::SeedableRng;
    let seed = *CHAIN_SEED.get_or_init(|| {
        let base = common.seed.unwrap_or_else(rand::random);
        if common.seed.is_none() {
            println!("No --seed given; using --seed {base}");
        }
        // FNV-1a over the base seed and the run id: stable across platforms.
        let mut h: u64 = 0xcbf29ce484222325;
        for b in base.to_le_bytes().iter().chain(common.run_id.as_bytes()) {
            h = (h ^ *b as u64).wrapping_mul(0x100000001b3);
        }
        h
    });
    let mut h = seed;
    for b in extra.as_bytes() {
        h = (h ^ *b as u64).wrapping_mul(0x100000001b3);
    }
    rand::rngs::StdRng::seed_from_u64(h)
}

static CHAIN_SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// sa_flips.csv if --save-flips was passed, otherwise nowhere.
pub fn flips_writer(common: &Common, run_dir: &str) -> Box<dyn std::io::Write> {
    if common.save_flips {
        Box::new(std::io::BufWriter::new(std::fs::File::create(format!("{run_dir}/sa_flips.csv")).expect("create flips file")))
    } else {
        Box::new(std::io::sink())
    }
}

pub struct StateSpec {
    pub name: String,
    pub data_path: String,
    pub columns: ColumnConfig,
    pub k: usize,
    pub epsilon: f64,
    pub beta_start: f64,
    pub beta_end: f64,
    pub schedule: Schedule,
    pub target_party: Party,
    /// ask, connect, stop, or paper (the fixed rule used for the paper's states).
    pub islands: String,
}

struct Preset {
    path: &'static str,
    k: usize,
    pop: &'static str,
    dem: &'static str,
    rep: &'static str,
    county: &'static str,
    party: Party,
}

fn preset(name: &str) -> Option<Preset> {
    let (path, k, pop, dem, rep, county, party) = match name {
        "SC" => ("data/SC/SC_Processed_Precincts.json", 7, "population", "G24PREDHAR", "G24PRERTRU", "COUNTYFP", Party::Rep),
        "GA" => ("data/GA/GA_Processed_Precincts.json", 14, "population", "G20PREDBID", "G20PRERTRU", "COUNTYFP", Party::Rep),
        "CO" => ("data/CO/co.json", 8, "TOTPOP", "PRE20D", "PRE20R", "COUNTYFP20", Party::Dem),
        "IL" => ("data/IL/il.json", 17, "TOTPOP", "PRE20D", "PRE20R", "COUNTYFP20", Party::Dem),
        "TX" => ("data/TX/tx.json", 38, "TOTPOP", "PRE20D", "PRE20R", "CNTY18", Party::Rep),
        "CA" => ("data/CA/ca.json", 52, "TOTPOP", "PRE20D", "PRE20R", "FIPS_CODE", Party::Dem),
        _ => return None,
    };
    Some(Preset { path, k, pop, dem, rep, county, party })
}

/// Every column name that appears on some node, case preserved.
fn node_columns(doc: &Value) -> BTreeSet<String> {
    let mut cols = BTreeSet::new();
    if let Some(nodes) = doc["nodes"].as_array() {
        for node in nodes.iter().take(200) {
            if let Some(obj) = node.as_object() {
                cols.extend(obj.keys().cloned());
            }
        }
    }
    cols
}

fn first_match(cols: &BTreeSet<String>, names: &[&str]) -> Option<String> {
    for name in names {
        if let Some(c) = cols.iter().find(|c| c.eq_ignore_ascii_case(name)) {
            return Some(c.clone());
        }
    }
    None
}

/// `(year, dem, rep)` for columns that look like a presidential election.
/// Underscores and case are ignored, so all of these match:
/// PRE20D/PRE20R, PRES16D/PRES16R, G20PREDBID/G20PRERTRU, G20_PR_D/G20_PR_R.
fn presidential_pairs(cols: &BTreeSet<String>) -> Vec<(u32, String, String)> {
    let norm = |c: &str| c.to_uppercase().replace('_', "");
    let year = |s: &str| if s.len() == 2 && s.bytes().all(|b| b.is_ascii_digit()) { s.parse::<u32>().ok() } else { None };
    let find = |pred: &dyn Fn(&str) -> bool| cols.iter().find(|o| pred(&norm(o))).cloned();
    let mut pairs = Vec::new();
    for c in cols {
        let n = norm(c);
        // PRE20D, PRES20D
        for prefix in ["PRES", "PRE"] {
            if let Some(rest) = n.strip_prefix(prefix) {
                if rest.len() == 3 && rest.ends_with('D') {
                    if let (Some(y), Some(r)) = (year(&rest[..2]), find(&|o| o == format!("{prefix}{}R", &rest[..2]))) {
                        pairs.push((y, c.clone(), r));
                    }
                }
            }
        }
        if n.len() >= 6 && n.starts_with('G') {
            if let Some(y) = year(&n[1..3]) {
                let tail = &n[3..];
                // G20PREDBID / G20PRERTRU
                if tail.starts_with("PRED") {
                    if let Some(r) = find(&|o| o.starts_with(&format!("G{}PRER", &n[1..3]))) {
                        pairs.push((y, c.clone(), r));
                    }
                }
                // G20_PR_D / G20_PR_R
                if tail == "PRD" {
                    if let Some(r) = find(&|o| o == format!("G{}PRR", &n[1..3])) {
                        pairs.push((y, c.clone(), r));
                    }
                }
            }
        }
    }
    pairs
}

fn detect_columns(common: &Common, doc: &Value, path: &str) -> ColumnConfig {
    let cols = node_columns(doc);
    let listing = || cols.iter().cloned().collect::<Vec<_>>().join(", ");
    let population_col = common.pop_col.clone().or_else(|| {
        first_match(&cols, &["TOTPOP", "TOTPOP20", "TOTPOP2020", "POP20", "pop2020cen", "POP2020", "POP100", "population", "TOT_POP", "POP", "P0010001", "TAPERSONS", "TOTPOP10", "pop2010cen"])
    }).unwrap_or_else(|| panic!("no population column found in {path}. Pass --pop-col. Columns: {}", listing()));
    let county_col = common.county_col.clone().or_else(|| {
        first_match(&cols, &["COUNTYFP20", "COUNTYFP", "COUNTYFP10", "CNTY18", "FIPS_CODE", "COUNTY", "CNTY", "CNTYFP", "COUNTYFIPS", "county_fips", "county_nam", "county_name", "COUNTYNAME", "county_id"])
    }).unwrap_or_default();
    let (d_col, r_col) = match (&common.dem_col, &common.rep_col) {
        (Some(d), Some(r)) => (d.clone(), r.clone()),
        (None, None) => {
            let mut pairs = presidential_pairs(&cols);
            pairs.sort();
            pairs.dedup();
            match pairs.len() {
                0 => panic!("no presidential vote columns found in {path}. Pass --dem-col and --rep-col. Columns: {}", listing()),
                1 => (pairs[0].1.clone(), pairs[0].2.clone()),
                _ => {
                    let (_, d, r) = pairs.last().unwrap().clone();
                    let others: Vec<String> = pairs[..pairs.len() - 1].iter().map(|(_, d, r)| format!("{d}/{r}")).collect();
                    println!("Several elections found; using the newest presidential one, {d}/{r}. Others: {}. Choose with --dem-col and --rep-col.", others.join(", "));
                    (d, r)
                }
            }
        }
        _ => panic!("pass both --dem-col and --rep-col, or neither"),
    };
    for (flag, col) in [("--pop-col", &population_col), ("--dem-col", &d_col), ("--rep-col", &r_col)] {
        assert!(cols.contains(col), "{flag} {col}: no such column in {path}. Columns: {}", listing());
    }
    ColumnConfig { population_col, d_col, r_col, county_col }
}

fn find_state_json(name: &str) -> String {
    let dir = format!("data/{name}");
    let mut jsons: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|_| panic!("unknown state {name}: no folder {dir}. Paper states: SC, CO, GA, IL, TX, CA."))
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().to_string())
        .filter(|p| p.ends_with(".json"))
        .collect();
    jsons.sort();
    match jsons.len() {
        1 => jsons.remove(0),
        0 => panic!("no .json file in {dir}"),
        _ => panic!("several .json files in {dir}; pick one with --graph: {jsons:?}"),
    }
}

fn parse_party(s: &str) -> Option<Party> {
    match s.to_uppercase().as_str() {
        "D" | "DEM" => Some(Party::Dem),
        "R" | "REP" => Some(Party::Rep),
        "AUTO" => None,
        other => panic!("--party must be D, R or auto, not {other}"),
    }
}

/// Turns the command line into a concrete state: a paper preset, a folder in
/// data/, or a file given with --graph. Prints every automatic choice.
pub fn resolve(common: &Common) -> StateSpec {
    REPORT_EVERY_MS.store((common.report_every.max(0.0) * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
    let name_upper = common.state.as_ref().map(|s| s.to_uppercase());
    let paper = if common.graph.is_none() { name_upper.as_deref().and_then(preset) } else { None };
    let (path, name) = match (&common.graph, &paper, &name_upper) {
        (Some(g), _, n) => (
            g.clone(),
            n.clone().unwrap_or_else(|| std::path::Path::new(g).file_stem().unwrap().to_string_lossy().to_string()),
        ),
        (None, Some(p), Some(n)) => (p.path.to_string(), n.clone()),
        (None, None, Some(n)) => (find_state_json(n), n.clone()),
        _ => panic!("pass --state or --graph"),
    };

    let is_paper = paper.is_some();
    let (columns, k, target_party) = if let Some(p) = paper {
        let columns = ColumnConfig {
            population_col: common.pop_col.clone().unwrap_or(p.pop.to_string()),
            d_col: common.dem_col.clone().unwrap_or(p.dem.to_string()),
            r_col: common.rep_col.clone().unwrap_or(p.rep.to_string()),
            county_col: common.county_col.clone().unwrap_or(p.county.to_string()),
        };
        (columns, common.k.unwrap_or(p.k), parse_party(&common.party).unwrap_or(p.party))
    } else {
        let doc = read_json_file(&path);
        let columns = detect_columns(common, &doc, &path);
        let k = common.k.unwrap_or_else(|| panic!("--k (the number of seats) is required for your own state"));
        let party = parse_party(&common.party).unwrap_or_else(|| {
            let total = |col: &str| -> f64 {
                doc["nodes"].as_array().unwrap().iter().filter_map(|n| n.get(col).and_then(|v| v.as_f64())).sum()
            };
            let (d, r) = (total(&columns.d_col), total(&columns.r_col));
            assert!(d + r > 0.0, "vote columns {} and {} are empty", columns.d_col, columns.r_col);
            if d >= r { Party::Dem } else { Party::Rep }
        });
        println!(
            "Detected: format={} population={} dem={} rep={} county={} party={} k={k}",
            detect_format(&doc),
            columns.population_col,
            columns.d_col,
            columns.r_col,
            if columns.county_col.is_empty() { "(none)" } else { &columns.county_col },
            match party { Party::Dem => "D", Party::Rep => "R" },
        );
        (columns, k, party)
    };

    assert!(["ask", "connect", "stop"].contains(&common.islands.as_str()), "--islands must be ask, connect or stop");
    let islands = if is_paper { "paper".to_string() } else { common.islands.clone() };
    StateSpec {
        islands,
        name,
        data_path: path,
        columns,
        k,
        epsilon: common.epsilon,
        beta_start: 100.0,
        beta_end: 1000.0,
        schedule: Schedule::Cosine,
        target_party,
    }
}

pub fn load_state(spec: &StateSpec) -> (Graph, Vec<NodeData>) {
    let (mut graph, node_data, info) = load_graph(&spec.data_path, &spec.columns);
    connect_islands(spec, &mut graph, &node_data, &info);
    (graph, node_data)
}

/// Joins a graph that is in several pieces, so every plan can be contiguous.
/// For your own states this is your decision: the run stops to describe each
/// bridge and ask, unless --islands says otherwise. For the paper's states it
/// applies the rule the paper used.
fn connect_islands(spec: &StateSpec, graph: &mut Graph, node_data: &[NodeData], info: &crate::graph::NodeInfo) {
    let comps = components(graph);
    if comps.len() <= 1 {
        return;
    }
    let n_island: usize = comps[1..].iter().map(|c| c.len()).sum();
    let pop_island: f64 = comps[1..].iter().flatten().map(|&v| node_data[v].population).sum();
    if spec.islands == "paper" {
        let bridges = bridge_same_county(graph, node_data);
        println!(
            "{}: joined {} islands ({n_island} precincts, population {pop_island:.0}) to a same-county precinct on the mainland, as in the paper.",
            spec.name,
            bridges.len()
        );
        return;
    }
    let pops: Vec<f64> = node_data.iter().map(|d| d.population).collect();
    println!(
        "\nThe graph is in {} pieces: the largest has {} precincts, and the other {} pieces have {n_island} precincts and population {pop_island:.0} together.",
        comps.len(),
        comps[0].len(),
        comps.len() - 1
    );
    let Some(coords) = &info.coords else {
        panic!(
            "No precinct coordinates found, so the nearest piece cannot be measured. Either connect the pieces \
             in your JSON, or add coordinates (C_X/C_Y, INTPTLON/INTPTLAT, x/y, or a centroids.csv with node,x,y beside the JSON)."
        )
    };
    let bridges = plan_bridges(&comps, coords, info.geographic, &pops);
    let unit = if info.geographic { "km" } else { "map units" };
    let county = |v: usize| node_data[v].county;
    let describe = |i: usize, b: &crate::graph::Bridge| {
        format!(
            "  {}. A piece of {} precinct(s), population {:.0} (precinct {}, county {}) -> nearest piece of {} precinct(s) (precinct {}, county {}), {:.1} {unit} apart",
            i + 1, b.piece_size, b.piece_pop, info.ids[b.from], county(b.from), b.target_size, info.ids[b.to], county(b.to), b.distance
        )
    };
    println!("Each piece is joined to its nearest neighbour, shortest gap first, so chains of islands are joined to each other.");
    println!("A bridge is an edge with zero shared boundary, so it does not change compactness scores.\n");
    match spec.islands.as_str() {
        "connect" => {
            for (i, b) in bridges.iter().enumerate() {
                println!("{}", describe(i, b));
                add_bridge(graph, b.from, b.to);
            }
        }
        "stop" => {
            for (i, b) in bridges.iter().enumerate() {
                println!("{}", describe(i, b));
            }
            panic!("the graph is not connected (--islands stop). The bridges above are what --islands connect would add.");
        }
        _ => {
            use std::io::{BufRead, IsTerminal, Write};
            if !std::io::stdin().is_terminal() {
                for (i, b) in bridges.iter().enumerate() {
                    println!("{}", describe(i, b));
                }
                panic!("the graph is not connected and there is no terminal to ask. Rerun with --islands connect to add the bridges above, or connect the pieces in your JSON.");
            }
            let mut all = false;
            for (i, b) in bridges.iter().enumerate() {
                println!("{}", describe(i, b));
                if !all {
                    print!("     Add this bridge? [y]es / [a]ll remaining / [n]o, stop: ");
                    std::io::stdout().flush().ok();
                    let mut answer = String::new();
                    std::io::stdin().lock().read_line(&mut answer).ok();
                    match answer.trim().to_lowercase().as_str() {
                        "y" | "yes" => {}
                        "a" | "all" => all = true,
                        _ => {
                            println!("Stopped. Connect the pieces in your JSON the way you want, or rerun with --islands connect.");
                            std::process::exit(1);
                        }
                    }
                }
                add_bridge(graph, b.from, b.to);
            }
            println!("Added {} bridges. Next time, --islands connect skips these questions.\n", bridges.len());
        }
    }
}

/// With --chains, asks about islands once here, so the chains themselves
/// can run with --islands connect. Returns false if the user said no.
pub fn islands_preflight(common: &Common) -> bool {
    if common.islands != "ask" {
        return true;
    }
    let spec = resolve(common);
    let _ = load_state(&spec);
    true
}

/// Stops with a clear message if the graph cannot support county objectives.
pub fn require_counties(spec: &StateSpec) {
    assert!(!spec.columns.county_col.is_empty(), "this objective needs counties, and no county column was found. Pass --county-col.");
}

/// Stops with a clear message if the graph cannot support Polsby-Popper.
pub fn require_geometry(graph: &Graph, node_data: &[NodeData]) {
    let area: f64 = node_data.iter().map(|d| d.area).sum();
    let perim: f64 = graph.edge_perim.values().sum();
    assert!(area > 0.0, "this objective needs an `area` field on each node");
    assert!(perim > 0.0, "this objective needs a `shared_perim` field on each edge");
    if node_data.iter().all(|d| d.boundary_perim == 0.0) {
        eprintln!("warning: no node has `boundary_perim`, so districts on the state border will look more compact than they are");
    }
}

/// `k` seats as evenly as possible over floor(k/3) districts, the scheme the
/// paper's multimember SHP runs use.
pub fn default_magnitudes(k: usize) -> Vec<usize> {
    let n = (k / 3).max(1);
    let (base, extra) = (k / n, k % n);
    (0..n).map(|i| if i < n - extra { base } else { base + 1 }).collect()
}

/// Per-district seat targets: the most even targets whose total vote cost
/// (t/(m+1) + swing) * m fits inside the party's statewide vote.
pub fn default_targets(magnitudes: &[usize], share: f64, swing: f64) -> Vec<usize> {
    let seats: usize = magnitudes.iter().sum();
    let budget = share * seats as f64;
    let cost = |t: usize, m: usize| (t as f64 / (m as f64 + 1.0) + swing) * m as f64;
    let mut targets = vec![0usize; magnitudes.len()];
    let mut spent: f64 = magnitudes.iter().map(|&m| cost(0, m)).sum();
    loop {
        let next = (0..targets.len())
            .filter(|&d| targets[d] < magnitudes[d])
            .min_by(|&a, &b| {
                (targets[a] as f64 / magnitudes[a] as f64).partial_cmp(&(targets[b] as f64 / magnitudes[b] as f64)).unwrap()
            });
        let Some(d) = next else { break };
        let added = cost(targets[d] + 1, magnitudes[d]) - cost(targets[d], magnitudes[d]);
        if spent + added > budget {
            break;
        }
        spent += added;
        targets[d] += 1;
    }
    targets
}

/// Final machine-readable line, read by `--chains` and by repro.py. For
/// multimember plans pass the seat count, since `safe` there is not a
/// per-district threshold.
pub fn print_result(spec: &StateSpec, graph: &Graph, node_data: &[NodeData], plan: &[usize], k: usize, safe_threshold: f64, seats: Option<usize>) {
    let d: Vec<f64> = node_data.iter().map(|x| x.d_votes).collect();
    let r: Vec<f64> = node_data.iter().map(|x| x.r_votes).collect();
    let counties: Vec<i64> = node_data.iter().map(|x| x.county).collect();
    let areas: Vec<f64> = node_data.iter().map(|x| x.area).collect();
    let perims: Vec<f64> = node_data.iter().map(|x| x.boundary_perim).collect();
    let safe = seats.unwrap_or_else(|| count_seats_above(plan, k, &d, &r, &spec.target_party, safe_threshold));
    let splits = if spec.columns.county_col.is_empty() { 0 } else { total_county_splits(plan, &counties) };
    let pp = district_polsby_popper(graph, &areas, &perims, plan, k);
    let m = k as f64;
    println!(
        "RESULT safe_seats={safe} county_splits={splits} cut_edges={} avg_pp={:.4} avg_inv_pp={:.4} schwartzberg={:.4}",
        cut_edges(&graph.edges, plan),
        pp.iter().sum::<f64>() / m,
        pp.iter().map(|p| 1.0 / p).sum::<f64>() / m,
        pp.iter().map(|p| (1.0 / p).sqrt()).sum::<f64>() / m,
    );
}
