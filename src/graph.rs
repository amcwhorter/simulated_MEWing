use serde_json::Value;
use std::collections::HashMap;
use std::fs;

/// Per-node data needed by the energies.
#[derive(Debug, Clone, Default)]
pub struct NodeData {
    pub population: f64,
    pub d_votes: f64,
    pub r_votes: f64,
    pub county: i64,
    /// Precinct area, for Polsby-Popper.
    pub area: f64,
    /// Length of this precinct's boundary on the state's outer border.
    pub boundary_perim: f64,
}

pub struct Graph {
    pub n: usize,
    pub adj: Vec<Vec<usize>>,
    /// canonicalized (u < v) undirected edges
    pub edges: Vec<(usize, usize)>,
    /// shared boundary length between adjacent precincts, keyed by
    /// canonicalized edge. Needed for Polsby-Popper only.
    pub edge_perim: HashMap<(usize, usize), f64>,
}

impl Graph {
    pub fn degree(&self, v: usize) -> usize {
        self.adj[v].len()
    }
}

/// Column names in the node records.
pub struct ColumnConfig {
    pub population_col: String,
    pub d_col: String,
    pub r_col: String,
    /// Empty when the graph has no county column.
    pub county_col: String,
}

fn get_f64(node: &Value, col: &str) -> f64 {
    match node.get(col) {
        Some(v) => v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).unwrap_or(0.0),
        None => 0.0,
    }
}

fn canon(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

/// Connects any disconnected components to the graph's largest component
/// with a zero-`shared_perim` bridge edge. These are real, physically
/// disconnected precincts (offshore islands, harbor slivers), not a data
/// error -- contributing 0 extra perimeter is the correct modeling choice,
/// since each precinct's own `boundary_perim` already counts its full
/// real-world coastline as "outer border". Bridges to a same-county node in
/// the largest component when one exists (administratively the natural
/// neighbor for an island precinct), falling back to the largest
/// component's first node otherwise.
///
/// Required because `recursive_tree_part`/Wilson's-algorithm spanning trees
/// assume full connectivity, and silently *hang* (not panic, not error) on
/// a genuinely disconnected node set -- a loop-erased random walk confined
/// to its own small component can never reach the tree root in a different
/// component, so it spins forever with no progress and no crash. Found via
/// CA's `ca.json` (9 disconnected components, 11 nodes total out of 20799 --
/// Catalina Island and similar), which hung every `compactness` process for
/// ~19 hours with zero output before this was diagnosed.
fn fixup_discontiguities(graph: &mut Graph, node_data: &[NodeData]) {
    let n = graph.n;
    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(v) = stack.pop() {
            comp.push(v);
            for &w in &graph.adj[v] {
                if !visited[w] {
                    visited[w] = true;
                    stack.push(w);
                }
            }
        }
        components.push(comp);
    }
    if components.len() <= 1 {
        return;
    }
    components.sort_by_key(|c| std::cmp::Reverse(c.len()));
    let main = components[0].clone();
    eprintln!(
        "fixup_discontiguities: {} disconnected component(s) found beyond the main one ({} nodes) -- bridging with zero-perim edges",
        components.len() - 1,
        main.len()
    );
    for comp in &components[1..] {
        let v = comp[0];
        let county = node_data[v].county;
        let target = main.iter().find(|&&u| node_data[u].county == county).copied().unwrap_or(main[0]);
        let key = canon(v, target);
        graph.adj[key.0].push(key.1);
        graph.adj[key.1].push(key.0);
        graph.edges.push(key);
        graph.edge_perim.entry(key).or_insert(0.0);
        eprintln!("  bridged node {v} (county {county}, component size {}) -> node {target}", comp.len());
    }
}

/// Reads a dual-graph JSON file, tolerating the bare `NaN` tokens Python's
/// `json.dump` writes (CA's zero-population precincts have them).
pub fn read_json_file(path: &str) -> Value {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
    let sanitized = raw.replace("NaN", "null");
    serde_json::from_str(&sanitized).unwrap_or_else(|e| panic!("failed to parse {path}: {e}"))
}

fn id_key(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// County values may be integers, whole-number floats, zero-padded strings,
/// or names. Numeric values keep their value; names get a fresh integer id.
fn county_code(node: &Value, col: &str, names: &mut HashMap<String, i64>) -> i64 {
    let Some(v) = node.get(col) else { return -1 };
    if let Some(i) = v.as_i64() {
        return i;
    }
    if let Some(f) = v.as_f64().filter(|f| f.fract() == 0.0) {
        return f as i64;
    }
    match v.as_str() {
        Some(s) => {
            if let Ok(i) = s.trim().parse::<i64>() {
                return i;
            }
            let next = 1_000_000_000 + names.len() as i64;
            *names.entry(s.to_string()).or_insert(next)
        }
        None => -1,
    }
}

/// Which JSON shape a document uses, for the startup message.
pub fn detect_format(doc: &Value) -> &'static str {
    match (doc.get("adjacency").is_some(), doc.get("links").is_some() || doc.get("edges").is_some()) {
        (true, _) => "nodes+adjacency",
        (false, true) => "nodes+links",
        _ => "unknown",
    }
}

/// Loads any supported dual graph, then bridges disconnected components.
pub fn load_graph(path: &str, config: &ColumnConfig) -> (Graph, Vec<NodeData>) {
    let doc = read_json_file(path);
    let nodes = doc["nodes"].as_array().unwrap_or_else(|| panic!("{path} has no `nodes` array"));
    let n = nodes.len();

    let mut index: HashMap<String, usize> = HashMap::with_capacity(n);
    for (i, node) in nodes.iter().enumerate() {
        let key = node.get("id").map(id_key).unwrap_or_else(|| i.to_string());
        let prev = index.insert(key.clone(), i);
        assert!(prev.is_none(), "duplicate node id {key:?} at position {i} in {path}");
    }

    let mut names = HashMap::new();
    let node_data: Vec<NodeData> = nodes
        .iter()
        .map(|node| NodeData {
            population: get_f64(node, &config.population_col),
            d_votes: get_f64(node, &config.d_col),
            r_votes: get_f64(node, &config.r_col),
            county: county_code(node, &config.county_col, &mut names),
            area: get_f64(node, "area"),
            boundary_perim: get_f64(node, "boundary_perim"),
        })
        .collect();

    let mut adj = vec![Vec::new(); n];
    let mut edge_set = std::collections::HashSet::new();
    let mut edge_perim = HashMap::new();
    let lookup = |v: &Value| -> usize {
        let key = id_key(v);
        *index.get(&key).unwrap_or_else(|| panic!("unknown node id {key:?} in {path}"))
    };
    let mut add = |u: usize, v: usize, perim: Option<f64>| {
        if u == v {
            return;
        }
        let key = canon(u, v);
        if edge_set.insert(key) {
            adj[key.0].push(key.1);
            adj[key.1].push(key.0);
        }
        if let Some(p) = perim {
            edge_perim.insert(key, p);
        }
    };

    if let Some(adjacency) = doc.get("adjacency").and_then(|a| a.as_array()) {
        assert_eq!(adjacency.len(), n, "adjacency length != node count in {path}");
        for (u, neighbors) in adjacency.iter().enumerate() {
            for entry in neighbors.as_array().expect("adjacency entry list") {
                let v = lookup(entry.get("id").expect("neighbor id"));
                add(u, v, entry.get("shared_perim").and_then(|x| x.as_f64()));
            }
        }
    } else {
        let links = doc
            .get("links")
            .or_else(|| doc.get("edges"))
            .and_then(|l| l.as_array())
            .unwrap_or_else(|| panic!("{path} has none of `adjacency`, `links`, `edges`"));
        for link in links {
            let u = lookup(link.get("source").expect("link source"));
            let v = lookup(link.get("target").expect("link target"));
            add(u, v, link.get("shared_perim").and_then(|x| x.as_f64()));
        }
    }
    let edges: Vec<(usize, usize)> = edge_set.into_iter().collect();
    let mut graph = Graph { n, adj, edges, edge_perim };
    fixup_discontiguities(&mut graph, &node_data);
    (graph, node_data)
}
