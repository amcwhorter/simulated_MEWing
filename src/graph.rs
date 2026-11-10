use serde_json::Value;
use crate::det::HashMap;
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

/// Connected components, largest first.
pub fn components(graph: &Graph) -> Vec<Vec<usize>> {
    let mut seen = vec![false; graph.n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for start in 0..graph.n {
        if seen[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(v) = stack.pop() {
            comp.push(v);
            for &w in &graph.adj[v] {
                if !seen[w] {
                    seen[w] = true;
                    stack.push(w);
                }
            }
        }
        comps.push(comp);
    }
    comps.sort_by_key(|c| std::cmp::Reverse(c.len()));
    comps
}

/// Adds an edge with zero shared perimeter, so it does not change any
/// district's Polsby-Popper score: each precinct's `boundary_perim` already
/// counts its own coastline.
pub fn add_bridge(graph: &mut Graph, u: usize, v: usize) {
    let key = canon(u, v);
    if !graph.adj[key.0].contains(&key.1) {
        graph.adj[key.0].push(key.1);
        graph.adj[key.1].push(key.0);
        graph.edges.push(key);
    }
    graph.edge_perim.entry(key).or_insert(0.0);
}

/// The rule used for the paper's California runs: join each piece to a
/// precinct of the same county in the largest piece, or to the largest
/// piece's first precinct if none shares its county.
pub fn bridge_same_county(graph: &mut Graph, node_data: &[NodeData]) -> Vec<(usize, usize)> {
    let comps = components(graph);
    let mut bridges = Vec::new();
    if comps.len() <= 1 {
        return bridges;
    }
    let main = comps[0].clone();
    for comp in &comps[1..] {
        let v = comp[0];
        let county = node_data[v].county;
        let target = main.iter().find(|&&u| node_data[u].county == county).copied().unwrap_or(main[0]);
        add_bridge(graph, v, target);
        bridges.push((v, target));
    }
    bridges
}

/// One planned bridge: precinct `from` (in a smaller piece) to precinct `to`.
pub struct Bridge {
    pub from: usize,
    pub to: usize,
    pub distance: f64,
    /// Precincts and population of the piece being attached, at that moment.
    pub piece_size: usize,
    pub piece_pop: f64,
    /// Size of the piece it is attached to, at that moment.
    pub target_size: usize,
}

/// Joins the pieces one bridge at a time, always adding the shortest
/// remaining bridge between two different pieces (Kruskal's algorithm on the
/// pieces). An island next to another island is joined to it, not to the
/// mainland, so island chains stay chains.
pub fn plan_bridges(comps: &[Vec<usize>], coords: &[(f64, f64)], geographic: bool, pops: &[f64]) -> Vec<Bridge> {
    let dist = |a: usize, b: usize| -> f64 {
        let ((x1, y1), (x2, y2)) = (coords[a], coords[b]);
        if geographic {
            let (p1, p2) = (y1.to_radians(), y2.to_radians());
            let h = libm::pow(libm::sin((p2 - p1) / 2.0), 2.0)
                + libm::cos(p1) * libm::cos(p2) * libm::pow(libm::sin((x2 - x1).to_radians() / 2.0), 2.0);
            2.0 * 6371.0 * libm::asin(libm::sqrt(h))
        } else {
            libm::sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
        }
    };
    let mut candidates = Vec::new();
    for i in 0..comps.len() {
        for j in (i + 1)..comps.len() {
            let mut best = (f64::INFINITY, 0, 0);
            for &a in &comps[j] {
                for &b in &comps[i] {
                    let d = dist(a, b);
                    if d < best.0 {
                        best = (d, a, b);
                    }
                }
            }
            candidates.push((best.0, i, j, best.1, best.2));
        }
    }
    candidates.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mut parent: Vec<usize> = (0..comps.len()).collect();
    let mut size: Vec<usize> = comps.iter().map(|c| c.len()).collect();
    let mut pop: Vec<f64> = comps.iter().map(|c| c.iter().map(|&v| pops[v]).sum()).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while p[r] != r {
            r = p[r];
        }
        p[x] = r;
        r
    }
    let mut bridges = Vec::new();
    for (d, i, j, a, b) in candidates {
        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
        if ri == rj {
            continue;
        }
        // Attach the smaller piece to the larger one.
        let (small, big, from, to) = if size[rj] <= size[ri] { (rj, ri, a, b) } else { (ri, rj, b, a) };
        bridges.push(Bridge { from, to, distance: d, piece_size: size[small], piece_pop: pop[small], target_size: size[big] });
        parent[small] = big;
        size[big] += size[small];
        pop[big] += pop[small];
    }
    bridges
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
/// What the loader knows besides the graph itself.
pub struct NodeInfo {
    /// Each node's id in the JSON file.
    pub ids: Vec<String>,
    /// Node coordinates, if the file (or a centroids.csv beside it) has them.
    pub coords: Option<Vec<(f64, f64)>>,
    /// True when the coordinates are longitude/latitude.
    pub geographic: bool,
}

const COORD_COLUMNS: [(&str, &str); 9] = [
    ("C_X", "C_Y"), ("INTPTLON20", "INTPTLAT20"), ("INTPTLON", "INTPTLAT"), ("INTPTLON10", "INTPTLAT10"),
    ("centroid_x", "centroid_y"), ("lon", "lat"), ("longitude", "latitude"), ("x", "y"), ("X", "Y"),
];

fn node_coords(nodes: &[Value], path: &str) -> (Option<Vec<(f64, f64)>>, bool) {
    for (cx, cy) in COORD_COLUMNS {
        let xy: Option<Vec<(f64, f64)>> = nodes
            .iter()
            .map(|n| Some((get_opt(n, cx)?, get_opt(n, cy)?)))
            .collect();
        if let Some(xy) = xy {
            let geo = xy.iter().all(|&(x, y)| x.abs() <= 180.0 && y.abs() <= 90.0);
            return (Some(xy), geo);
        }
    }
    let csv = std::path::Path::new(path).with_file_name("centroids.csv");
    if let Ok(text) = fs::read_to_string(&csv) {
        let mut xy = vec![(f64::NAN, f64::NAN); nodes.len()];
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            if let (Some(i), Some(x), Some(y)) = (f.first().and_then(|s| s.parse::<usize>().ok()), f.get(1).and_then(|s| s.parse().ok()), f.get(2).and_then(|s| s.parse().ok())) {
                if i < xy.len() {
                    xy[i] = (x, y);
                }
            }
        }
        if xy.iter().all(|p| p.0.is_finite()) {
            let geo = xy.iter().all(|&(x, y)| x.abs() <= 180.0 && y.abs() <= 90.0);
            return (Some(xy), geo);
        }
    }
    (None, false)
}

fn get_opt(node: &Value, col: &str) -> Option<f64> {
    let v = node.get(col)?;
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).filter(|x: &f64| x.is_finite())
}

/// Loads any supported dual graph. Disconnected pieces are left as they are;
/// see `cli::load_state` for how they get joined.
pub fn load_graph(path: &str, config: &ColumnConfig) -> (Graph, Vec<NodeData>, NodeInfo) {
    let doc = read_json_file(path);
    let nodes = doc["nodes"].as_array().unwrap_or_else(|| panic!("{path} has no `nodes` array"));
    let n = nodes.len();

    let mut index: HashMap<String, usize> = HashMap::with_capacity_and_hasher(n, Default::default());
    for (i, node) in nodes.iter().enumerate() {
        let key = node.get("id").map(id_key).unwrap_or_else(|| i.to_string());
        let prev = index.insert(key.clone(), i);
        assert!(prev.is_none(), "duplicate node id {key:?} at position {i} in {path}");
    }

    let mut names = HashMap::default();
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
    let mut edge_set = crate::det::HashSet::default();
    let mut edge_perim = HashMap::default();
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
    let mut edges: Vec<(usize, usize)> = edge_set.into_iter().collect();
    edges.sort_unstable();
    let ids: Vec<String> = nodes.iter().enumerate().map(|(i, nd)| nd.get("id").map(id_key).unwrap_or_else(|| i.to_string())).collect();
    let (coords, geographic) = node_coords(nodes, path);
    (Graph { n, adj, edges, edge_perim }, node_data, NodeInfo { ids, coords, geographic })
}
