# simulated_MEWing

Redistricting optimization with simulated annealing on the marked edge walk
(MEW). This is the code for *How much do redistricting reforms constrain a
determined mapmaker?* by McWhorter, Braun, Campos, Lee, Cannon and DeFord.

Atticus McWhorter wrote the original code. Finn Braun adapted it into Rust.
Claude (Anthropic) was used to modify the Rust version and prepare this
repository.

It does two things:

1. **Rerun the paper's experiments**, all at once or one at a time.
2. **Optimize your own state** for any objective in the paper.

## Install

You need [Rust](https://rustup.rs) to build the optimizer:

```bash
git clone https://github.com/amcwhorter/simulated_MEWing
cd simulated_MEWing
cargo build --release
```

The MEW experiments and your own state need nothing else except Python 3.10+ for `repro.py`.
The comparison methods need Python packages, and some need a
[Gurobi](https://www.gurobi.com) license:

```bash
pip install -r requirements-competitors.txt
```

## Optimize your own state

Put your dual graph in the data folder, then run from the repository root:

```bash
mkdir data/PA
cp /path/to/your_graph.json data/PA/

./target/release/mew safe-seats --state PA --k 17 --chains 10
```

`--k` is the number of seats. The file format, the population, vote and county
columns, and the target party are detected and printed at the start of the run.

| Command | Objective | Default steps |
|---|---|---|
| `safe-seats` | Most safe seats for the target party | 10,000,000 |
| `county-splits` | Fewest county splits | 10,000,000 |
| `compactness` | Best Polsby-Popper score | 20,000,000 |
| `cut-edges` | Fewest cut edges | 20,000,000 |
| `sequential` | Safe seats, then county splits, then compactness | 10,000,000 per phase |
| `dcp` | Best plan for the first party in Define-Combine, against a second party that minimizes its safe seats | 10,000,000 |
| `multimember` | Most safe seats with multimember districts | 10,000,000 |

Every default is the paper's setting, including the energies and the annealing
schedule, so `--state`, `--k` and `--chains` are all you need. A few examples:

```bash
# All three objectives, 10 chains
./target/release/mew sequential --state PA --k 17 --chains 10

# A shorter run with a different compactness score
./target/release/mew compactness --state PA --k 17 --n_steps 1000000 --objective avg_inv_pp

# Concede the 2 worst districts so the rest can reach the safe threshold
./target/release/mew safe-seats --state PA --k 17 --party R --n_sacrifice 2

# Name the columns yourself if they aren't detected
./target/release/mew safe-seats --state NC --k 14 --pop-col pop2020cen --dem-col G20_PR_D --rep-col G20_PR_R

# Choose your own multimember districts
./target/release/mew multimember --state PA --k 17 --magnitudes 3,3,3,4,4 --targets 2,2,2,3,3
```

Start with a short run to check speed: time per step depends on the size of the
graph. Each command has a full list of flags, for example
`./target/release/mew sequential --help`.

### Flags you are most likely to use

| Flag | Meaning | Default |
|---|---|---|
| `--state` | A paper state, or a folder in `data/` | |
| `--graph` | Path to a JSON file, instead of `--state` | |
| `--k` | Number of seats | Paper states: known |
| `--party` | `D`, `R`, or `auto` (the statewide winner) | `auto` |
| `--chains` | Independent chains to run in parallel | 1 |
| `--n_steps` | Steps per chain | See above |
| `--n_sacrifice` | Districts to concede | 0 |
| `--safe_threshold` | Vote share that makes a seat safe | 0.55 |
| `--epsilon` | Population tolerance | 0.05 |
| `--beta_start`, `--beta_end` | Annealing schedule | Paper's value for the objective |
| `--out` | Output folder | `results` |
| `--seed` | Random seed; same seed, same result | Drawn and printed |
| `--islands` | `ask`, `connect` or `stop`; see below | `ask` |

Flags work with either underscores or hyphens.

**Conceding districts.** In a state the target party can't sweep, `--n_sacrifice`
often helps a lot. The paper used 1 in Illinois, 2 in Georgia and 4 in Texas. Try a few values.

### Graph format

Any networkx JSON export works: `nodes` with `adjacency`, or `nodes` with
`links` or `edges`. Node ids can be integers or strings. Disconnected pieces
such as islands are bridged automatically.

| Field | Needed for | If it isn't detected |
|---|---|---|
| Population | Everything | `--pop_col` |
| Presidential votes for each party | Partisan objectives | `--dem_col` and `--rep_col` |
| County | County objectives | `--county_col` |
| `area` on nodes, `shared_perim` on edges | Compactness | Add them to your graph |
| `boundary_perim` on nodes | Accurate compactness on the state border | You get a warning |

### Islands and other disconnected pieces

Every district must be contiguous, so a graph in several pieces (islands, or
precincts the file failed to link) has to be joined first. How to join them is
your decision, so MEW asks. It lists each piece with its precinct count,
population and county, and proposes joining it to the nearest other piece,
shortest gap first. Islands near each other are joined to each other, so an
island chain stays a chain rather than each island being tied to the mainland.

```
The graph is in 3 pieces: the largest has 3212 precincts, and the other 2 pieces have 3 precincts and population 3189 together.
  1. A piece of 1 precinct(s), population 2504 (precinct 3000, county 59) -> nearest piece of 3212 precinct(s) (precinct 3009, county 59), 3927.0 map units apart
     Add this bridge? [y]es / [a]ll remaining / [n]o, stop:
```

A bridge is an edge with zero shared boundary, so compactness scores don't
change. `--islands connect` accepts the proposed bridges without asking, which
you need when nothing can answer the questions, such as a batch job. If you want
different bridges, for example in New York City or Hawaii, add the edges to your
JSON yourself; MEW then has nothing to ask. Measuring distance needs precinct
coordinates: `C_X`/`C_Y`, `INTPTLON`/`INTPTLAT`, `x`/`y`, or a `centroids.csv`
(`node,x,y`) beside the JSON. Distances are in km for longitude/latitude, and in
the coordinates' own units otherwise.

If a file has several presidential elections, the newest is used and the others are listed, so you can choose a different one.

### Output

Each chain writes to `results/<STATE>/<config>/run_<id>/`:

- `best_assignment.csv`: the best plan found, as `node,district`, where `node`
  is the position in your JSON `nodes` list
- `sa_trace.csv`: progress over the run

The last line of the log is a `RESULT` line with safe seats, county splits, cut
edges and compactness. With `--chains`, a min/mean/max table follows. Add
`--save-flips` to log every accepted move, which takes a lot of disk space.

To score a saved plan:

```bash
./target/release/mew score --state PA --k 17 --plan results/PA/.../best_assignment.csv
```

## Rerun the paper

```bash
python repro.py --list         # every experiment, with rough sizes
python repro.py --no-gurobi --smoke   # a few minutes, checks your install
python repro.py --all --smoke         # the same, including Gurobi methods

python repro.py --no-gurobi    # all MEW and ReCom experiments
python repro.py --all          # everything, including Gurobi methods
python repro.py --mew-only     # MEW only; needs no Python packages
```

To run one experiment, name it. You can also limit the states:

```bash
python repro.py safe-seats
python repro.py sequential dcp --states SC,CO
```

**These are long runs.** `--all` is roughly 10,000 core-hours, about a week on
the paper's 96-core machine, and single chains can take days. Use `--jobs` to cap
the cores. Runs are safe to interrupt: run the same command again and finished
jobs are skipped. Add `--fresh` to start over.

`repro.py` prints a status report every minute, and a min/mean/max line as each
experiment finishes. Results go to `results/`:

- `summary.csv`: every reported number, by experiment and state
- `logs/`: full output of each job
- `plans/`: saved plans from MEW

| Experiment | Needs | Paper |
|---|---|---|
| `safe-seats`, `safe-seats-sweep` | MEW | Table 1, Appendix B |
| `county-splits`, `cluster-mew` | MEW | Table 1, Appendix A |
| `compactness`, `cut-edges` | MEW | Table 1, Appendix A |
| `sequential` | MEW | Table 2, Appendix C |
| `sequential-forest` | MEW | Phase 2 with the forest energy |
| `dcp` | MEW | Table 3, Appendix D |
| `multimember`, `multimember-pipeline` | MEW | Table 4, Figure 5, Appendix E |
| `recom-calibrate`, `recom-safe-seats` | Python | Table 1, Appendix B |
| `recom-county-splits`, `recom-compactness`, `recom-cut-edges` | Python | Table 1, Appendix A |
| `recom-combined` | Python | Appendix C |
| `recom-dcp` | Python | Table 3, Appendix D |
| `recom-multimember` | Python | Table 4, Appendix E |
| `shp`, `ccc-safe-seats`, `ccc-compactness`, `ccc-cut-edges` | Gurobi | Tables 1 and C.2, Appendix A |
| `csd` | Gurobi | Table 1, Appendix A |
| `bound-single-member`, `bound-multimember` | Gurobi | Tables 1 and 4 |
| `mm-shp` | Gurobi | Table 4, Appendix E |
| `exact-ip` | Gurobi | Section 3.1 |

**Seeds.** `repro.py` seeds every run with 1794, the seed behind the paper's
tables, so a rerun reproduces them exactly: the same plans, not just similar
numbers. Each chain combines the seed with its own name, so the ten chains of an
experiment still differ from each other. `--seed` picks another seed. One
exception: SHP, CCC, CSD and multimember SHP give Gurobi time limits to some
solves, and a solve that hits its limit depends on the speed of the machine.
Their results can differ slightly on other hardware. CCC gives every solve a
limit of two hours (`CCC_TIME_LIMIT` in `repro.py`) and logs each solve to
`<plan>.solves.json`. Multimember SHP is skipped in California,
where it never finished.

## Comparison methods

The code in `competitors/` comes from other research groups and keeps their
terms. Our MIT license does not cover it.

| Folder | Method | Source | License |
|---|---|---|---|
| `gerrypy/` | SHP, IP ReCom, ReCom short bursts, nested ReCom | [D-Brous/gerrypy_daniel](https://github.com/D-Brous/gerrypy_daniel) | none stated |
| `ccc/` | Carve-Complete-Cleanup, exact Polsby-Popper programs | [AustinLBuchanan/Polsby_Popper_optimization](https://github.com/AustinLBuchanan/Polsby_Popper_optimization) | GPLv3, see `competitors/ccc/LICENSE` |
| `csd/` | Cluster, Sketch, Detail | [maralshahmizad/Political-Districting-to-Minimize-County-Splits](https://github.com/maralshahmizad/Political-Districting-to-Minimize-County-Splits) | none stated |
| `mm_shp/` | Multimember SHP | [nikhgarg/gerrymandering_mmd](https://github.com/nikhgarg/gerrymandering_mmd) | none stated |

We changed each one to read this repository's data, to keep only what the
paper uses, and to print a `RESULT` line for `repro.py`. Beyond that:

- **`gerrypy/`**: a 55% safe-seat objective; the compactness step protects safe
  seats, not only majorities; precinct centroids in `data/<ST>/centroids.csv`
  replace shapefiles; multimember ReCom and the nested Define-Combine search
  are new.
- **`ccc/`**: a partisan vote-share constraint replaces the majority-minority
  constraint, plus several crash fixes. Each changed file says so at the top.
- **`csd/`**: drivers that run the original Cluster, Sketch and Detail code on
  precinct graphs. `clusterings/` holds Cluster's output, so
  `mew cluster-detail` runs without Gurobi.
- **`mm_shp/`**: two fixes to the tree generator, and a driver that picks the
  plan with the most safe seats in each sampled tree.

## Repository layout

```
src/            the optimizer (Rust)
repro.py        runs the paper's experiments
data/           state graphs; add yours here
competitors/    comparison methods, with their own licenses
scripts/        upper bounds on safe seats (needs Gurobi)
```

## License

MIT for this repository's own code. The code in `competitors/` belongs to its
original authors; see [Comparison methods](#comparison-methods).

## Citation

McWhorter, Braun, Campos, Lee, Cannon, DeFord. *How much do redistricting
reforms constrain a determined mapmaker?*
