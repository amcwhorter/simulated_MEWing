# Data

Precinct dual graphs for the six paper states. Each node has population, area,
county and presidential votes; each edge has its shared boundary length.
`centroids.csv` gives one precinct centroid per node, in EPSG:3078 metres.

| State | File | Seats | Election | Source |
|---|---|---|---|---|
| SC | `SC/SC_Processed_Precincts.json` | 7 | 2024 | Vassar Undergraduate Summer Research Institute |
| CO | `CO/co.json` | 8 | 2020 | [eveomett-states](https://github.com/eveomett-states) |
| GA | `GA/GA_Processed_Precincts.json` | 14 | 2020 | Vassar Undergraduate Summer Research Institute |
| IL | `IL/il.json` | 17 | 2020 | [eveomett-states](https://github.com/eveomett-states) |
| TX | `TX/tx.json` | 38 | 2020 | [eveomett-states](https://github.com/eveomett-states) |
| CA | `CA/ca.json` | 52 | 2020 | Prepared by the authors |

To add a state, make a folder here with one JSON file: `data/PA/pa.json`.
The enacted-district columns in these files are not used by anything here, and
some are out of date (CA's `CDDIST` is the old 53-district map).
