# BRT Spine Extraction via Centrality-Based Graph Sparsification

A graph-theoretic pipeline for extracting an optimal transit "spine" and
station placements from a road network, framed entirely in terms of standard
graph algorithms: centrality measures, subgraph induction, connected
components, graph diameter, and shortest-path trees.

![Full road network graph](assets/full_graph.jpg)
*The road network modeled as an undirected weighted graph G = (V, E, w),
where w(e) is the physical length of edge e (Dharwad–Hubballi region).*

## Problem framing

Model the road network as an **undirected weighted graph** `G = (V, E, w)`:
- `V` = intersections / road-network nodes
- `E` = road segments connecting them
- `w: E → ℝ⁺` = physical edge length (metres)
- A **vertex weight function** `p: V → ℝ⁺` = local population estimate

The goal is to find a single path `P ⊆ G` (the "spine") that:
1. Runs through the highest-importance part of the network, and
2. Approximates the graph's own **diameter path** — the longest shortest-path
   in the network — so the resulting transit line spans the network's full
   extent rather than a short local detour.

Station placement then reduces to a facility-location problem restricted to `P`.

## Method

### 1. Vertex/edge importance via centrality measures

Two classical centrality measures are computed on `G` and compared:

- **Edge Betweenness Centrality (EBC)**: for edge `e`,
  `EBC(e) = Σ_{s≠t} σ(s,t | e) / σ(s,t)`, i.e. the fraction of all-pairs
  shortest paths passing through `e`. Captures **bridging/bottleneck**
  structure — high EBC edges are the ones many shortest paths must cross.
  Precomputed offline (exact EBC is `O(|V|·|E|)`, expensive on large graphs)
  and loaded from CSV.

- **Eigenvector Centrality (EVC)**: the principal eigenvector of the
  adjacency matrix, `Ax = λx`. Captures **hub-like** structure — vertices (and
  by extension edges) connected to other well-connected vertices score higher.
  Computed on GPU via power iteration (`cugraph.eigenvector_centrality`,
  200 iterations, tolerance `1e-6`) — under a second even on graphs with tens
  of thousands of edges.

Each measure is also tested in a **population-adjusted** variant, where the
raw score is scaled by the endpoint vertex weights:
`score_adj(e) = score(e) · (p(u) + p(v)) / 2` for edge `e = (u,v)`.
This gives **4 scoring functions** total: `ebc`, `evc`, `adj_ebc`, `adj_evc`.

### 2. Sparsification: top-quantile edge induced subgraph

For a chosen percentile `q` (10/15/20/25% tested), threshold at the
`(1 − q)`-quantile of the score distribution and induce the subgraph on
edges scoring above it:

```
E_skel = { e ∈ E : score(e) ≥ Quantile(1-q) }
G_skel = (V, E_skel)
```

`G_skel` is generally disconnected, so the pipeline takes its
**largest connected component (LCC)** via `cugraph.connected_components`,
discarding all smaller components. This is the standard trick for turning a
noisy thresholded subgraph into a single coherent structure to route on.

### 3. Reweighting for routing: score as inverse-cost

To route by "importance" rather than by raw distance, each surviving edge is
assigned a **routing cost** inversely proportional to its centrality score:

```
cost(e) = length(e) / (score(e) + ε)
```

so that high-centrality edges become cheap to traverse and low-centrality
edges expensive — shortest paths under this cost function are pulled toward
the structurally important part of the network.

### 4. Approximating the graph diameter (double-sweep SSSP)

Computing the true diameter of `G_skel` exactly requires all-pairs shortest
paths — infeasible at this scale. Instead the pipeline uses the standard
**double-sweep heuristic**:

1. Pick an arbitrary seed vertex (highest-degree vertex, in this
   implementation) and run single-source shortest path (SSSP / Dijkstra) from it.
2. Let `p_A` = the vertex with maximum distance from the seed.
3. Run SSSP again from `p_A`. Let `p_B` = the vertex with maximum distance
   from `p_A`.
4. `(p_A, p_B)` approximates the two **diametrically opposed poles** of the
   graph, and `d(p_A, p_B)` approximates the graph diameter.

This is a well-known 2-BFS/2-Dijkstra approximation used because exact
diameter computation doesn't scale, and it tends to find endpoints very
close to the true diameter in practice on road-network-like graphs.

### 5. The spine as a shortest-path tree traversal

With the SSSP predecessor tree computed from `p_A` already available,
the spine is simply the **predecessor-pointer walk** from `p_B` back to `p_A`
— i.e. the shortest path between the two poles under the cost-reweighted
graph. This single path becomes the candidate transit corridor.

### 6. Station placement: closed neighborhoods (metric balls) + greedy independent set

For each vertex on the spine, its **closed neighborhood within radius `D_MAX`**
(a metric ball `B(v, D_MAX)` under the *physical*-distance graph, computed via
SSSP again) is used to sum nearby population — this is each candidate
station's "catchment mass":

```
mass(v) = Σ_{u ∈ B(v, D_MAX)} p(u)
```

Candidates are then sorted by mass and greedily selected into the final
station set subject to a **minimum pairwise separation constraint**
`d(v_i, v_j) ≥ D_MIN` — a greedy approximation to a maximum-weight
independent set on the "too close" conflict graph over candidates.

### 7. Validation against ground truth

Predicted stations are matched to real, known transit stops by nearest
Haversine distance, with a match declared if that distance is under a
threshold radius. This gives a simple **matching-based accuracy** metric
across the 34 known ground-truth stations in this study area.

The comparison script (`test.py`) runs all **4 scoring functions × 4
percentile thresholds = 16 configurations** through this full pipeline and
reports which combination best recovers the real-world station locations.

## Example results

![Eigenvector centrality route](assets/eigen.jpg)
*Spine extracted using EVC-based edge scores — hub-driven sparsification
produces a more direct, sparse corridor between Dharwad and Hubballi.*

![Edge betweenness centrality route](assets/ebc.jpg)
*Spine extracted using EBC-based edge scores — bottleneck-driven
sparsification retains a denser, more branching structure.*

From a sample run (see `results/example_comparison_results.txt` for the full report):

| Config | \|E_skel\| | Stations | GT matched | Match % | Time (s) |
|---|---|---|---|---|---|
| adj_ebc_top25pct | 20,298 | 71 | 22/34 | **64.7%** | 65.2 |
| adj_ebc_top20pct | 15,806 | 72 | 20/34 | 58.8% | 61.6 |
| pure_evc_top20pct | 8,618 | 28 | 20/34 | 58.8% | 28.5 |
| pure_ebc_top10pct | 8,766 | 48 | 0/34 | 0.0% | 29.9 |

Population-adjusted EBC (bottleneck centrality weighted by local population)
at the 25%-quantile threshold gave the best match rate against ground truth
in this run, though at greater computational cost than pure EVC. Unadjusted
EBC consistently failed to recover real station locations in this dataset —
see the full report for per-station breakdowns and timing across all 16
configurations.

## Project structure

```
.
├── test.py                          # main comparison script (all 16 configs)
├── results/
│   └── example_comparison_results.txt   # sample output from a full run
├── assets/                          # images used in this README
└── data/                            # ⚠️ not included — see below
```

## Data requirements

This repo does **not** include the input data. To run `test.py`, create a
`data/` folder alongside `test.py` containing:

| File | Format | Description |
|---|---|---|
| `station.txt` | CSV: `name,lat,lon` | Ground-truth transit station locations |
| `dharwad_nodes.txt` | whitespace-separated: `node_id lon lat` | Vertex coordinates, `V` |
| `dharwad_node_population.csv` | CSV: `node_id,population_count` | Vertex weight function `p(v)` |
| `dharwad_edges_weighted.txt` | whitespace-separated: `src dst length` | Edge list with weight `w(e)`, `E` |
| `dharwad_full_ebc.csv` | CSV with `src,dst,ebc_final` | Precomputed EBC scores per edge |

## Setup

This project requires an NVIDIA GPU and RAPIDS (`cudf`, `cugraph`), since
centrality and shortest-path computations run on GPU.

```bash
pip install -r requirements.txt
```

RAPIDS libraries (`cudf`, `cugraph`) are typically easiest to install via
conda/mamba with a CUDA-matched build — see the
[RAPIDS install guide](https://docs.rapids.ai/install) for the right command
for your CUDA version. `pip install` for these two packages may not work on
all systems.

## Running

```bash
python test.py
```

Outputs:
- `results/comparison_results.txt` — full report across all 16 configs
- `intermediates/*.parquet`, `*.json` — intermediate graph artifacts per run
  (skeleton edge list, cost-weighted edges, SSSP trees, spine node sequence,
  station table)
- `maps/*.html` — interactive Kepler.gl maps, one per configuration

## Key parameters (top of `test.py`)

| Param | Value | Graph-theoretic meaning |
|---|---|---|
| `D_MAX_M` | 1500 m | Radius of the closed neighborhood (metric ball) used for station catchment mass |
| `D_MIN_M` | 500 m | Minimum pairwise distance constraint in the greedy station selection |
| `MATCH_RADIUS_M` | 250 m | Distance threshold for ground-truth vertex matching |
| `PERCENTILES` | [10, 15, 20, 25] | Quantile cutoff for the top-scoring edge induced subgraph |

## License

MIT — see `LICENSE`.
