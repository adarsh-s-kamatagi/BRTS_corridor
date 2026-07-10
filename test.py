# =============================================================================
# COMPARISON SCRIPT: EBC vs EVC  ×  Pure vs Adjusted  ×  Top {10,15,20,25}%
#
# 4 methods × 4 percentiles = 16 configurations.
# Each configuration runs the FULL pipeline in order:
#   §3  Centrality scores  →  ebc_merged.parquet
#   §4  Skeleton + LCC     →  trunk_gdf.parquet
#   §5  Routing cost       →  trunk_with_cost.parquet + edges_bidir.parquet
#   §6  Poles (double-sweep SSSP on cost graph)  →  poles.json + sssp2.parquet
#   §7  Spine trace        →  spine_nodes.json
#   §9  Station placement  →  stations.parquet
#       (Generates KeplerGL maps with Ground Truth overlay)
#
# Accuracy:
#   Ground truth from station.txt (name, lat, lon).
#   A predicted station matches if any GT station is within MATCH_RADIUS_M
#   (Haversine).  Reports Precision / Recall / F1.
#
# Output:
#   results/comparison_results.txt
#   maps/*.html
# =============================================================================

import os, json, time, traceback, math
import numpy as np
import pandas as pd
import cudf, cugraph
from keplergl import KeplerGl

os.makedirs('results',       exist_ok=True)
os.makedirs('intermediates', exist_ok=True)
os.makedirs('maps',          exist_ok=True)

EPSILON        = 1e-9
D_MAX_M        = 1500.0   # catchment radius for station mass
D_MIN_M        = 500.0    # minimum separation between stations
MATCH_RADIUS_M = 250.0    # GT match radius (Haversine, metres)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi/2)**2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2)
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

def station_accuracy(predicted, ground_truth, radius=MATCH_RADIUS_M):
    matched_gt   = []
    unmatched_gt = []

    for gi, g in enumerate(ground_truth):
        best_dist = float('inf')
        for p in predicted:
            d = haversine(p['lat'], p['lon'], g['lat'], g['lon'])
            if d < best_dist:
                best_dist = d
        if best_dist <= radius:
            matched_gt.append((g['name'], gi, round(best_dist, 1)))
        else:
            unmatched_gt.append((g['name'], round(best_dist, 1)))

    matches     = len(matched_gt)
    match_rate  = matches / len(ground_truth) if ground_truth else 0.0
    return matches, match_rate, matched_gt, unmatched_gt

# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────
GT_FILE      = 'data/station.txt'
ground_truth = []
with open(GT_FILE) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(',')
        ground_truth.append({
            'name': parts[0],
            'lat' : float(parts[1]),
            'lon' : float(parts[2]),
        })
print(f"Ground truth stations : {len(ground_truth)}")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD STATIC INPUTS  (shared, loaded once)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading static inputs ...")

nodes_pd     = pd.read_csv('data/dharwad_nodes.txt',
                           sep=r'\s+', names=['node_id','lon','lat'], engine='python')
nodes_lookup = nodes_pd.set_index('node_id')

pop_gdf  = cudf.read_csv('data/dharwad_node_population.csv')
pop_dict = dict(zip(pop_gdf['node_id'].to_pandas(),
                    pop_gdf['population_count'].to_pandas()))

edges_pd = pd.read_csv('data/dharwad_edges_weighted.txt',
                       sep=r'\s+', names=['src','dst','length'], engine='python')

# Create bidirectional table to guarantee undirected symmetry in the dataframe
edges_rev   = edges_pd.rename(columns={'src':'dst','dst':'src'})[['src','dst','length']]
edges_bidir = (pd.concat([edges_pd, edges_rev], ignore_index=True)
               .drop_duplicates(subset=['src','dst'], keep='first'))

ebc_raw_cudf = cudf.read_csv('data/dharwad_full_ebc.csv')

print(f"  nodes={len(nodes_pd):,}  "
      f"directed edges={len(edges_pd):,}  "
      f"bidir edges={len(edges_bidir):,}")

# ─────────────────────────────────────────────────────────────────────────────
# ONE-TIME: compute EVC on GPU  (reused by pure_evc + adj_evc variants)
# ─────────────────────────────────────────────────────────────────────────────
print("\n§3-EVC  Computing Eigenvector Centrality (GPU) ...")
t_evc_start = time.perf_counter()

# Explicitly undirected
G_full = cugraph.Graph(directed=False)
G_full.from_cudf_edgelist(
    cudf.from_pandas(edges_bidir), source='src', destination='dst')
evc_result = cugraph.eigenvector_centrality(G_full, max_iter=200, tol=1e-6)
evc_cudf   = evc_result.rename(columns={'vertex': 'node_id'})

t_evc_compute = time.perf_counter() - t_evc_start
print(f"  EVC compute time : {t_evc_compute:.3f} s")

# Map symmetric EVC to all bidirectional edges
evc_edges_cudf = (cudf.from_pandas(edges_bidir)
    .merge(evc_cudf, left_on='src', right_on='node_id', how='left')
    .rename(columns={'eigenvector_centrality': 'evc_src'})
    .drop(columns=['node_id'])
    .merge(evc_cudf, left_on='dst', right_on='node_id', how='left')
    .rename(columns={'eigenvector_centrality': 'evc_dst'})
    .drop(columns=['node_id']))
evc_edges_cudf['evc_src']   = evc_edges_cudf['evc_src'].fillna(0.0)
evc_edges_cudf['evc_dst']   = evc_edges_cudf['evc_dst'].fillna(0.0)
evc_edges_cudf['evc_score'] = (evc_edges_cudf['evc_src'] + evc_edges_cudf['evc_dst']) / 2.0

# ─────────────────────────────────────────────────────────────────────────────
# EBC: Symmetrize the raw pre-computed EBC scores
# ─────────────────────────────────────────────────────────────────────────────
t_ebc_start = time.perf_counter()

ebc_sym1 = ebc_raw_cudf[['src', 'dst', 'ebc_final']]
ebc_sym2 = ebc_raw_cudf.rename(columns={'src':'dst', 'dst':'src'})[['src', 'dst', 'ebc_final']]
# Group by src/dst and mean to ensure undirected identical edge weights
ebc_edges_cudf = cudf.concat([ebc_sym1, ebc_sym2]).groupby(['src', 'dst'], as_index=False).mean()

t_ebc_load = time.perf_counter() - t_ebc_start
print(f"  EBC load & symmetrize time : {t_ebc_load:.6f} s")

# ─────────────────────────────────────────────────────────────────────────────
# ATTACH POPULATION  (adj_* variants)
# ─────────────────────────────────────────────────────────────────────────────
def attach_pop(df_cudf):
    df = (df_cudf
          .merge(pop_gdf[['node_id','population_count']],
                 left_on='src', right_on='node_id', how='left')
          .rename(columns={'population_count': 'pop_s'})
          .drop(columns=['node_id'])
          .merge(pop_gdf[['node_id','population_count']],
                 left_on='dst', right_on='node_id', how='left')
          .rename(columns={'population_count': 'pop_d'})
          .drop(columns=['node_id']))
    df['pop_s'] = df['pop_s'].fillna(0.0)
    df['pop_d'] = df['pop_d'].fillna(0.0)
    return df

evc_pop = attach_pop(evc_edges_cudf)
evc_pop['adj_evc'] = evc_pop['evc_score'] * ((evc_pop['pop_s'] + evc_pop['pop_d']) / 2.0)

ebc_pop = attach_pop(ebc_edges_cudf)
ebc_pop['adj_ebc'] = ebc_pop['ebc_final'] * ((ebc_pop['pop_s'] + ebc_pop['pop_d']) / 2.0)

# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE  §4 → §9
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(label, score_col, edge_df_cudf, percentile_top_pct):
    q   = 1.0 - (percentile_top_pct / 100.0)
    res = {'label': label, 'score_col': score_col,
           'top_pct': percentile_top_pct, 'errors': []}
    timings = {}
    ops     = {}

    print(f"\n  [{label}]  score={score_col}  top={percentile_top_pct}%")

    # ── §4  Skeleton + LCC ────────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()

        threshold = float(edge_df_cudf[score_col].quantile(q))
        trunk     = edge_df_cudf[edge_df_cudf[score_col] >= threshold
                                 ].reset_index(drop=True)

        # Explicitly undirected skeleton
        G_skel = cugraph.Graph(directed=False)
        G_skel.from_cudf_edgelist(trunk, source='src', destination='dst')
        comps        = cugraph.connected_components(G_skel)
        label_sizes  = comps.groupby('labels')['vertex'].count()
        main_lbl     = int(label_sizes.nlargest(1).index[0])
        lcc_size     = int(label_sizes.nlargest(1).values[0])
        n_comps      = int(len(label_sizes))

        valid_v  = comps[comps['labels'] == main_lbl]['vertex']
        trunk    = trunk[trunk['src'].isin(valid_v) & trunk['dst'].isin(valid_v)
                         ].reset_index(drop=True)

        trunk.to_pandas().to_parquet('intermediates/trunk_gdf.parquet', index=False)

        timings['s4_lcc']     = time.perf_counter() - t0
        ops['s4_lcc']         = len(edge_df_cudf) + len(trunk)
        res['threshold']      = threshold
        res['skeleton_edges'] = int(len(trunk))
        res['n_components']   = n_comps
        res['lcc_vertices']   = lcc_size
        print(f"    §4  threshold={threshold:.6f}  skel={len(trunk):,}  "
              f"lcc_v={lcc_size:,}  t={timings['s4_lcc']:.2f}s")
    except Exception:
        res['errors'].append(f"§4:\n{traceback.format_exc()}")
        res['timings'] = timings
        res['ops'] = ops
        return res

    # ── §5  Routing cost ──────────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()

        trunk_cudf = cudf.from_pandas(
            pd.read_parquet('intermediates/trunk_gdf.parquet'))
        bidir_cudf = cudf.from_pandas(edges_bidir)

        if 'length' in trunk_cudf.columns:
            trunk_cudf = trunk_cudf.drop(columns=['length'])
        trunk_cudf  = trunk_cudf.merge(
            bidir_cudf[['src','dst','length']], on=['src','dst'], how='left')
        median_len            = float(trunk_cudf['length'].median())
        trunk_cudf['length']  = trunk_cudf['length'].fillna(median_len)
        trunk_cudf['cost']    = trunk_cudf['length'] / (trunk_cudf[score_col] + EPSILON)

        trunk_cudf.to_pandas().to_parquet(
            'intermediates/trunk_with_cost.parquet', index=False)
        edges_bidir.to_parquet('intermediates/edges_bidir.parquet', index=False)

        timings['s5_cost'] = time.perf_counter() - t0
        ops['s5_cost']     = len(trunk_cudf)
        res['cost_min'] = float(trunk_cudf['cost'].min())
        res['cost_max'] = float(trunk_cudf['cost'].max())
        print(f"    §5  cost=[{res['cost_min']:.4f},{res['cost_max']:.2f}]  "
              f"t={timings['s5_cost']:.2f}s")
    except Exception:
        res['errors'].append(f"§5:\n{traceback.format_exc()}")
        res['timings'] = timings
        res['ops'] = ops
        return res

    # ── §6  Poles — double-sweep SSSP on COST graph ───────────────────────────
    try:
        t0 = time.perf_counter()

        trunk_cost = cudf.from_pandas(
            pd.read_parquet('intermediates/trunk_with_cost.parquet'))

        # Explicitly undirected routing
        G_routing = cugraph.Graph(directed=False)
        G_routing.from_cudf_edgelist(
            trunk_cost, source='src', destination='dst', edge_attr='cost')

        deg_df = G_routing.degrees().to_pandas()
        seed   = int(deg_df.sort_values('out_degree', ascending=False).iloc[0]['vertex'])

        sssp1 = cugraph.sssp(G_routing, seed).to_pandas()
        sssp1 = sssp1[sssp1['distance'] < 1e18].set_index('vertex')
        pA    = int(sssp1['distance'].idxmax())

        sssp2_df = cugraph.sssp(G_routing, pA).to_pandas()
        sssp2    = sssp2_df[sssp2_df['distance'] < 1e18].set_index('vertex')
        pB       = int(sssp2['distance'].idxmax())
        d_pA_pB  = float(sssp2.loc[pB, 'distance'])

        latA = float(nodes_lookup.loc[pA, 'lat'])
        lonA = float(nodes_lookup.loc[pA, 'lon'])
        latB = float(nodes_lookup.loc[pB, 'lat'])
        lonB = float(nodes_lookup.loc[pB, 'lon'])
        phys_dist = haversine(latA, lonA, latB, lonB)

        poles = {
            "seed"     : seed,
            "lat_seed" : float(nodes_lookup.loc[seed,'lat']),
            "lon_seed" : float(nodes_lookup.loc[seed,'lon']),
            "pA": pA, "latA": latA, "lonA": lonA,
            "pB": pB, "latB": latB, "lonB": lonB,
            "d_seed_pA": float(sssp1.loc[pA,'distance']),
            "d_pA_pB"  : d_pA_pB,
        }
        with open('intermediates/poles.json', 'w') as f:
            json.dump(poles, f, indent=2)
        sssp2.reset_index().to_parquet('intermediates/sssp2.parquet', index=False)

        timings['s6_poles']       = time.perf_counter() - t0
        ops['s6_poles']           = 2 * len(trunk_cost)
        res['pA']                 = pA
        res['pB']                 = pB
        res['geodiameter_cost']   = d_pA_pB
        res['geodiameter_phys_m'] = phys_dist
        print(f"    §6  pA={pA} pB={pB}  "
              f"phys={phys_dist/1000:.2f}km  t={timings['s6_poles']:.2f}s")
    except Exception:
        res['errors'].append(f"§6:\n{traceback.format_exc()}")
        res['timings'] = timings
        res['ops'] = ops
        return res

    # ── §7  Spine — predecessor walk pB → pA ─────────────────────────────────
    try:
        t0 = time.perf_counter()

        sssp2 = pd.read_parquet('intermediates/sssp2.parquet').set_index('vertex')
        with open('intermediates/poles.json') as f:
            poles = json.load(f)
        pA, pB = poles['pA'], poles['pB']

        spine_nodes = []
        curr        = pB
        complete    = False
        for _ in range(500_000):
            if curr not in sssp2.index:
                break
            pred = int(sssp2.loc[curr, 'predecessor'])
            if pred == -1:
                break
            spine_nodes.append(curr)
            curr = pred
            if curr == pA:
                spine_nodes.append(pA)
                complete = True
                break

        if not complete:
            res['errors'].append(
                f"§7: Predecessor trace did not reach pA. Last node={curr}")
            res['timings'] = timings
            res['ops']     = ops
            return res

        trunk_pd = (pd.read_parquet('intermediates/trunk_with_cost.parquet')
                    .sort_values(['src','dst','length'])
                    .drop_duplicates(subset=['src','dst'], keep='first')
                    .set_index(['src','dst'])
                    .sort_index())

        spine_pairs  = list(zip(spine_nodes[:-1], spine_nodes[1:]))
        spine_length = 0.0
        missing      = 0
        for u, v in spine_pairs:
            u, v = int(u), int(v)
            if (u, v) in trunk_pd.index:
                spine_length += float(trunk_pd.at[(u, v), 'length'])
            elif (v, u) in trunk_pd.index:
                spine_length += float(trunk_pd.at[(v, u), 'length'])
            else:
                missing += 1

        with open('intermediates/spine_nodes.json', 'w') as f:
            json.dump({
                "spine_nodes"     : spine_nodes,
                "total_spine_cost": float(sssp2.loc[pB, 'distance']),
                "spine_length_m"  : spine_length,
            }, f)

        timings['s7_spine']        = time.perf_counter() - t0
        ops['s7_spine']            = len(spine_nodes)
        res['spine_nodes']         = len(spine_nodes)
        res['spine_length_m']      = spine_length
        res['spine_missing_edges'] = missing
        print(f"    §7  nodes={len(spine_nodes)}  "
              f"len={spine_length/1000:.2f}km  missing={missing}  "
              f"t={timings['s7_spine']:.2f}s")
    except Exception:
        res['errors'].append(f"§7:\n{traceback.format_exc()}")
        res['timings'] = timings
        res['ops'] = ops
        return res

    # ── §9  Station placement ─────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()

        with open('intermediates/spine_nodes.json') as f:
            spine_nodes = json.load(f)['spine_nodes']

        edges_bidir_cudf = cudf.from_pandas(
            pd.read_parquet('intermediates/edges_bidir.parquet'))
        
        # Explicitly undirected walking graph
        G_walk = cugraph.Graph(directed=False)
        G_walk.from_cudf_edgelist(
            edges_bidir_cudf, source='src', destination='dst', edge_attr='length')

        station_candidates = []
        for idx, node in enumerate(spine_nodes):
            if node not in nodes_lookup.index:
                continue
            sssp_walk = cugraph.sssp(G_walk, node).to_pandas()
            reachable = sssp_walk[sssp_walk['distance'] <= D_MAX_M]['vertex'].tolist()
            mass      = sum(pop_dict.get(int(v), 0.0) for v in reachable)
            station_candidates.append({
                'node_id'  : node,
                'mass'     : mass,
                'lat'      : float(nodes_lookup.loc[node, 'lat']),
                'lon'      : float(nodes_lookup.loc[node, 'lon']),
                'spine_pos': idx,
            })

        candidates_df = (pd.DataFrame(station_candidates)
                         .sort_values('mass', ascending=False)
                         .reset_index(drop=True))

        final_stations = []
        for _, row in candidates_df.iterrows():
            if all(haversine(row['lat'], row['lon'],
                             st['lat'], st['lon']) >= D_MIN_M
                   for st in final_stations):
                final_stations.append(row.to_dict())

        stations_df = (pd.DataFrame(final_stations)
                       .sort_values('spine_pos')
                       .reset_index(drop=True))
        stations_df['station_no'] = range(1, len(stations_df)+1)
        stations_df.to_parquet('intermediates/stations.parquet', index=False)
        
        # ── Map Generation: Spine + Predicted + Ground Truth ────────────────
        spine_pairs = list(zip(spine_nodes[:-1], spine_nodes[1:]))
        spine_edges = []
        for u, v in spine_pairs:
            if u in nodes_lookup.index and v in nodes_lookup.index:
                spine_edges.append({
                    'lat0': float(nodes_lookup.loc[u, 'lat']),
                    'lng0': float(nodes_lookup.loc[u, 'lon']),
                    'lat1': float(nodes_lookup.loc[v, 'lat']),
                    'lng1': float(nodes_lookup.loc[v, 'lon']),
                })

        gt_df = pd.DataFrame(ground_truth)

        kepler_config = {
            "version": "v1",
            "config": {
                "visState": {
                    "layers": [
                        {
                            "id": "spine", "type": "line",
                            "config": {
                                "dataId": "Spine", "label": "Spine Route",
                                "columns": {"lat0":"lat0","lng0":"lng0","lat1":"lat1","lng1":"lng1"},
                                "isVisible": True,
                                "visConfig": {"color": [241, 196, 15], "thickness": 5}
                            }
                        },
                        {
                            "id": "predicted", "type": "point",
                            "config": {
                                "dataId": "Predicted", "label": "Predicted Stations",
                                "columns": {"lat": "lat", "lng": "lon"},
                                "isVisible": True,
                                "visConfig": {"radius": 20, "color": [231, 76, 60]}
                            }
                        },
                        {
                            "id": "ground_truth", "type": "point",
                            "config": {
                                "dataId": "GroundTruth", "label": "Ground Truth Stations",
                                "columns": {"lat": "lat", "lng": "lon"},
                                "isVisible": True,
                                "visConfig": {"radius": 20, "color": [46, 204, 113]}
                            }
                        }
                    ]
                }
            }
        }

        m = KeplerGl(height=800, config=kepler_config)
        m.add_data(data=pd.DataFrame(spine_edges), name='Spine')
        m.add_data(data=stations_df[['lat','lon']], name='Predicted')
        if not gt_df.empty:
            m.add_data(data=gt_df[['lat','lon']], name='GroundTruth')
        m.save_to_html(file_name=f'maps/{label}.html')

        timings['s9_stations'] = time.perf_counter() - t0
        ops['s9_stations']     = len(spine_nodes) * len(edges_bidir)

        predicted = stations_df[['lat','lon']].to_dict('records')
        res['n_stations']      = len(predicted)
        res['total_catchment'] = float(stations_df['mass'].sum())
        res['avg_catchment']   = (float(stations_df['mass'].mean())
                                  if len(stations_df) else 0.0)

        matches, match_rate, matched_gt, unmatched_gt = station_accuracy(
            predicted, ground_truth)
        res['matches']      = matches
        res['match_rate']   = match_rate
        res['matched_gt']   = matched_gt    
        res['unmatched_gt'] = unmatched_gt 
        print(f"    §9  stations={len(predicted)}  "
              f"GT matched={matches}/{len(ground_truth)}  "
              f"({match_rate*100:.1f}%)  "
              f"t={timings['s9_stations']:.2f}s")
    except Exception:
        res['errors'].append(f"§9:\n{traceback.format_exc()}")

    res['timings']    = timings
    res['ops']        = ops
    res['total_time'] = sum(timings.values())
    res['total_ops']  = sum(ops.values())
    return res

# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL 16 CONFIGURATIONS
# ─────────────────────────────────────────────────────────────────────────────
PERCENTILES = [10, 15, 20, 25]

METHODS = [
    ('pure_ebc', 'ebc_final', ebc_edges_cudf),
    ('pure_evc', 'evc_score', evc_edges_cudf),
    ('adj_ebc',  'adj_ebc',   ebc_pop),
    ('adj_evc',  'adj_evc',   evc_pop),
]

all_results = []

for pct in PERCENTILES:
    for method_label, score_col, edge_df in METHODS:
        cfg_label = f"{method_label}_top{pct}pct"
        print(f"\n{'='*60}")
        print(f"  CONFIG: {cfg_label}")
        print(f"{'='*60}")
        try:
            result = run_pipeline(cfg_label, score_col, edge_df, pct)
        except Exception:
            result = {
                'label': cfg_label, 'score_col': score_col,
                'top_pct': pct,
                'errors': [f"outer:\n{traceback.format_exc()}"],
                'timings': {}, 'ops': {}, 'total_time': 0.0, 'total_ops': 0,
            }
        all_results.append(result)
        if result['errors']:
            print(f"  DONE  ERROR")
        else:
            print(f"  DONE  stations={result.get('n_stations','?')}  "
                  f"f1={result.get('f1',0):.3f}  "
                  f"time={result.get('total_time',0):.1f}s")

# ─────────────────────────────────────────────────────────────────────────────
# WRITE REPORT
# ─────────────────────────────────────────────────────────────────────────────
SEP  = '=' * 85
SEP2 = '-' * 85

lines = [
    SEP,
    "  BRT SPINE OPTIMISATION  -  EBC vs EVC COMPARISON REPORT",
    f"  Ground-truth stations : {len(ground_truth)}  ({GT_FILE})",
    f"  Station match radius  : {MATCH_RADIUS_M} m  (Haversine)",
    f"  Catchment radius      : {D_MAX_M} m",
    f"  Min station separation: {D_MIN_M} m",
    f"  Percentiles tested    : top {PERCENTILES}%",
    SEP, "",
    "ONE-TIME SETUP TIMINGS",
    SEP2,
    f"  EVC eigenvector_centrality (GPU, 200 iter)  : {t_evc_compute:.3f} s",
    f"  EBC load from CSV (pre-computed)            : {t_ebc_load:.6f} s",
    "  NOTE: EBC requires O(n*m) offline computation not counted in pipeline",
    "        timings below. Include that cost for a fair total comparison.",
    "",
    "DETAILED RESULTS",
    SEP2,
]

for r in all_results:
    lines.append("")
    lines.append(f"  CONFIG : {r['label']}")
    lines.append(f"  Score column : {r['score_col']}   "
                 f"Top : {r['top_pct']}%   "
                 f"Threshold >= {r.get('threshold', 'N/A')}")

    if r['errors']:
        lines.append("  *** ERRORS ***")
        for e in r['errors']:
            for ln in e.split('\n'):
                lines.append(f"    {ln}")
        lines.append(SEP2)
        continue

    t = r.get('timings', {})
    o = r.get('ops', {})
    lines += [
        f"  Graph topology",
        f"    Skeleton edges       : {r.get('skeleton_edges',0):,}",
        f"    Connected components : {r.get('n_components',0)}",
        f"    LCC vertex count     : {r.get('lcc_vertices',0):,}",
        f"    Cost range           : [{r.get('cost_min',0):.4f}, {r.get('cost_max',0):.2f}]",
        f"    Geodiameter (cost)   : {r.get('geodiameter_cost',0):.4f}",
        f"    Geodiameter (phys)   : {r.get('geodiameter_phys_m',0)/1000:.3f} km",
        f"    Spine nodes          : {r.get('spine_nodes',0)}",
        f"    Spine road length    : {(r.get('spine_length_m') or 0)/1000:.3f} km",
        f"    Missing spine edges  : {r.get('spine_missing_edges',0)}",
        f"  Station placement",
        f"    Stations placed      : {r.get('n_stations',0)}",
        f"    Total catchment pop  : {r.get('total_catchment',0):,.0f}",
        f"    Avg catchment/stn    : {r.get('avg_catchment',0):,.0f}",
        f"  Accuracy  (match radius={MATCH_RADIUS_M}m)",
        f"    GT stations matched  : {r.get('matches',0)} / {len(ground_truth)}"
        f"  ({r.get('match_rate',0)*100:.1f}%)",
        f"    Predicted stations   : {r.get('n_stations',0)}",
        f"  Matched GT stations (name  :  dist to nearest predicted)",
    ] + [
        f"    [HIT]  {name}  ({dist}m)"
        for name, _, dist in r.get('matched_gt', [])
    ] + [
        f"  Unmatched GT stations (nearest predicted was too far)",
    ] + [
        f"    [MISS] {name}  (nearest={dist}m)"
        for name, dist in r.get('unmatched_gt', [])
    ] + [
        f"  Stage timings (s)                     |  Est. Operations Proxy",
        f"    §4 Skeleton+LCC      : {t.get('s4_lcc',0):.3f}      |  {o.get('s4_lcc',0):,}",
        f"    §5 Routing cost      : {t.get('s5_cost',0):.3f}      |  {o.get('s5_cost',0):,}",
        f"    §6 Poles (2x SSSP)   : {t.get('s6_poles',0):.3f}      |  {o.get('s6_poles',0):,}",
        f"    §7 Spine trace       : {t.get('s7_spine',0):.3f}      |  {o.get('s7_spine',0):,}",
        f"    §9 Stations (SSSP×n) : {t.get('s9_stations',0):.3f}      |  {o.get('s9_stations',0):,}",
        f"    TOTAL                : {r.get('total_time',0):.3f}      |  {r.get('total_ops',0):,}",
        SEP2,
    ]

lines += ["", "SUMMARY TABLE", SEP2]
hdr = (f"{'Config':<24} {'Skel':>7} {'Spine':>6} {'Stns':>5} "
       f"{'Match':>5} {'Match%':>7} {'Time(s)':>8} {'Ops':>13}")
lines.append(hdr)
lines.append('-' * len(hdr))
for r in all_results:
    if r['errors']:
        lines.append(f"{r['label']:<24}  ERROR")
        continue
    lines.append(
        f"{r['label']:<24} "
        f"{r.get('skeleton_edges',0):>7,} "
        f"{r.get('spine_nodes',0):>6} "
        f"{r.get('n_stations',0):>5} "
        f"{r.get('matches',0):>5} "
        f"{r.get('match_rate',0)*100:>6.1f}% "
        f"{r.get('total_time',0):>8.2f} "
        f"{r.get('total_ops',0):>13,}"
    )

lines += ["", "METHOD AVERAGES  (across all percentiles)", SEP2]
for m_label in ['pure_ebc', 'pure_evc', 'adj_ebc', 'adj_evc']:
    sub = [r for r in all_results
           if r['label'].startswith(m_label) and not r['errors'] and 'matches' in r]
    if not sub:
        lines.append(f"  {m_label:<12}  no valid results")
        continue
    lines.append(
        f"  {m_label:<12}  "
        f"avg_matches={np.mean([r['matches'] for r in sub]):.1f}/{len(ground_truth)}  "
        f"avg_match%={np.mean([r['match_rate'] for r in sub])*100:.1f}%  "
        f"avg_stns={np.mean([r['n_stations'] for r in sub]):.1f}  "
        f"avg_time={np.mean([r['total_time'] for r in sub]):.2f}s  "
        f"avg_ops={np.mean([r['total_ops'] for r in sub]):,.0f}"
    )

valid = [r for r in all_results if not r['errors'] and 'matches' in r]
if valid:
    best_match = max(valid, key=lambda r: r['matches'])
    best_spd   = min(valid, key=lambda r: r['total_time'])
    best_ops   = min(valid, key=lambda r: r['total_ops'])
    lines += [
        "", "BEST CONFIGURATIONS", SEP2,
        f"  Most GT matches : {best_match['label']:<28}  "
        f"{best_match['matches']}/{len(ground_truth)} matched  "
        f"({best_match['match_rate']*100:.1f}%)",
        f"  Fastest Time    : {best_spd['label']:<28}  "
        f"Time={best_spd['total_time']:.2f}s",
        f"  Least Operations: {best_ops['label']:<28}  "
        f"Ops={best_ops['total_ops']:,}",
    ]

lines += ["", SEP, "END OF REPORT", SEP]

report   = '\n'.join(lines)
out_path = 'results/comparison_results.txt'
with open(out_path, 'w') as f:
    f.write(report)

print(f"\n{'='*60}")
print(f"Report saved to: {out_path}")
print(f"{'='*60}")
print(report)