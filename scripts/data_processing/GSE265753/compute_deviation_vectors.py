from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.decomposition import PCA
import decoupler as dc


def get_counts(adata: ad.AnnData):
    return adata.layers['counts'] if 'counts' in adata.layers else adata.X


def sum_rows(X):
    if sp.issparse(X):
        return np.asarray(X.sum(axis=0)).ravel()
    return np.asarray(X.sum(axis=0)).ravel()


def logcpm(count_vec, target_sum=1e6):
    lib = float(count_vec.sum())
    if lib <= 0:
        return np.zeros_like(count_vec, dtype=np.float32), 0.0
    return np.log1p(count_vec / lib * target_sum).astype(np.float32), lib


def aggregate_pseudobulk(adata: ad.AnnData, group_cols, celltype_col, keep_types, min_cells, target_sum: float):
    X = get_counts(adata)
    obs = adata.obs.copy()

    rows = []
    count_mats = []
    expr_mats = []

    for keys, idx in obs.groupby(group_cols, observed=True).indices.items():
        if not isinstance(keys, tuple):
            keys = (keys,)
        sub = obs.iloc[idx]
        cell_type = str(sub[celltype_col].iloc[0])
        if cell_type not in keep_types:
            continue
        if len(idx) < min_cells:
            continue

        counts_vec = sum_rows(X[idx])
        expr_vec, lib_size = logcpm(counts_vec, target_sum=target_sum)

        row = {col: val for col, val in zip(group_cols, keys)}
        row['cell_type'] = cell_type
        row['n_cells'] = int(len(idx))
        row['lib_size'] = float(lib_size)
        rows.append(row)
        count_mats.append(counts_vec.astype(np.float32))
        expr_mats.append(expr_vec.astype(np.float32))

    if len(rows) == 0:
        raise ValueError(f'No pseudobulk groups passed min_cells={min_cells} for group_cols={group_cols}')

    pb = ad.AnnData(
        X=np.vstack(expr_mats).astype(np.float32),
        obs=pd.DataFrame(rows),
        var=adata.var.copy(),
    )
    pb.layers['counts'] = np.vstack(count_mats).astype(np.float32)
    return pb


def rank_signed_from_delta(delta_vec, match_mask):
    out = np.zeros_like(delta_vec, dtype=np.float32)
    delta_match = delta_vec[match_mask]
    if len(delta_match) > 1:
        r = rankdata(delta_match, method='average')
        r = 2 * (r - 1) / (len(delta_match) - 1) - 1
        out[match_mask] = r.astype(np.float32)
    return out


def compute_activity_matrix_from_net(adata_pb: ad.AnnData, net: pd.DataFrame, *, source: str, target: str, weight: str, method: str) -> pd.DataFrame:
    common_targets = np.intersect1d(adata_pb.var_names, net[target].unique())
    if len(common_targets) == 0:
        raise ValueError(f'No overlapping targets found for network with {net[source].nunique()} sources')
    work = adata_pb[:, common_targets].copy()
    if method == 'mlm':
        dc.run_mlm(work, net, source=source, target=target, weight=weight, use_raw=False, verbose=False)
    elif method == 'ulm':
        dc.run_ulm(work, net, source=source, target=target, weight=weight, use_raw=False, verbose=False)
    else:
        raise KeyError(method)
    acts = dc.get_acts(work, obsm_key=f'{method}_estimate')
    return pd.DataFrame(acts.X, index=acts.obs_names, columns=acts.var_names)


def read_gmt_as_decoupler_net(gmt_path: Path, min_size: int = 10, max_size: int = 5000, prefix: str = 'HALLMARK__') -> pd.DataFrame:
    rows = []
    with open(gmt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            term = str(parts[0]).strip()
            genes = [g.strip() for g in parts[2:] if str(g).strip()]
            genes = list(dict.fromkeys(genes))
            if not (min_size <= len(genes) <= max_size):
                continue
            for g in genes:
                rows.append({'source': f'{prefix}{term}', 'target': g, 'weight': 1.0})
    if len(rows) == 0:
        raise ValueError(f'No usable gene sets parsed from {gmt_path}')
    return pd.DataFrame(rows)


def compute_combined_pathway_activities(healthy_pb: ad.AnnData, query_pb: ad.AnnData, progeny_path: Path, hallmark_gmt: Path | None):
    nets = []
    meta: Dict[str, List[str]] = {}

    progeny_net = pd.read_csv(progeny_path).copy()
    progeny_net['source'] = progeny_net['source'].astype(str).map(lambda x: f'PROGENY__{x}')
    nets.append(('mlm', progeny_net))
    meta['progeny_names'] = sorted(progeny_net['source'].astype(str).unique().tolist())

    if hallmark_gmt is not None and hallmark_gmt.exists():
        hallmark_net = read_gmt_as_decoupler_net(hallmark_gmt, prefix='HALLMARK__')
        nets.append(('ulm', hallmark_net))
        meta['hallmark_names'] = sorted(hallmark_net['source'].astype(str).unique().tolist())
    else:
        meta['hallmark_names'] = []

    mats_h, mats_q = [], []
    for method, net in nets:
        mats_h.append(compute_activity_matrix_from_net(healthy_pb, net, source='source', target='target', weight='weight', method=method))
        mats_q.append(compute_activity_matrix_from_net(query_pb, net, source='source', target='target', weight='weight', method=method))

    healthy_path = pd.concat(mats_h, axis=1)
    query_path = pd.concat(mats_q, axis=1)
    common_paths = healthy_path.columns.intersection(query_path.columns)
    healthy_path = healthy_path[common_paths].copy()
    query_path = query_path[common_paths].copy()
    meta['pathway_names'] = list(map(str, common_paths.tolist()))
    return healthy_path, query_path, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--map-in-dir', type=str, default='data/GSE265753/mapping_input')
    parser.add_argument('--map-out-dir', type=str, default='data/GSE265753/reference_mapping_output')
    parser.add_argument('--out-dir', type=str, default='data/GSE265753/deviation_output')
    parser.add_argument('--progeny-path', type=str, default='data/resources/progeny_human_top500.csv')
    parser.add_argument('--dorothea-path', type=str, default='data/resources/dorothea_human_ABC.csv')
    parser.add_argument('--hallmark-gmt', type=str, default='data/resources/h.all.v2026.1.Hs.symbols.gmt')
    parser.add_argument('--target-sum', type=float, default=1e6)
    parser.add_argument('--min-cells-per-group', type=int, default=20)
    parser.add_argument('--min-expr-fraction', type=float, default=0.05)
    args = parser.parse_args()

    MAP_IN_DIR = Path(args.map_in_dir)
    MAP_OUT_DIR = Path(args.map_out_dir)
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    REF_PATH = MAP_OUT_DIR / 'cima_reference_with_scanvi_latent.h5ad'
    QUERY_COUNTS_PATH = MAP_IN_DIR / 'gse_query_sharedgenes_counts.h5ad'
    QUERY_MAPPED_OBS_PATH = MAP_OUT_DIR / 'gse_query_mapped_obs.parquet'
    PROGENY_PATH = Path(args.progeny_path)
    DOROTHEA_PATH = Path(args.dorothea_path)
    HALLMARK_GMT = Path(args.hallmark_gmt) if str(args.hallmark_gmt).strip() else None

    TARGET_SUM = float(args.target_sum)
    MIN_CELLS_PER_GROUP = int(args.min_cells_per_group)
    MIN_EXPR_FRACTION = float(args.min_expr_fraction)
    CELL_TYPES = ['B', 'CD4T', 'CD8T', 'Myeloid', 'NK']

    HEALTHY_PB_H5AD = OUT_DIR / 'gse265753_cima_healthy_pseudobulk.h5ad'
    QUERY_PB_H5AD = OUT_DIR / 'gse265753_sample_pseudobulk.h5ad'
    DEV_H5AD = OUT_DIR / 'gse265753_disease_state.h5ad'
    IDEAL_H5AD = OUT_DIR / 'gse265753_ideal_state.h5ad'
    OBS_H5AD = OUT_DIR / 'gse265753_observed_state.h5ad'

    SUMMARY_CSV = OUT_DIR / 'gse265753_disease_state_summary.csv'
    IDEAL_SUMMARY_CSV = OUT_DIR / 'gse265753_ideal_state_summary.csv'
    OBS_SUMMARY_CSV = OUT_DIR / 'gse265753_observed_state_summary.csv'
    FEATURE_JSON = OUT_DIR / 'gse265753_feature_metadata.json'
    QC_JSON = OUT_DIR / 'gse265753_qc_summary.json'


    print('=== 1. Load reference and query ===')
    ref = sc.read_h5ad(REF_PATH)
    query = sc.read_h5ad(QUERY_COUNTS_PATH)
    mapped_obs = pd.read_parquet(QUERY_MAPPED_OBS_PATH)

    if not np.array_equal(ref.var_names, query.var_names):
        raise ValueError('Reference and query genes are not aligned.')
    if query.n_obs != len(mapped_obs):
        raise ValueError('Query counts and mapped obs have different number of cells.')
    if not (query.obs_names.is_unique and mapped_obs.index.is_unique):
        raise ValueError('Query obs_names or mapped obs index are not unique.')
    if not query.obs_names.isin(mapped_obs.index).all():
        raise ValueError('Some query cell barcodes are missing from mapped obs parquet.')

    mapped_obs = mapped_obs.loc[query.obs_names].copy()
    needed_cols = [c for c in mapped_obs.columns if c == 'pred_label' or c.startswith('prob_') or c == 'pred_confidence']
    query.obs = query.obs.join(mapped_obs[needed_cols], how='left')

    required_query_cols = ['sample_id', 'patient_id', 'treatment_group', 'timepoint', 'set_group']
    for col in required_query_cols:
        if col not in query.obs.columns:
            raise ValueError(f"Query dataset is missing obs['{col}']")

    query.obs['cell_type_for_pb'] = query.obs['pred_label'].astype(str)
    ref.obs['cell_type_for_pb'] = ref.obs['ref_major'].astype(str)

    keep_mask = query.obs['cell_type_for_pb'].isin(CELL_TYPES).values
    query = query[keep_mask].copy()
    print(f'Query cells kept after core-lineage filtering: {query.n_obs}')
    print('Cell-level timepoint counts:')
    print(query.obs['timepoint'].astype(str).value_counts(dropna=False))

    print('=== 2. CIMA Healthy pseudobulk ===')
    healthy_pb = aggregate_pseudobulk(
        ref,
        group_cols=['batch_scvi', 'cell_type_for_pb'],
        celltype_col='cell_type_for_pb',
        keep_types=CELL_TYPES,
        min_cells=MIN_CELLS_PER_GROUP,
        target_sum=TARGET_SUM,
    )
    healthy_pb.write_h5ad(HEALTHY_PB_H5AD)

    print('=== 3. Query pseudobulk ===')
    group_cols_q = ['sample_id', 'patient_id', 'treatment_group', 'timepoint', 'set_group', 'cell_type_for_pb']
    query_pb = aggregate_pseudobulk(
        query,
        group_cols=group_cols_q,
        celltype_col='cell_type_for_pb',
        keep_types=CELL_TYPES,
        min_cells=MIN_CELLS_PER_GROUP,
        target_sum=TARGET_SUM,
    )
    query_pb.write_h5ad(QUERY_PB_H5AD)

    print('=== 4. Define matching gene mask ===')
    h_counts = np.asarray(healthy_pb.layers['counts'], dtype=np.float32)
    q_counts = np.asarray(query_pb.layers['counts'], dtype=np.float32)
    frac_h = (h_counts > 0).mean(axis=0)
    frac_q = (q_counts > 0).mean(axis=0)
    use_for_matching = (frac_h >= MIN_EXPR_FRACTION) | (frac_q >= MIN_EXPR_FRACTION)

    healthy_pb.var['use_for_matching'] = use_for_matching
    query_pb.var['use_for_matching'] = use_for_matching
    print(f'Genes kept for matching: {use_for_matching.sum()} / {len(use_for_matching)}')

    print('=== 5. Compute CIMA healthy centroids ===')
    healthy_gene_centroid = {}
    for ct in CELL_TYPES:
        idx = (healthy_pb.obs['cell_type'].astype(str) == ct).values
        X_ct = np.asarray(healthy_pb.X[idx], dtype=np.float32)
        if X_ct.shape[0] == 0:
            raise ValueError(f'No healthy pseudobulk found for {ct}')
        healthy_gene_centroid[ct] = X_ct.mean(axis=0).astype(np.float32)

    print('=== 6. Compute pathway and TF activity ===')
    healthy_path, query_path, path_meta = compute_combined_pathway_activities(
        healthy_pb=healthy_pb,
        query_pb=query_pb,
        progeny_path=PROGENY_PATH,
        hallmark_gmt=HALLMARK_GMT,
    )
    common_paths = pd.Index(path_meta['pathway_names'])
    healthy_path['cell_type'] = healthy_pb.obs['cell_type'].values
    healthy_path_centroid = healthy_path.groupby('cell_type', observed=True).mean().loc[CELL_TYPES]
    healthy_path_centroid_dict = {ct: healthy_path_centroid.loc[ct].values.astype(np.float32) for ct in CELL_TYPES}

    tf_net = pd.read_csv(DOROTHEA_PATH)
    healthy_tf = compute_activity_matrix_from_net(healthy_pb, tf_net, source='source', target='target', weight='weight', method='mlm')
    query_tf = compute_activity_matrix_from_net(query_pb, tf_net, source='source', target='target', weight='weight', method='mlm')
    common_tfs = healthy_tf.columns.intersection(query_tf.columns)
    if len(common_tfs) == 0:
        raise ValueError('No overlapping TF activities between healthy and query.')
    healthy_tf = healthy_tf[common_tfs].copy()
    query_tf = query_tf[common_tfs].copy()
    healthy_tf['cell_type'] = healthy_pb.obs['cell_type'].values
    healthy_tf_centroid = healthy_tf.groupby('cell_type', observed=True).mean().loc[CELL_TYPES]
    healthy_tf_centroid_dict = {ct: healthy_tf_centroid.loc[ct].values.astype(np.float32) for ct in CELL_TYPES}

    print('=== 7. Construct disease_state ===')
    dev_rows = []
    delta_list = []
    rank_list = []
    path_list = []
    tf_list = []

    for i in range(query_pb.n_obs):
        row = query_pb.obs.iloc[i]
        ct = str(row['cell_type'])
        timepoint = str(row['timepoint'])

        gene_dev = np.asarray(query_pb.X[i], dtype=np.float32).ravel() - healthy_gene_centroid[ct]
        path_dev = np.asarray(query_path.iloc[i].values, dtype=np.float32).ravel() - healthy_path_centroid_dict[ct]
        tf_dev = np.asarray(query_tf.iloc[i].values, dtype=np.float32).ravel() - healthy_tf_centroid_dict[ct]

        gene_dev_match = gene_dev[use_for_matching]
        rank_dev = rank_signed_from_delta(gene_dev, use_for_matching)

        is_matching_query = timepoint in {'pre', 'post'}
        state_kind = 'disease' if timepoint in {'pre', 'post'} else 'control_reference'

        dev_rows.append({
            'sample_id': str(row['sample_id']),
            'patient_id': str(row['patient_id']),
            'treatment_group': str(row['treatment_group']),
            'timepoint': timepoint,
            'set_group': str(row['set_group']),
            'cell_type': ct,
            'n_cells': int(row['n_cells']),
            'lib_size': float(row['lib_size']),
            'deviation_l2': float(np.linalg.norm(gene_dev_match)),
            'state_id': f"{row['patient_id']}_{timepoint}_{ct}",
            'state_kind': state_kind,
            'is_matching_query': bool(is_matching_query),
        })
        delta_list.append(gene_dev.astype(np.float32))
        rank_list.append(rank_dev.astype(np.float32))
        path_list.append(path_dev.astype(np.float32))
        tf_list.append(tf_dev.astype(np.float32))

    dev_ad = ad.AnnData(
        X=np.vstack(delta_list).astype(np.float32),
        obs=pd.DataFrame(dev_rows),
        var=query_pb.var.copy(),
    )
    dev_ad.layers['rank_signed'] = np.vstack(rank_list).astype(np.float32)
    dev_ad.obsm['X_path_progeny'] = np.vstack(path_list).astype(np.float32)
    dev_ad.obsm['X_tf_dorothea'] = np.vstack(tf_list).astype(np.float32)
    dev_ad.var['use_for_matching'] = use_for_matching
    dev_ad.uns['pathway_names'] = common_paths.to_list()
    dev_ad.uns['tf_names'] = list(map(str, common_tfs.tolist()))
    dev_ad.uns['pathway_sources'] = {
        'progeny': path_meta['progeny_names'],
        'hallmark': path_meta['hallmark_names'],
    }
    dev_ad.uns['view_gene'] = 'delta_logCPM = query_logCPM - CIMA_healthy_centroid_logCPM'
    dev_ad.uns['view_rank'] = 'signed gene rank within matching genes for disease deviation'
    dev_ad.uns['view_path'] = 'query_pathway_score - CIMA_healthy_pathway_centroid_score; pathways are concatenated PROGENy footprints + optional MSigDB Hallmark ULM scores'
    dev_ad.uns['view_tf'] = 'query_tf_activity - CIMA_healthy_tf_activity_centroid (DoRothEA MLM)'
    dev_ad.uns['state_semantics'] = 'pre_post_state_disease_deviation'
    dev_ad.uns['healthy_anchor_source'] = 'CIMA'
    dev_ad.write_h5ad(DEV_H5AD)
    dev_ad.obs.to_csv(SUMMARY_CSV, index=False)
    print(f'Saved disease states to {DEV_H5AD}')

    print('=== 8. Construct ideal_state ===')
    ideal_rows = []
    ideal_gene = []
    ideal_rank = []
    ideal_path = []
    ideal_tf = []

    for i in range(dev_ad.n_obs):
        row = dev_ad.obs.iloc[i]
        ig = -np.asarray(dev_ad.X[i], dtype=np.float32).ravel()
        ip = -np.asarray(dev_ad.obsm['X_path_progeny'][i], dtype=np.float32).ravel()
        it = -np.asarray(dev_ad.obsm['X_tf_dorothea'][i], dtype=np.float32).ravel()
        ir = rank_signed_from_delta(ig, use_for_matching)

        ideal_rows.append({
            'patient_id': str(row['patient_id']),
            'treatment_group': str(row['treatment_group']),
            'timepoint': str(row['timepoint']),
            'cell_type': str(row['cell_type']),
            'ideal_id': f"{row['state_id']}__to__CIMAhealthy",
            'pre_state_id': str(row['state_id']),
            'post_state_id': f"CIMAhealthy_{row['cell_type']}",
            'pre_deviation_l2': float(row['deviation_l2']),
            'post_deviation_l2': 0.0,
            'recovery_l2': float(np.linalg.norm(ig[use_for_matching])),
            'recovery_kind': 'cima_ideal_healthy_alignment',
        })
        ideal_gene.append(ig.astype(np.float32))
        ideal_rank.append(ir.astype(np.float32))
        ideal_path.append(ip.astype(np.float32))
        ideal_tf.append(it.astype(np.float32))

    ideal_ad = ad.AnnData(
        X=np.vstack(ideal_gene).astype(np.float32),
        obs=pd.DataFrame(ideal_rows),
        var=dev_ad.var.copy(),
    )
    ideal_ad.layers['rank_signed'] = np.vstack(ideal_rank).astype(np.float32)
    ideal_ad.obsm['X_path_progeny'] = np.vstack(ideal_path).astype(np.float32)
    ideal_ad.obsm['X_tf_dorothea'] = np.vstack(ideal_tf).astype(np.float32)
    ideal_ad.uns['pathway_names'] = common_paths.to_list()
    ideal_ad.uns['tf_names'] = list(map(str, common_tfs.tolist()))
    ideal_ad.uns['pathway_sources'] = dev_ad.uns['pathway_sources']
    ideal_ad.uns['view_gene'] = 'ideal_gene = CIMA_healthy_target - disease_deviation = - disease_deviation'
    ideal_ad.uns['view_rank'] = 'signed gene rank of ideal recovery vector within matching genes'
    ideal_ad.uns['view_path'] = 'ideal_path = - disease_path_deviation'
    ideal_ad.uns['view_tf'] = 'ideal_tf = - disease_tf_deviation'
    ideal_ad.uns['recovery_semantics'] = 'cima_ideal_recovery'
    ideal_ad.write_h5ad(IDEAL_H5AD)
    ideal_ad.obs.to_csv(IDEAL_SUMMARY_CSV, index=False)
    print(f'Saved ideal states to {IDEAL_H5AD}')

    print('=== 9. Construct observed_state ===')
    obs_rows = []
    obs_gene = []
    obs_path = []
    obs_tf = []
    obs_rank = []

    df_dev = dev_ad.obs.copy()
    for pid in sorted(df_dev['patient_id'].astype(str).unique()):
        for ct in CELL_TYPES:
            sub_idx = np.where((df_dev['patient_id'].astype(str) == pid) & (df_dev['cell_type'].astype(str) == ct))[0]
            if len(sub_idx) == 0:
                continue
            sub_obs = df_dev.iloc[sub_idx]
            timepoints = set(sub_obs['timepoint'].astype(str))
            if {'pre', 'post'}.issubset(timepoints):
                pre_candidates = sub_idx[np.where(sub_obs['timepoint'].astype(str).values == 'pre')[0]]
                post_candidates = sub_idx[np.where(sub_obs['timepoint'].astype(str).values == 'post')[0]]
                if len(pre_candidates) != 1 or len(post_candidates) != 1:
                    continue
                pre_i = int(pre_candidates[0])
                post_i = int(post_candidates[0])

                rg = np.asarray(dev_ad.X[post_i] - dev_ad.X[pre_i], dtype=np.float32).ravel()
                rp = np.asarray(dev_ad.obsm['X_path_progeny'][post_i] - dev_ad.obsm['X_path_progeny'][pre_i], dtype=np.float32).ravel()
                rt = np.asarray(dev_ad.obsm['X_tf_dorothea'][post_i] - dev_ad.obsm['X_tf_dorothea'][pre_i], dtype=np.float32).ravel()
                rr = rank_signed_from_delta(rg, use_for_matching)

                ideal_gene_pre = -np.asarray(dev_ad.X[pre_i], dtype=np.float32).ravel()
                rg_match = rg[use_for_matching]
                ig_match = ideal_gene_pre[use_for_matching]
                denom = (np.linalg.norm(rg_match) + 1e-12) * (np.linalg.norm(ig_match) + 1e-12)
                obs_ideal_cosine = float(np.dot(rg_match, ig_match) / denom)

                obs_rows.append({
                    'patient_id': pid,
                    'treatment_group': str(df_dev['treatment_group'].iloc[pre_i]),
                    'cell_type': ct,
                    'recovery_id': f"{pid}_{ct}",
                    'pre_state_id': str(df_dev['state_id'].iloc[pre_i]),
                    'post_state_id': str(df_dev['state_id'].iloc[post_i]),
                    'pre_deviation_l2': float(df_dev['deviation_l2'].iloc[pre_i]),
                    'post_deviation_l2': float(df_dev['deviation_l2'].iloc[post_i]),
                    'recovery_l2': float(np.linalg.norm(rg_match)),
                    'recovery_kind': 'observed_paired_recovery',
                    'recovery_ratio': ((float(df_dev['deviation_l2'].iloc[pre_i]) - float(df_dev['deviation_l2'].iloc[post_i])) / float(df_dev['deviation_l2'].iloc[pre_i])) if float(df_dev['deviation_l2'].iloc[pre_i]) > 0 else np.nan,
                    'obs_ideal_cosine': obs_ideal_cosine,
                })
                obs_gene.append(rg.astype(np.float32))
                obs_path.append(rp.astype(np.float32))
                obs_tf.append(rt.astype(np.float32))
                obs_rank.append(rr.astype(np.float32))

    if len(obs_rows) == 0:
        raise ValueError('No paired pre-post observed states found. Check timepoint labels or pseudobulk grouping.')

    obs_ad = ad.AnnData(
        X=np.vstack(obs_gene).astype(np.float32),
        obs=pd.DataFrame(obs_rows),
        var=dev_ad.var.copy(),
    )
    obs_ad.layers['rank_signed'] = np.vstack(obs_rank).astype(np.float32)
    obs_ad.obsm['X_path_progeny'] = np.vstack(obs_path).astype(np.float32)
    obs_ad.obsm['X_tf_dorothea'] = np.vstack(obs_tf).astype(np.float32)
    obs_ad.uns['pathway_names'] = common_paths.to_list()
    obs_ad.uns['tf_names'] = list(map(str, common_tfs.tolist()))
    obs_ad.uns['pathway_sources'] = dev_ad.uns['pathway_sources']
    obs_ad.uns['view_gene'] = 'observed_gene = post_deviation - pre_deviation'
    obs_ad.uns['view_rank'] = 'signed gene rank of observed recovery vector within matching genes'
    obs_ad.uns['view_path'] = 'observed_path = post_path_deviation - pre_path_deviation'
    obs_ad.uns['view_tf'] = 'observed_tf = post_tf_deviation - pre_tf_deviation'
    obs_ad.uns['recovery_semantics'] = 'observed_paired_recovery'
    obs_ad.write_h5ad(OBS_H5AD)
    obs_ad.obs.to_csv(OBS_SUMMARY_CSV, index=False)
    print(f'Saved observed states to {OBS_H5AD}')

    feature_meta = {
        'dataset': 'GSE265753',
        'n_query_states': int(dev_ad.n_obs),
        'n_observed_recoveries': int(obs_ad.n_obs),
        'n_ideal_recoveries': int(ideal_ad.n_obs),
        'n_genes_total': int(dev_ad.n_vars),
        'n_genes_matching': int(use_for_matching.sum()),
        'pathway_names': common_paths.to_list(),
        'pathway_sources': dev_ad.uns['pathway_sources'],
        'tf_names': list(map(str, common_tfs.tolist())),
        'cell_types': CELL_TYPES,
        'healthy_anchor_source': 'CIMA',
        'state_outputs': {
            'disease_state': str(DEV_H5AD),
            'ideal_state': str(IDEAL_H5AD),
            'observed_state': str(OBS_H5AD),
        },
    }
    with open(FEATURE_JSON, 'w', encoding='utf-8') as f:
        json.dump(feature_meta, f, indent=2)

    qc_summary = {
        'healthy_pseudobulk_n': int(healthy_pb.n_obs),
        'query_pseudobulk_n': int(query_pb.n_obs),
        'query_timepoint_counts': query_pb.obs['timepoint'].astype(str).value_counts().to_dict(),
        'query_celltype_counts': query_pb.obs['cell_type'].astype(str).value_counts().to_dict(),
        'patient_ids': sorted(query_pb.obs['patient_id'].astype(str).unique().tolist()),
        'hallmark_enabled': bool(HALLMARK_GMT is not None),
    }
    with open(QC_JSON, 'w', encoding='utf-8') as f:
        json.dump(qc_summary, f, indent=2)

    print('=== 10. Visualizations ===')
    match_mask = use_for_matching


    print('Done.')
    print(f'Saved unified outputs to: {OUT_DIR}')


if __name__ == '__main__':
    main()
