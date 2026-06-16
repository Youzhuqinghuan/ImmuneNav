from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

CIMA_DIR = Path('data/CIMA')
GSE_PATH = Path('data/GSE265753/gse265753_preprocessed_output/gse265753_preprocessed_annotated.h5ad')
OUT_DIR = Path('data/GSE265753/mapping_input')
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = OUT_DIR / 'mapping_input_summary.json'

MAX_TOTAL_PER_LINEAGE = 20000
RANDOM_SEED = 42

QUERY_FILTER_COL = 'major_cell_type_core'
QUERY_EXCLUDE_VALUE = 'exclude_round1'
QUERY_BATCH_PREFERENCE = ['sample_id', 'set_group', 'patient_id']

QUERY_OBS_KEEP = [
    'sample_id', 'patient_id', 'treatment_group', 'time_group_raw', 'timepoint',
    'set_group', 'cis_score', 'celltype_level1', 'celltype_level2',
    'major_cell_type_core', 'major_cell_type_manual', 'batch_scvi', 'dataset'
]

cima_files = {
    'B': CIMA_DIR / 'CIMA_RNA_B_566569cells_36326genes_compressed_20260105.h5ad',
    'CD4T': CIMA_DIR / 'CIMA_RNA_CD4T_2320103cells_36326genes_compressed_20260105.h5ad',
    'CD8T': CIMA_DIR / 'CIMA_RNA_CD8T_2340449cells_36326genes_compressed_20260105.h5ad',
    'Myeloid': CIMA_DIR / 'CIMA_RNA_Myeloid_754770cells_36326genes_compressed_20260105.h5ad',
    'NK': CIMA_DIR / 'CIMA_RNA_NK_503083cells_36326genes_compressed_20260105.h5ad',
}

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_tmp')

def to_csr(x):
    if sp.issparse(x):
        return x.tocsr()
    return sp.csr_matrix(x)


def has_layer(adata_like, layer_name: str) -> bool:
    try:
        return layer_name in adata_like.layers.keys()
    except Exception:
        try:
            return layer_name in adata_like.layers
        except Exception:
            return False


def build_in_memory_from_view(view, prefer_layer: str = 'counts', obs_keep: list[str] | None = None) -> ad.AnnData:
    X = view.layers[prefer_layer] if has_layer(view, prefer_layer) else view.X
    X = to_csr(X)

    obs = view.obs.copy()
    if obs_keep is not None:
        keep = [c for c in obs_keep if c in obs.columns]
        obs = obs[keep].copy()
    var = view.var.copy()

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers['counts'] = adata.X
    return adata


def filter_cima_major(obs_df: pd.DataFrame, ref_major: str) -> np.ndarray:
    if ref_major == 'Myeloid':
        return obs_df['cell_type_l2'].isin(['Mono']).values if 'cell_type_l2' in obs_df.columns else np.ones(obs_df.shape[0], dtype=bool)
    if ref_major == 'CD8T':
        return obs_df['cell_type_l2'].isin(['CD8_naive', 'CD8_CTL', 'CD8_memory']).values if 'cell_type_l2' in obs_df.columns else np.ones(obs_df.shape[0], dtype=bool)
    if ref_major == 'NK':
        return obs_df['cell_type_l2'].isin(['CD56_dim_NK', 'Transitional_NK', 'CD56_bright_NK', 'Proliferative_NK']).values if 'cell_type_l2' in obs_df.columns else np.ones(obs_df.shape[0], dtype=bool)
    if ref_major == 'CD4T':
        return obs_df['cell_type_l1'].isin(['CD4_T']).values if 'cell_type_l1' in obs_df.columns else np.ones(obs_df.shape[0], dtype=bool)
    if ref_major == 'B':
        return obs_df['cell_type_l1'].isin(['B']).values if 'cell_type_l1' in obs_df.columns else np.ones(obs_df.shape[0], dtype=bool)
    return np.ones(obs_df.shape[0], dtype=bool)


def batch_aware_sample_positions(obs_df: pd.DataFrame, batch_col: str, max_total: int, random_state: int = 42) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    samples = obs_df[batch_col].astype(str).unique()
    num_samples = len(samples)
    if num_samples == 0:
        return np.array([], dtype=int)

    quota = max(1, int(np.floor(max_total / num_samples)))
    sampled_pos = []
    remaining_cells_list = []
    for _, df in obs_df.groupby(batch_col, observed=True):
        pos = df['__original_rowpos__'].values
        k = min(len(pos), quota)
        picked = rng.choice(pos, size=k, replace=False)
        sampled_pos.append(picked)
        if len(pos) > k:
            remaining_cells_list.append(np.setdiff1d(pos, picked))

    sampled_pos = np.concatenate(sampled_pos) if sampled_pos else np.array([], dtype=int)
    shortfall = max_total - len(sampled_pos)
    if shortfall > 0 and remaining_cells_list:
        remaining_pool = np.concatenate(remaining_cells_list)
        k_extra = min(shortfall, len(remaining_pool))
        sampled_pos = np.concatenate([sampled_pos, rng.choice(remaining_pool, size=k_extra, replace=False)])
    return np.sort(sampled_pos).astype(int)


def batch_aware_sample_one(path: Path, ref_major: str, shared_genes, max_total=20000, random_state=42):
    print(f'  Loading CIMA {ref_major}: {path.name}')
    adata_b = sc.read_h5ad(path, backed='r')
    obs = adata_b.obs.copy()
    batch_col = 'sample'
    if batch_col not in obs.columns:
        raise ValueError(f"Column '{batch_col}' not found in obs for {ref_major}")

    keep_mask = filter_cima_major(obs, ref_major)
    filtered_obs = obs.loc[keep_mask].copy()
    filtered_obs['__original_rowpos__'] = np.where(keep_mask)[0]
    if filtered_obs.shape[0] == 0:
        try:
            adata_b.file.close()
        except Exception:
            pass
        return None

    sampled_pos = batch_aware_sample_positions(filtered_obs, batch_col, max_total, random_state)
    view = adata_b[sampled_pos, shared_genes]
    adata = build_in_memory_from_view(view, prefer_layer='counts', obs_keep=['sample', 'cell_type_l1', 'cell_type_l2'])
    adata.obs['batch_scvi'] = view.obs[batch_col].astype(str).values
    adata.obs['ref_major'] = ref_major
    adata.obs['dataset'] = 'CIMA'

    try:
        adata_b.file.close()
    except Exception:
        pass
    del adata_b, obs, filtered_obs, sampled_pos, view
    gc.collect()
    return adata




def dedupe_preserve_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out

def write_then_release(adata: ad.AnnData, out_path: Path, label: str):
    print(f'Writing {label} -> {out_path}')
    if not adata.obs.columns.is_unique:
        adata.obs = adata.obs.loc[:, ~adata.obs.columns.duplicated()].copy()
    adata.write_h5ad(out_path)
    n_obs, n_vars = int(adata.n_obs), int(adata.n_vars)
    del adata
    gc.collect()
    return [n_obs, n_vars]


print('=== Preparing GSE265753 reference-mapping inputs (low-memory) ===')
gse_b = sc.read_h5ad(GSE_PATH, backed='r')
print(f'Query backed shape: {gse_b.shape}')
print(f'Available query obs columns: {list(gse_b.obs.columns)}')

needed_obs_cols = [c for c in [QUERY_FILTER_COL] + QUERY_BATCH_PREFERENCE if c in gse_b.obs.columns]
gse_obs_min = gse_b.obs[needed_obs_cols].copy()

if QUERY_FILTER_COL in gse_obs_min.columns:
    keep_idx = np.where(gse_obs_min[QUERY_FILTER_COL].astype(str).values != QUERY_EXCLUDE_VALUE)[0]
else:
    keep_idx = np.arange(gse_b.n_obs)
print(f'Cells kept for query after {QUERY_FILTER_COL} filter: {len(keep_idx)} / {gse_b.n_obs}')

chosen_batch_col = None
for c in QUERY_BATCH_PREFERENCE:
    if c in gse_b.obs.columns:
        chosen_batch_col = c
        break
if chosen_batch_col is None:
    raise ValueError(f'None of the preferred query batch columns are present: {QUERY_BATCH_PREFERENCE}')
print(f'Chosen query batch column for batch_scvi: {chosen_batch_col}')
query_obs_keep = dedupe_preserve_order(QUERY_OBS_KEEP + [chosen_batch_col])
print(f'Query obs columns kept: {query_obs_keep}')

first_ref_path = cima_files['B']
ref_b = sc.read_h5ad(first_ref_path, backed='r')
ref_genes = ref_b.var_names.copy()
query_genes = gse_b.var_names.copy()
shared_genes = ref_genes[ref_genes.isin(query_genes)]
try:
    ref_b.file.close()
except Exception:
    pass
del ref_b, ref_genes, query_genes
gc.collect()

if len(shared_genes) == 0:
    raise ValueError('No shared genes found between CIMA reference and GSE265753 query.')
print(f'Number of shared genes: {len(shared_genes)}')

print('\n=== Sampling and building CIMA reference ===')
sampled_refs = []
for major, path in cima_files.items():
    if not path.exists():
        raise FileNotFoundError(f'CIMA file not found: {path}')
    adata_sub = batch_aware_sample_one(path, major, shared_genes, MAX_TOTAL_PER_LINEAGE, RANDOM_SEED)
    if adata_sub is not None:
        print(f'  {major}: {adata_sub.n_obs} sampled cells')
        sampled_refs.append(adata_sub)

if len(sampled_refs) == 0:
    raise ValueError('No CIMA reference subsets were sampled.')

cima_ref = ad.concat(sampled_refs, join='outer', merge='same')
cima_ref.layers['counts'] = cima_ref.X
print(f'Final CIMA reference shape: {cima_ref.shape}')

del sampled_refs
gc.collect()

cima_out_path = OUT_DIR / 'cima_ref_sharedgenes_counts.h5ad'
cima_shape = write_then_release(cima_ref, cima_out_path, 'CIMA reference')

print('\n=== Building GSE265753 query ===')
query_view = gse_b[keep_idx, shared_genes]
query_obs_keep = dedupe_preserve_order(QUERY_OBS_KEEP + [chosen_batch_col])
gse_query = build_in_memory_from_view(query_view, prefer_layer='counts', obs_keep=query_obs_keep)
gse_query.obs['batch_scvi'] = query_view.obs[chosen_batch_col].astype(str).values
gse_query.obs['dataset'] = 'GSE265753'
print(f'Final GSE265753 query shape: {gse_query.shape}')
print(f'Unique batch_scvi in query: {gse_query.obs["batch_scvi"].astype(str).nunique()}')

try:
    gse_b.file.close()
except Exception:
    pass
del gse_b, gse_obs_min, keep_idx, query_view
gc.collect()

gse_out_path = OUT_DIR / 'gse_query_sharedgenes_counts.h5ad'
query_shape = write_then_release(gse_query, gse_out_path, 'GSE265753 query')

summary = {
    'query_batch_col': chosen_batch_col,
    'n_shared_genes': int(len(shared_genes)),
    'cima_shape': cima_shape,
    'query_shape': query_shape,
    'max_total_per_lineage': int(MAX_TOTAL_PER_LINEAGE),
}
SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('Done!')
