from __future__ import annotations

import gc
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

DATA_DIR = Path('data/GSE265753/suppl')
MTX_PATH = DATA_DIR / 'GSE265753_processed_counts_matrix.csv'
META_PATH = DATA_DIR / 'metadata.csv'

OUT_DIR = Path('data/GSE265753/gse265753_preprocessed_output')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / 'gse265753_preprocessed_annotated.h5ad'
QC_JSON = OUT_DIR / 'gse265753_preprocess_qc_summary.json'

CHUNK_ROWS = 128             # genes per chunk when streaming the count CSV
MATRIX_DTYPE = np.float32    # keep memory lower than float64

def map_major_type(celltype_l2: str) -> str:
    t = str(celltype_l2).strip()

    if t in ['Immature B', 'Mature Naive B', 'Memory B']:
        return 'B'
    if t in ['CD4+ Naive T', 'CD4+ Activated T', 'CD4+ Memory T']:
        return 'CD4T'
    if t in ['CD8+ Naive T', 'CD8+ Memory T', 'CD8+ Teff']:
        return 'CD8T'
    if t in ['CD14+ TPPP3+ Monocytes', 'CD14+ CYP1B1+ Monocytes',
             'CD14+ IFI+ Monocytes', 'CD14+ Early Monocytes', 'CD16+ Monocytes']:
        return 'Myeloid'
    if t == 'NK':
        return 'NK'
    return 'exclude_round1'


def map_time_group(time_raw: str) -> str:
    t = str(time_raw).strip().lower()
    if t == 'sc':
        return 'pre'
    if t == 'v4':
        return 'post'
    if t == 'control':
        return 'control'
    return 'other'


def read_metadata(meta_path: Path) -> pd.DataFrame:
    usecols = [
        'Sample', 'Patient', 'Treatment', 'Time', 'Set ', 'Set', 'CIS',
        'Annotation_level1', 'Annotation_level2'
    ]
    print('1. Loading metadata...')
    meta = pd.read_csv(
        meta_path,
        index_col=0,
        usecols=lambda c: c in usecols or c == meta_path.stem or True,
        low_memory=False,
    )

    meta = meta.rename(columns={
        'Sample': 'sample_id',
        'Patient': 'patient_id',
        'Treatment': 'treatment_group',
        'Time': 'time_group_raw',
        'Set ': 'set_group',
        'CIS': 'cis_score',
        'Annotation_level1': 'celltype_level1',
        'Annotation_level2': 'celltype_level2',
    })
    if 'Set' in meta.columns and 'set_group' not in meta.columns:
        meta = meta.rename(columns={'Set': 'set_group'})

    required = ['sample_id', 'patient_id', 'treatment_group', 'time_group_raw', 'celltype_level1', 'celltype_level2']
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise ValueError(f'Metadata is missing required columns: {missing}')

    if 'set_group' not in meta.columns:
        meta['set_group'] = meta['sample_id'].astype(str)

    meta['sample_id'] = meta['sample_id'].astype(str)
    meta['patient_id'] = meta['patient_id'].astype(str)
    meta['treatment_group'] = meta['treatment_group'].astype(str)
    meta['time_group_raw'] = meta['time_group_raw'].astype(str)
    meta['set_group'] = meta['set_group'].astype(str)
    meta['celltype_level1'] = meta['celltype_level1'].astype(str)
    meta['celltype_level2'] = meta['celltype_level2'].astype(str)
    meta['cis_score'] = pd.to_numeric(meta.get('cis_score', np.nan), errors='coerce')

    meta['timepoint'] = meta['time_group_raw'].apply(map_time_group)
    meta['major_cell_type_core'] = meta['celltype_level2'].apply(map_major_type)
    meta['major_cell_type_manual'] = meta['major_cell_type_core'].astype(str)

    meta['batch_scvi'] = meta['sample_id'].astype(str)
    meta['dataset'] = 'GSE265753'
    meta.index = meta.index.astype(str)
    return meta


def stream_counts_csv_sparse(csv_path: Path, keep_cells: pd.Index, chunksize: int = 128, dtype=np.float32):
    print('2. Loading counts matrix in row chunks (sparse build)...')
    t0 = time.time()

    header = pd.read_csv(csv_path, nrows=0)
    if header.shape[1] < 2:
        raise ValueError('Counts CSV appears malformed: expected gene column + cell columns.')

    gene_col = header.columns[0]
    matrix_cells = pd.Index(header.columns[1:].astype(str))
    keep_cells = matrix_cells[matrix_cells.isin(keep_cells)]
    if len(keep_cells) == 0:
        raise ValueError('No overlapping cells between counts matrix header and metadata index.')

    print(f'   Matrix columns (cells): {len(matrix_cells)}')
    print(f'   Cells kept after metadata intersection: {len(keep_cells)}')

    usecols = [gene_col] + keep_cells.tolist()

    gene_names: list[str] = []
    data_parts: list[np.ndarray] = []
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    row_offset = 0

    reader = pd.read_csv(
        csv_path,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
        na_filter=False,
        memory_map=True,
    )

    for chunk_id, chunk in enumerate(reader, start=1):
        genes = chunk.iloc[:, 0].astype(str).tolist()
        vals = chunk.iloc[:, 1:].to_numpy(dtype=dtype, copy=False)
        if np.isnan(vals).any():
            vals = np.nan_to_num(vals, nan=0.0)

        nz_r, nz_c = np.nonzero(vals)
        if len(nz_r) > 0:
            row_parts.append((nz_r + row_offset).astype(np.int32, copy=False))
            col_parts.append(nz_c.astype(np.int32, copy=False))
            data_parts.append(vals[nz_r, nz_c].astype(dtype, copy=False))

        gene_names.extend(genes)
        row_offset += vals.shape[0]

        if chunk_id == 1 or chunk_id % 10 == 0:
            nnz_so_far = int(sum(len(x) for x in data_parts))
            print(
                f'   chunk={chunk_id:03d} genes_loaded={row_offset} '
                f'nnz_so_far={nnz_so_far} elapsed={time.time() - t0:.1f}s'
            )
        del chunk, vals, nz_r, nz_c
        gc.collect()

    if row_offset == 0:
        raise ValueError('No genes were read from the counts CSV.')

    if len(data_parts) == 0:
        raise ValueError('The filtered count matrix is empty after metadata intersection.')

    data = np.concatenate(data_parts)
    row = np.concatenate(row_parts)
    col = np.concatenate(col_parts)
    del data_parts, row_parts, col_parts
    gc.collect()

    X = sp.coo_matrix(
        (data, (row, col)),
        shape=(row_offset, len(keep_cells)),
        dtype=dtype,
    ).tocsr()
    del data, row, col
    gc.collect()

    X = X.T.tocsr()
    print(f'   Loaded matrix in {time.time() - t0:.1f}s. Shape: {X.shape}')
    return X, keep_cells.astype(str), pd.Index(gene_names).astype(str)


print('=== GSE265753 preprocess (revised) ===')
meta = read_metadata(META_PATH)

X_csr, ordered_cells, gene_names = stream_counts_csv_sparse(MTX_PATH, meta.index, chunksize=CHUNK_ROWS, dtype=MATRIX_DTYPE)

print('3. Merging metadata...')
meta_matched = meta.loc[ordered_cells].copy()
print(f'   Found {len(meta_matched)} cells present in both matrix and metadata.')

adata = ad.AnnData(X=X_csr)
adata.obs_names = ordered_cells
adata.var_names = gene_names
adata.var_names_make_unique()
adata.var['gene_symbol'] = adata.var_names.astype(str)


for col in [
    'sample_id', 'patient_id', 'treatment_group', 'time_group_raw', 'timepoint',
    'set_group', 'cis_score', 'celltype_level1', 'celltype_level2',
    'major_cell_type_core', 'major_cell_type_manual', 'batch_scvi', 'dataset'
]:
    if col in meta_matched.columns:
        adata.obs[col] = meta_matched[col].values

print('   Value counts for major_cell_type_core:')
print(adata.obs['major_cell_type_core'].value_counts(dropna=False))
print('   Value counts for timepoint:')
print(adata.obs['timepoint'].value_counts(dropna=False))
print('   Unique sample_id / patient_id / set_group:')
print({
    'sample_id': int(pd.unique(adata.obs['sample_id'].astype(str)).size),
    'patient_id': int(pd.unique(adata.obs['patient_id'].astype(str)).size),
    'set_group': int(pd.unique(adata.obs['set_group'].astype(str)).size),
})

qc = {
    'n_cells': int(adata.n_obs),
    'n_genes': int(adata.n_vars),
    'n_sample_id': int(pd.unique(adata.obs['sample_id'].astype(str)).size),
    'n_patient_id': int(pd.unique(adata.obs['patient_id'].astype(str)).size),
    'n_set_group': int(pd.unique(adata.obs['set_group'].astype(str)).size),
    'timepoint_counts': adata.obs['timepoint'].astype(str).value_counts().to_dict(),
    'major_cell_type_core_counts': adata.obs['major_cell_type_core'].astype(str).value_counts().to_dict(),
}
QC_JSON.write_text(pd.Series(qc).to_json(indent=2), encoding='utf-8')

print(f'4. Writing to {OUT_FILE}...')
adata.write_h5ad(OUT_FILE)
print('Done!')
