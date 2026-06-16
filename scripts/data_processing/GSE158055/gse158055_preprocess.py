import os
import time
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

os.environ['MPLCONFIGDIR'] = '/tmp/mpl_tmp'

mtx_path = 'data/GSE158055/suppl/GSE158055_covid19_counts.mtx.gz'
features_path = 'data/GSE158055/suppl/GSE158055_covid19_features.tsv.gz'
barcodes_path = 'data/GSE158055/suppl/GSE158055_covid19_barcodes.tsv.gz'
anno_path = 'data/GSE158055/suppl/GSE158055_cell_annotation.csv.gz'
meta_path = 'data/GSE158055/suppl/GSE158055_sample_metadata.xlsx'
out_dir = 'data/GSE158055/gse158055_preprocessed_output'
out_file = os.path.join(out_dir, 'gse158055_preprocessed_annotated.h5ad')

os.makedirs(out_dir, exist_ok=True)

def normalize_severity_label(x: str) -> str:
    s = str(x).strip().lower()
    if s in {'control', 'healthy', 'normal'}:
        return 'healthy'
    if 'mild' in s or 'moderate' in s:
        return 'mild_moderate'
    if 'severe' in s or 'critical' in s:
        return 'severe_critical'
    return 'other'


def normalize_sample_time_label(x: str) -> str:
    s = str(x).strip().lower()
    if s in {'control', 'healthy'}:
        return 'control'
    if 'conval' in s:
        return 'convalescence'
    if 'progress' in s:
        return 'progression'
    return 'other'


def compose_stage5(sev_norm: str, time_norm: str) -> str:
    sev_norm = str(sev_norm)
    time_norm = str(time_norm)
    if sev_norm == 'healthy' or time_norm == 'control':
        return 'healthy_control'
    if sev_norm == 'mild_moderate' and time_norm == 'progression':
        return 'mm_progression'
    if sev_norm == 'mild_moderate' and time_norm == 'convalescence':
        return 'mm_convalescence'
    if sev_norm == 'severe_critical' and time_norm == 'progression':
        return 'sc_progression'
    if sev_norm == 'severe_critical' and time_norm == 'convalescence':
        return 'sc_convalescence'
    return 'other'


def map_major_type(t):
    t = str(t)
    if t == 'B':
        return 'B'
    if t == 'NK':
        return 'NK'
    if t == 'CD4':
        return 'CD4T'
    if t == 'CD8':
        return 'CD8T'
    if t == 'Mono':
        return 'Myeloid'
    return 'exclude_round1'


print('1. Loading metadata...')
meta = pd.read_excel(meta_path, skiprows=20)
meta = meta.rename(columns={
    'Sample name': 'sample_id',
    'characteristics: Sample type': 'sample_source_raw',
    'characteristics: CoVID-19 severity': 'severity_group',
    'characteristics: Sample time': 'sample_time_group',
    'Patients': 'patient_id',
})

meta_sub = meta[[
    'sample_id',
    'sample_source_raw',
    'severity_group',
    'sample_time_group',
    'patient_id',
]].copy()

meta_sub['severity_norm'] = meta_sub['severity_group'].apply(normalize_severity_label)
meta_sub['sample_time_norm'] = meta_sub['sample_time_group'].apply(normalize_sample_time_label)
meta_sub['stage5'] = [compose_stage5(a, b) for a, b in zip(meta_sub['severity_norm'], meta_sub['sample_time_norm'])]

print('2. Filtering PBMC samples...')
pbmc_samples = meta_sub[meta_sub['sample_source_raw'].astype(str).str.contains('PBMC', case=False, na=False)]['sample_id'].unique()
print(f'   Found {len(pbmc_samples)} PBMC samples out of {len(meta_sub["sample_id"].unique())} total samples.')
print('   PBMC sample stage5 counts:')
print(meta_sub[meta_sub['sample_id'].isin(pbmc_samples)]['stage5'].value_counts(dropna=False))
print('   PBMC severity x sample_time:')
print(pd.crosstab(
    meta_sub.loc[meta_sub['sample_id'].isin(pbmc_samples), 'severity_group'],
    meta_sub.loc[meta_sub['sample_id'].isin(pbmc_samples), 'sample_time_group'],
    dropna=False,
))

print('3. Loading cell annotations...')
anno = pd.read_csv(anno_path)
print(f'   Total cells in annotation: {len(anno)}')
anno = anno.merge(meta_sub, left_on='sampleID', right_on='sample_id', how='left')

print('4. Parsing matrix in chunks and filtering...')
barcodes = pd.read_csv(barcodes_path, header=None, sep='\t')[0].values
features = pd.read_csv(features_path, header=None, sep='\t')[0].values

anno.set_index('cellName', inplace=True)
pbmc_cells_idx = anno[anno['sample_id'].isin(pbmc_samples)].index
valid_cells = pbmc_cells_idx.intersection(barcodes)
print(f'   Found {len(valid_cells)} PBMC cells out of {len(barcodes)} total cells.')

barcode_to_idx = {b: i for i, b in enumerate(barcodes)}
valid_mtx_cols = np.array([barcode_to_idx[b] + 1 for b in valid_cells], dtype=np.int64)
valid_mtx_cols.sort()

max_col = len(barcodes) + 1
keep_mask = np.zeros(max_col, dtype=bool)
keep_mask[valid_mtx_cols] = True
new_col_map = np.zeros(max_col, dtype=np.uint32)
new_col_map[valid_mtx_cols] = np.arange(len(valid_mtx_cols), dtype=np.uint32)

chunksize = 2 * 10**7
data_list, row_list, col_list = [], [], []
start_time = time.time()
print('   Starting chunked read of mtx...')
df_iter = pd.read_csv(mtx_path, sep='\s+', skiprows=3, header=None, chunksize=chunksize, engine='c')
total_lines = 0
for i, df in enumerate(df_iter):
    total_lines += len(df)
    cols = df[1].values
    mask = keep_mask[cols]
    if not mask.any():
        continue
    df_valid = df[mask]
    data_list.append(df_valid[2].values.astype(np.uint32))
    row_list.append((df_valid[0].values - 1).astype(np.uint16))
    col_list.append(new_col_map[df_valid[1].values])
    if (i + 1) % 5 == 0:
        print(f'   Processed {total_lines} lines, elapsed: {time.time() - start_time:.1f}s')

print('   Concatenating arrays...')
data_arr = np.concatenate(data_list)
row_arr = np.concatenate(row_list)
col_arr = np.concatenate(col_list)
del data_list, row_list, col_list

print('   Building COO matrix...')
X_coo = sp.coo_matrix((data_arr, (row_arr, col_arr)), shape=(len(features), len(valid_cells)))
del data_arr, row_arr, col_arr

print('   Converting to CSR (transposed)...')
X_csr = X_coo.T.tocsr()
del X_coo

print('5. Generating AnnData...')
adata = sc.AnnData(X=X_csr)
ordered_valid_barcodes = barcodes[valid_mtx_cols - 1]
adata.obs_names = ordered_valid_barcodes
adata.var_names = features
print(f'   AnnData shape: {adata.shape}')

print('6. Annotating AnnData.obs...')
anno_matched = anno.loc[adata.obs_names]
adata.obs['sample_id'] = anno_matched['sample_id'].values
adata.obs['cell_barcode_raw'] = adata.obs_names
adata.obs['sample_source_raw'] = anno_matched['sample_source_raw'].values
adata.obs['majorType_raw'] = anno_matched['majorType'].values
adata.obs['celltype_raw'] = anno_matched['celltype'].values
adata.obs['severity_group'] = anno_matched['severity_group'].values
adata.obs['sample_time_group'] = anno_matched['sample_time_group'].values
adata.obs['patient_id'] = anno_matched['patient_id'].values
adata.obs['severity_norm'] = anno_matched['severity_norm'].values
adata.obs['sample_time_norm'] = anno_matched['sample_time_norm'].values
adata.obs['stage5'] = anno_matched['stage5'].values

print("7. Adding 'major_cell_type_core'...")
adata.obs['major_cell_type_core'] = adata.obs['majorType_raw'].apply(map_major_type)
adata.obs['major_cell_type_manual'] = adata.obs['major_cell_type_core'].astype(str).values
print('   Value counts for major_cell_type_core:')
print(adata.obs['major_cell_type_core'].value_counts())
print('   Cell-level stage5 counts after PBMC filtering:')
print(adata.obs['stage5'].value_counts(dropna=False))

adata.var_names_make_unique()
adata.var['gene_symbol'] = adata.var_names.astype(str)

print(f'8. Writing to {out_file}...')
adata.write_h5ad(out_file)
print('Done!')
