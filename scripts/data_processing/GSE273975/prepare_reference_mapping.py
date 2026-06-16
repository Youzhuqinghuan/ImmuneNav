import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from pathlib import Path

CIMA_DIR = Path("data/CIMA")
GSE_PATH = Path("data/GSE273975/gse273975_preprocessed_output/gse273975_preprocessed_annotated.h5ad")
OUT_DIR = Path("data/GSE273975/mapping_input")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_TOTAL = 40000

cima_files = {
    "B": CIMA_DIR / "CIMA_RNA_B_566569cells_36326genes_compressed_20260105.h5ad",
    "CD4T": CIMA_DIR / "CIMA_RNA_CD4T_2320103cells_36326genes_compressed_20260105.h5ad",
    "CD8T": CIMA_DIR / "CIMA_RNA_CD8T_2340449cells_36326genes_compressed_20260105.h5ad",
    "Myeloid": CIMA_DIR / "CIMA_RNA_Myeloid_754770cells_36326genes_compressed_20260105.h5ad",
    "NK": CIMA_DIR / "CIMA_RNA_NK_503083cells_36326genes_compressed_20260105.h5ad",
}

def filter_cima_major(obs_df, ref_major):
    """
    第一轮只保留真正干净的五大类主干
    """
    if ref_major == "Myeloid":
        if "cell_type_l2" in obs_df.columns:
            keep = obs_df["cell_type_l2"].isin(["Mono"])
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)
    elif ref_major == "CD8T":
        if "cell_type_l2" in obs_df.columns:
            keep = obs_df["cell_type_l2"].isin(["CD8_naive", "CD8_CTL", "CD8_memory"])
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)
    elif ref_major == "NK":
        if "cell_type_l2" in obs_df.columns:
            keep = obs_df["cell_type_l2"].isin(["CD56_dim_NK", "Transitional_NK", "CD56_bright_NK", "Proliferative_NK"])
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)
    elif ref_major == "CD4T":
        if "cell_type_l1" in obs_df.columns:
            keep = obs_df["cell_type_l1"].isin(["CD4_T"])
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)
    elif ref_major == "B":
        if "cell_type_l1" in obs_df.columns:
            keep = obs_df["cell_type_l1"].isin(["B"])
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)
    else:
        keep = np.ones(obs_df.shape[0], dtype=bool)
        
    return keep

def batch_aware_sample_one(path, ref_major, max_total=4000, random_state=42):
    rng = np.random.default_rng(random_state)
    
    print(f"\n[{ref_major}] Reading metadata from {path.name}...")
    adata_b = sc.read_h5ad(path, backed="r")
    obs = adata_b.obs.copy()
    
    batch_col = "sample"
    if batch_col not in obs.columns:
        raise ValueError(f"Column '{batch_col}' not found in obs for {ref_major}")
    
    print(f"[{ref_major}] Available columns in obs: {list(obs.columns[:15])}...")

    keep_mask = filter_cima_major(obs, ref_major)
    filtered_obs = obs[keep_mask].copy()
    print(f"[{ref_major}] Filtered cells: {filtered_obs.shape[0]} / {obs.shape[0]}")
    
    filtered_obs["__original_rowpos__"] = np.where(keep_mask)[0]

    samples = filtered_obs[batch_col].unique()
    num_samples = len(samples)
    print(f"[{ref_major}] Found {num_samples} unique samples (batches) after filtering.")
    
    if num_samples == 0:
        print(f"[{ref_major}] WARNING: No cells left after filtering.")
        return None

    quota = max(1, int(np.floor(max_total / num_samples)))
    print(f"[{ref_major}] Target total: {max_total}. Base quota per sample: {quota}.")
    
    sampled_pos = []
    remaining_cells_list = []
    
    for sample_id, df in filtered_obs.groupby(batch_col, observed=True):
        pos = df["__original_rowpos__"].values
        k = min(len(pos), quota)
        picked = rng.choice(pos, size=k, replace=False)
        sampled_pos.append(picked)
        
        unpicked = np.setdiff1d(pos, picked)
        if len(unpicked) > 0:
            remaining_cells_list.append(unpicked)
            
    sampled_pos = np.concatenate(sampled_pos) if sampled_pos else np.array([])
    
    shortfall = max_total - len(sampled_pos)
    if shortfall > 0 and remaining_cells_list:
        remaining_pool = np.concatenate(remaining_cells_list)
        k_extra = min(shortfall, len(remaining_pool))
        extra_picked = rng.choice(remaining_pool, size=k_extra, replace=False)
        sampled_pos = np.concatenate([sampled_pos, extra_picked])
        print(f"[{ref_major}] Topped up with {k_extra} cells from larger samples.")
        
    sampled_pos = np.sort(sampled_pos).astype(int)
    print(f"[{ref_major}] Loading {len(sampled_pos)} sampled cells into memory...")
    
    adata = adata_b[sampled_pos].to_memory()
    
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
    else:
        print(f"[{ref_major}] WARNING: 'counts' layer not found. Using current X.")
        
    adata.layers["counts"] = adata.X.copy()

    adata.obs["batch_scvi"] = adata.obs[batch_col].astype(str).values
    adata.obs["ref_major"] = ref_major
    adata.obs["dataset"] = "CIMA"
    
    return adata

print("=== Starting CIMA Batch-Aware Sampling ===")
sampled_refs = []
all_cima_batches = set()

for major, path in cima_files.items():
    if path.exists():
        adata_sub = batch_aware_sample_one(path, ref_major=major, max_total=MAX_TOTAL)
        if adata_sub is not None:
            sampled_refs.append(adata_sub)
            all_cima_batches.update(adata_sub.obs["batch_scvi"].unique())
    else:
        print(f"[{major}] ERROR: File not found {path}")

print("\n=== Concatenating CIMA references ===")
cima_ref = ad.concat(sampled_refs, join="outer", merge="same")

cima_ref.layers["counts"] = cima_ref.X.copy()

print(f"CIMA reference created. Total shape: {cima_ref.shape}")
print("Cell counts per major lineage:")
print(cima_ref.obs["ref_major"].value_counts())
print(f"Total unique samples (batch_scvi) in CIMA ref: {cima_ref.obs['batch_scvi'].nunique()}")
print(f"Is sample ID strictly matched across files? {'Yes' if cima_ref.obs['batch_scvi'].nunique() == len(all_cima_batches) else 'No'}")

print("\n=== Loading GSE Query Dataset ===")
gse = sc.read_h5ad(GSE_PATH)
print(f"Original GSE shape: {gse.shape}")

print("Filtering out 'exclude_round1' cells...")
if "major_cell_type_core" in gse.obs.columns:
    gse_query = gse[gse.obs["major_cell_type_core"] != "exclude_round1"].copy()
else:
    print("WARNING: 'major_cell_type_core' not found. Using all cells.")
    gse_query = gse.copy()
    
print(f"Filtered GSE shape: {gse_query.shape}")

if "counts" in gse_query.layers:
    gse_query.X = gse_query.layers["counts"].copy()
    print("Successfully set GSE X to original counts from layers['counts'].")
else:
    print("WARNING: 'counts' layer not found in GSE dataset.")

gse_query.layers["counts"] = gse_query.X.copy()

gse_query.obs["batch_scvi"] = gse_query.obs["sample_id"].astype(str).values
gse_query.obs["dataset"] = "GSE273975"

print("\n=== Unifying Gene Space ===")
print(f"CIMA genes: {cima_ref.shape[1]}")
print(f"GSE genes: {gse_query.shape[1]}")

shared_genes = np.intersect1d(cima_ref.var_names, gse_query.var_names)
print(f"Number of shared genes: {len(shared_genes)}")

cima_ref = cima_ref[:, shared_genes].copy()
gse_query = gse_query[:, shared_genes].copy()

print(f"Final CIMA shape: {cima_ref.shape}")
print(f"Final GSE shape: {gse_query.shape}")

print("\n=== Saving Processed Datasets ===")
cima_out_path = OUT_DIR / "cima_ref_sharedgenes_counts.h5ad"
gse_out_path = OUT_DIR / "gse_query_sharedgenes_counts.h5ad"

cima_ref.write_h5ad(cima_out_path)
print(f"Saved CIMA reference to {cima_out_path}")

gse_query.write_h5ad(gse_out_path)
print(f"Saved GSE query to {gse_out_path}")

print("Done!")