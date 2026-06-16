import gc
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp

CIMA_DIR = Path("data/CIMA")
GSE_PATH = Path("data/GSE158055/gse158055_preprocessed_output/gse158055_preprocessed_annotated.h5ad")
OUT_DIR = Path("data/GSE158055/mapping_input")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TOTAL = 100000
RANDOM_SEED = 42

QUERY_FILTER_COL = "major_cell_type_core"
QUERY_EXCLUDE_VALUE = "exclude_round1"
QUERY_BATCH_COL = "sample_id"

cima_files = {
    "B": CIMA_DIR / "CIMA_RNA_B_566569cells_36326genes_compressed_20260105.h5ad",
    "CD4T": CIMA_DIR / "CIMA_RNA_CD4T_2320103cells_36326genes_compressed_20260105.h5ad",
    "CD8T": CIMA_DIR / "CIMA_RNA_CD8T_2340449cells_36326genes_compressed_20260105.h5ad",
    "Myeloid": CIMA_DIR / "CIMA_RNA_Myeloid_754770cells_36326genes_compressed_20260105.h5ad",
    "NK": CIMA_DIR / "CIMA_RNA_NK_503083cells_36326genes_compressed_20260105.h5ad",
}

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


def build_in_memory_from_view(view, prefer_layer: str = "counts") -> ad.AnnData:
    """
    从 backed/view 对象中，只取一个矩阵（优先 counts，否则 X），
    避免 to_memory() 把所有 layers 一起搬进内存。
    """
    if has_layer(view, prefer_layer):
        print(f"  Using layer '{prefer_layer}' as matrix source.")
        X = view.layers[prefer_layer]
    else:
        print("  Layer 'counts' not found in this view. Using X as matrix source.")
        X = view.X

    X = to_csr(X)
    obs = view.obs.copy()
    var = view.var.copy()

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["counts"] = adata.X
    return adata


def filter_cima_major(obs_df, ref_major):
    """
    第一轮只保留真正干净的五大类主干
    """
    if ref_major == "Myeloid":
        if "cell_type_l2" in obs_df.columns:
            keep = obs_df["cell_type_l2"].isin(["Mono"]).values
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)

    elif ref_major == "CD8T":
        if "cell_type_l2" in obs_df.columns:
            keep = obs_df["cell_type_l2"].isin(["CD8_naive", "CD8_CTL", "CD8_memory"]).values
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)

    elif ref_major == "NK":
        if "cell_type_l2" in obs_df.columns:
            keep = obs_df["cell_type_l2"].isin(
                ["CD56_dim_NK", "Transitional_NK", "CD56_bright_NK", "Proliferative_NK"]
            ).values
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)

    elif ref_major == "CD4T":
        if "cell_type_l1" in obs_df.columns:
            keep = obs_df["cell_type_l1"].isin(["CD4_T"]).values
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)

    elif ref_major == "B":
        if "cell_type_l1" in obs_df.columns:
            keep = obs_df["cell_type_l1"].isin(["B"]).values
        else:
            keep = np.ones(obs_df.shape[0], dtype=bool)

    else:
        keep = np.ones(obs_df.shape[0], dtype=bool)

    return keep


def batch_aware_sample_positions(obs_df, batch_col, max_total, random_state=42):
    rng = np.random.default_rng(random_state)

    samples = obs_df[batch_col].astype(str).unique()
    num_samples = len(samples)

    if num_samples == 0:
        return np.array([], dtype=int)

    quota = max(1, int(np.floor(max_total / num_samples)))
    sampled_pos = []
    remaining_cells_list = []

    for _, df in obs_df.groupby(batch_col, observed=True):
        pos = df["__original_rowpos__"].values
        k = min(len(pos), quota)
        picked = rng.choice(pos, size=k, replace=False)
        sampled_pos.append(picked)

        unpicked = np.setdiff1d(pos, picked)
        if len(unpicked) > 0:
            remaining_cells_list.append(unpicked)

    sampled_pos = np.concatenate(sampled_pos) if sampled_pos else np.array([], dtype=int)

    shortfall = max_total - len(sampled_pos)
    if shortfall > 0 and remaining_cells_list:
        remaining_pool = np.concatenate(remaining_cells_list)
        k_extra = min(shortfall, len(remaining_pool))
        extra_picked = rng.choice(remaining_pool, size=k_extra, replace=False)
        sampled_pos = np.concatenate([sampled_pos, extra_picked])

    return np.sort(sampled_pos).astype(int)


def batch_aware_sample_one(path, ref_major, shared_genes, max_total=40000, random_state=42):
    print(f"\n[{ref_major}] Reading metadata from {path.name} ...")
    adata_b = sc.read_h5ad(path, backed="r")
    obs = adata_b.obs.copy()

    batch_col = "sample"
    if batch_col not in obs.columns:
        raise ValueError(f"Column '{batch_col}' not found in obs for {ref_major}")

    print(f"[{ref_major}] Available columns in obs: {list(obs.columns[:15])} ...")

    keep_mask = filter_cima_major(obs, ref_major)
    filtered_obs = obs.loc[keep_mask].copy()
    filtered_obs["__original_rowpos__"] = np.where(keep_mask)[0]

    print(f"[{ref_major}] Filtered cells: {filtered_obs.shape[0]} / {obs.shape[0]}")
    print(f"[{ref_major}] Found {filtered_obs[batch_col].nunique()} unique batches after filtering.")

    if filtered_obs.shape[0] == 0:
        try:
            adata_b.file.close()
        except Exception:
            pass
        return None

    sampled_pos = batch_aware_sample_positions(
        filtered_obs,
        batch_col=batch_col,
        max_total=max_total,
        random_state=random_state,
    )

    print(f"[{ref_major}] Loading {len(sampled_pos)} sampled cells with shared genes only ...")
    view = adata_b[sampled_pos, shared_genes]
    adata = build_in_memory_from_view(view, prefer_layer="counts")

    adata.obs["batch_scvi"] = adata.obs[batch_col].astype(str).values
    adata.obs["ref_major"] = ref_major
    adata.obs["dataset"] = "CIMA"

    try:
        adata_b.file.close()
    except Exception:
        pass

    del adata_b, obs, filtered_obs, sampled_pos, view
    gc.collect()

    return adata


print("=== Precomputing query filter and shared genes ===")

gse_b = sc.read_h5ad(GSE_PATH, backed="r")
print(f"GSE input shape: {gse_b.shape}")

needed_obs_cols = [c for c in [QUERY_FILTER_COL, QUERY_BATCH_COL] if c in gse_b.obs.columns]
gse_obs_min = gse_b.obs[needed_obs_cols].copy()

if QUERY_FILTER_COL in gse_obs_min.columns:
    keep_idx = np.where(
        gse_obs_min[QUERY_FILTER_COL].astype(str).values != QUERY_EXCLUDE_VALUE
    )[0]
else:
    print(f"WARNING: '{QUERY_FILTER_COL}' not found. Using all cells.")
    keep_idx = np.arange(gse_b.n_obs)

print(f"Cells kept for query: {len(keep_idx)} / {gse_b.n_obs}")

first_ref_path = cima_files["B"]
ref_b = sc.read_h5ad(first_ref_path, backed="r")
ref_genes = ref_b.var_names.copy()
query_genes = gse_b.var_names.copy()

shared_genes = ref_genes[ref_genes.isin(query_genes)]
print(f"Number of shared genes: {len(shared_genes)}")

try:
    ref_b.file.close()
except Exception:
    pass
del ref_b, ref_genes, query_genes
gc.collect()

if len(shared_genes) == 0:
    raise ValueError("No shared genes found between CIMA reference and GSE query.")


print("\n=== Starting CIMA Batch-Aware Sampling ===")
sampled_refs = []
all_cima_batches = set()

for major, path in cima_files.items():
    if not path.exists():
        raise FileNotFoundError(f"[{major}] ERROR: File not found {path}")

    adata_sub = batch_aware_sample_one(
        path=path,
        ref_major=major,
        shared_genes=shared_genes,
        max_total=MAX_TOTAL,
        random_state=RANDOM_SEED,
    )
    if adata_sub is not None:
        sampled_refs.append(adata_sub)
        all_cima_batches.update(adata_sub.obs["batch_scvi"].unique())

print("\n=== Concatenating CIMA references ===")
cima_ref = ad.concat(sampled_refs, join="outer", merge="same")

cima_ref.layers["counts"] = cima_ref.X

print(f"CIMA reference created. Total shape: {cima_ref.shape}")
print("Cell counts per major lineage:")
print(cima_ref.obs["ref_major"].value_counts())
print(f"Total unique samples (batch_scvi) in CIMA ref: {cima_ref.obs['batch_scvi'].nunique()}")
print(
    f"Is sample ID strictly matched across files? "
    f"{'Yes' if cima_ref.obs['batch_scvi'].nunique() == len(all_cima_batches) else 'No'}"
)

del sampled_refs
gc.collect()


print("\n=== Building GSE query without to_memory() ===")
print("Loading filtered query with shared genes only ...")

query_view = gse_b[keep_idx, shared_genes]
gse_query = build_in_memory_from_view(query_view, prefer_layer="counts")

if QUERY_BATCH_COL not in gse_query.obs.columns:
    raise ValueError(f"Query obs is missing required column '{QUERY_BATCH_COL}'")

gse_query.obs["batch_scvi"] = gse_query.obs[QUERY_BATCH_COL].astype(str).values
gse_query.obs["dataset"] = "GSE158055"

print(f"Final GSE query shape: {gse_query.shape}")

try:
    gse_b.file.close()
except Exception:
    pass

del gse_b, gse_obs_min, keep_idx, query_view
gc.collect()


print("\n=== Final consistency checks ===")
if not np.array_equal(cima_ref.var_names, gse_query.var_names):
    raise ValueError("Reference and query var_names are not aligned.")

print(f"Final CIMA shape: {cima_ref.shape}")
print(f"Final GSE shape: {gse_query.shape}")


print("\n=== Saving Processed Datasets ===")
cima_out_path = OUT_DIR / "cima_ref_sharedgenes_counts.h5ad"
gse_out_path = OUT_DIR / "gse_query_sharedgenes_counts.h5ad"

cima_ref.write_h5ad(cima_out_path)
print(f"Saved CIMA reference to {cima_out_path}")

gse_query.write_h5ad(gse_out_path)
print(f"Saved GSE query to {gse_out_path}")

print("\nDone!")