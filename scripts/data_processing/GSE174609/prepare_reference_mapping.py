from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp


CIMA_DIR = Path("data/CIMA")
GSE_PATH = Path("data/GSE174609/gse174609_preprocessed_output/gse174609_preprocessed_annotated.h5ad")
OUT_DIR = Path("data/GSE174609/mapping_input")

CIMA_FILES = {
    "B": CIMA_DIR / "CIMA_RNA_B_566569cells_36326genes_compressed_20260105.h5ad",
    "CD4T": CIMA_DIR / "CIMA_RNA_CD4T_2320103cells_36326genes_compressed_20260105.h5ad",
    "CD8T": CIMA_DIR / "CIMA_RNA_CD8T_2340449cells_36326genes_compressed_20260105.h5ad",
    "Myeloid": CIMA_DIR / "CIMA_RNA_Myeloid_754770cells_36326genes_compressed_20260105.h5ad",
    "NK": CIMA_DIR / "CIMA_RNA_NK_503083cells_36326genes_compressed_20260105.h5ad",
}

QUERY_FILTER_COL = "major_cell_type_core"
QUERY_EXCLUDE_VALUE = "exclude_round1"
QUERY_OBS_KEEP = [
    "barcode",
    "sample_id",
    "patient_id",
    "timepoint",
    "group",
    "major_cell_type_core",
    "major_cell_type_manual",
    "dataset",
    "batch_scvi",
]


def decode_h5_strings(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr], dtype=object)
    return arr.astype(str)


def read_string_index(h5: h5py.File, axis_key: str = "var") -> np.ndarray:
    return decode_h5_strings(h5[axis_key]["_index"][:])


def read_obs_column_h5(h5: h5py.File, col: str) -> np.ndarray:
    obj = h5["obs"][col]
    if isinstance(obj, h5py.Group) and "codes" in obj and "categories" in obj:
        codes = obj["codes"][:]
        cats = decode_h5_strings(obj["categories"][:])
        out = np.full(codes.shape[0], "", dtype=object)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        return out
    return decode_h5_strings(obj[:])


def filter_cima_major_from_arrays(ref_major: str, cell_type_l1: np.ndarray | None, cell_type_l2: np.ndarray | None, n_obs: int) -> np.ndarray:
    if ref_major == "Myeloid" and cell_type_l2 is not None:
        return np.isin(cell_type_l2.astype(str), ["Mono"])
    if ref_major == "CD8T" and cell_type_l2 is not None:
        return np.isin(cell_type_l2.astype(str), ["CD8_naive", "CD8_CTL", "CD8_memory"])
    if ref_major == "NK" and cell_type_l2 is not None:
        return np.isin(cell_type_l2.astype(str), ["CD56_dim_NK", "Transitional_NK", "CD56_bright_NK", "Proliferative_NK"])
    if ref_major == "CD4T" and cell_type_l1 is not None:
        return np.isin(cell_type_l1.astype(str), ["CD4_T"])
    if ref_major == "B" and cell_type_l1 is not None:
        return np.isin(cell_type_l1.astype(str), ["B"])
    return np.ones(n_obs, dtype=bool)


def batch_aware_sample_positions_from_arrays(
    keep_mask: np.ndarray,
    batch_values: np.ndarray,
    max_total: int,
    random_state: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    positions = np.where(keep_mask)[0]
    if len(positions) == 0:
        return np.array([], dtype=np.int64)
    batches = batch_values[positions].astype(str)
    unique_batches = np.unique(batches)
    quota = max(1, int(np.floor(max_total / len(unique_batches))))
    picked_chunks = []
    remaining_chunks = []
    for batch_id in unique_batches:
        pos = positions[batches == batch_id]
        k = min(len(pos), quota)
        picked = rng.choice(pos, size=k, replace=False)
        picked_chunks.append(picked)
        if len(pos) > k:
            remaining_chunks.append(np.setdiff1d(pos, picked))
    picked_all = np.concatenate(picked_chunks) if picked_chunks else np.array([], dtype=np.int64)
    shortfall = max_total - len(picked_all)
    if shortfall > 0 and remaining_chunks:
        pool = np.concatenate(remaining_chunks)
        picked_all = np.concatenate([picked_all, rng.choice(pool, size=min(shortfall, len(pool)), replace=False)])
    return np.sort(picked_all).astype(np.int64)


def csr_subset_from_h5(
    matrix_group: h5py.Group,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    dtype=np.float32,
) -> sp.csr_matrix:
    shape = tuple(int(x) for x in matrix_group.attrs["shape"])
    col_idx = np.asarray(col_idx, dtype=np.int64)
    col_map = np.full(shape[1], -1, dtype=np.int32)
    col_map[col_idx] = np.arange(len(col_idx), dtype=np.int32)

    indptr_ds = matrix_group["indptr"]
    indices_ds = matrix_group["indices"]
    data_ds = matrix_group["data"]

    data_parts = []
    index_parts = []
    out_indptr = [0]
    for r in np.asarray(row_idx, dtype=np.int64):
        start = int(indptr_ds[r])
        end = int(indptr_ds[r + 1])
        row_indices = indices_ds[start:end]
        row_data = data_ds[start:end]
        mapped = col_map[row_indices]
        keep = mapped >= 0
        if np.any(keep):
            index_parts.append(mapped[keep].astype(np.int32, copy=False))
            data_parts.append(row_data[keep].astype(dtype, copy=False))
            out_indptr.append(out_indptr[-1] + int(keep.sum()))
        else:
            out_indptr.append(out_indptr[-1])

    if data_parts:
        data = np.concatenate(data_parts).astype(dtype, copy=False)
        indices = np.concatenate(index_parts).astype(np.int32, copy=False)
    else:
        data = np.array([], dtype=dtype)
        indices = np.array([], dtype=np.int32)
    indptr = np.asarray(out_indptr, dtype=np.int64)
    return sp.csr_matrix((data, indices, indptr), shape=(len(row_idx), len(col_idx)), dtype=dtype)


def build_cima_sample_from_raw_h5(path: Path, ref_major: str, shared_genes: np.ndarray, max_total: int, random_state: int) -> ad.AnnData | None:
    print(f"[{ref_major}] reading CIMA metadata via h5py: {path.name}")
    with h5py.File(path, "r") as h5:
        var_names = read_string_index(h5, "var").astype(str)
        gene_pos = pd.Index(var_names).get_indexer(shared_genes)
        if np.any(gene_pos < 0):
            raise ValueError(f"{path.name}: missing shared genes unexpectedly.")

        sample = read_obs_column_h5(h5, "sample").astype(str)
        cell_type_l1 = read_obs_column_h5(h5, "cell_type_l1").astype(str) if "cell_type_l1" in h5["obs"] else None
        cell_type_l2 = read_obs_column_h5(h5, "cell_type_l2").astype(str) if "cell_type_l2" in h5["obs"] else None
        keep_mask = filter_cima_major_from_arrays(ref_major, cell_type_l1, cell_type_l2, len(sample))
        row_idx = batch_aware_sample_positions_from_arrays(keep_mask, sample, max_total, random_state)
        if len(row_idx) == 0:
            return None
        print(f"[{ref_major}] sampled rows={len(row_idx)} shared_genes={len(shared_genes)}")

        matrix_group = h5["layers"]["counts"] if "layers" in h5 and "counts" in h5["layers"] else h5["X"]
        X = csr_subset_from_h5(matrix_group, row_idx, gene_pos, dtype=np.float32)
        obs = pd.DataFrame(index=decode_h5_strings(h5["obs"]["_index"][row_idx]).astype(str))
        obs["sample"] = sample[row_idx]
        if cell_type_l1 is not None:
            obs["cell_type_l1"] = cell_type_l1[row_idx]
        if cell_type_l2 is not None:
            obs["cell_type_l2"] = cell_type_l2[row_idx]
        obs["batch_scvi"] = obs["sample"].astype(str).values
        obs["ref_major"] = ref_major
        obs["dataset"] = "CIMA"

    out = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(shared_genes).astype(str)))
    out.layers["counts"] = out.X
    print(f"[{ref_major}] built shape={out.shape} nnz={out.X.nnz}")
    return out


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


def build_in_memory_from_view(view, prefer_layer: str = "counts", obs_keep: list[str] | None = None) -> ad.AnnData:
    x = view.layers[prefer_layer] if has_layer(view, prefer_layer) else view.X
    obs = view.obs.copy()
    if obs_keep is not None:
        obs = obs[[c for c in obs_keep if c in obs.columns]].copy()
    out = ad.AnnData(X=to_csr(x), obs=obs, var=view.var.copy())
    out.layers["counts"] = out.X
    return out


def write_then_release(adata: ad.AnnData, out_path: Path, label: str) -> list[int]:
    print(f"Writing {label} -> {out_path}")
    if not adata.obs.columns.is_unique:
        adata.obs = adata.obs.loc[:, ~adata.obs.columns.duplicated()].copy()
    adata.write_h5ad(out_path)
    shape = [int(adata.n_obs), int(adata.n_vars)]
    del adata
    gc.collect()
    return shape


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gse-path", type=Path, default=GSE_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-total-per-lineage", type=int, default=12000)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.out_dir / "mapping_input_summary.json"

    print("=== Preparing GSE174609 reference-mapping inputs from raw CIMA h5ad files ===")
    gse_b = sc.read_h5ad(args.gse_path, backed="r")
    print(f"Query backed shape: {gse_b.shape}")

    obs_min = gse_b.obs[[c for c in [QUERY_FILTER_COL, "sample_id"] if c in gse_b.obs.columns]].copy()
    if QUERY_FILTER_COL in obs_min.columns:
        keep_idx = np.where(obs_min[QUERY_FILTER_COL].astype(str).values != QUERY_EXCLUDE_VALUE)[0]
    else:
        keep_idx = np.arange(gse_b.n_obs)
    print(f"Query cells kept after {QUERY_FILTER_COL} filter: {len(keep_idx)} / {gse_b.n_obs}")

    with h5py.File(CIMA_FILES["B"], "r") as h5:
        ref_genes = read_string_index(h5, "var").astype(str)
    shared_genes = ref_genes[pd.Index(ref_genes).isin(gse_b.var_names)]
    if len(shared_genes) == 0:
        raise ValueError("No shared genes found between raw CIMA reference and GSE174609 query.")
    print(f"Number of raw CIMA x GSE174609 shared genes: {len(shared_genes)}")

    sampled_refs = []
    for major, path in CIMA_FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)
        adata_sub = build_cima_sample_from_raw_h5(path, major, shared_genes, args.max_total_per_lineage, args.random_state)
        if adata_sub is not None:
            sampled_refs.append(adata_sub)
        gc.collect()

    if not sampled_refs:
        raise ValueError("No CIMA reference cells sampled.")
    cima_ref = ad.concat(sampled_refs, join="outer", merge="same", fill_value=0)
    cima_ref.layers["counts"] = cima_ref.X
    print(f"Final independent CIMA reference shape: {cima_ref.shape}")
    del sampled_refs
    gc.collect()
    cima_shape = write_then_release(cima_ref, args.out_dir / "cima_ref_sharedgenes_counts.h5ad", "CIMA reference")

    print("=== Building GSE174609 query shared-gene counts ===")
    query_view = gse_b[keep_idx, shared_genes]
    gse_query = build_in_memory_from_view(query_view, prefer_layer="counts", obs_keep=QUERY_OBS_KEEP)
    gse_query.obs["batch_scvi"] = query_view.obs["sample_id"].astype(str).values
    gse_query.obs["dataset"] = "GSE174609"
    print(f"Final GSE174609 query shape: {gse_query.shape}")
    print(f"Unique query batch_scvi: {gse_query.obs['batch_scvi'].astype(str).nunique()}")

    try:
        gse_b.file.close()
    except Exception:
        pass
    del gse_b, obs_min, keep_idx, query_view
    gc.collect()

    query_shape = write_then_release(gse_query, args.out_dir / "gse_query_sharedgenes_counts.h5ad", "GSE174609 query")
    summary = {
        "dataset": "GSE174609",
        "cima_source": "raw_CIMA_h5ad",
        "n_shared_genes": int(len(shared_genes)),
        "cima_shape": cima_shape,
        "query_shape": query_shape,
        "max_total_per_lineage": int(args.max_total_per_lineage),
        "query_filter_col": QUERY_FILTER_COL,
        "query_exclude_value": QUERY_EXCLUDE_VALUE,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()
