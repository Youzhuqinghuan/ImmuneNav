from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import tarfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp


DATA_ROOT = Path("data/GSE174609")
RAW_TAR = DATA_ROOT / "suppl" / "GSE174609_RAW.tar"
OUT_ROOT = DATA_ROOT / "gse174609_preprocessed_output"

SAMPLE_INFO = {
    "GSM5320459_Ctrl1": {"patient_id": "Ctrl1", "timepoint": "control", "group": "healthy_control"},
    "GSM5320460_Ctrl2": {"patient_id": "Ctrl2", "timepoint": "control", "group": "healthy_control"},
    "GSM5320461_Ctrl3": {"patient_id": "Ctrl3", "timepoint": "control", "group": "healthy_control"},
    "GSM5320462_Ctrl4": {"patient_id": "Ctrl4", "timepoint": "control", "group": "healthy_control"},
    "GSM5320463_Pre1": {"patient_id": "P1", "timepoint": "pre", "group": "periodontitis"},
    "GSM5320464_Pre2": {"patient_id": "P2", "timepoint": "pre", "group": "periodontitis"},
    "GSM5320465_Pre3": {"patient_id": "P3", "timepoint": "pre", "group": "periodontitis"},
    "GSM5320466_Pre4": {"patient_id": "P4", "timepoint": "pre", "group": "periodontitis"},
    "GSM5320467_Post1": {"patient_id": "P1", "timepoint": "post", "group": "periodontitis"},
    "GSM5320468_Post2": {"patient_id": "P2", "timepoint": "post", "group": "periodontitis"},
    "GSM5320469_Post3": {"patient_id": "P3", "timepoint": "post", "group": "periodontitis"},
    "GSM5320470_Post4": {"patient_id": "P4", "timepoint": "post", "group": "periodontitis"},
}

MARKER_DICT = {
    "B": ["MS4A1", "CD79A", "CD79B", "CD74", "HLA-DRA"],
    "CD4T": ["CD3D", "CD3E", "IL7R", "LTB", "CCR7", "MAL"],
    "CD8T": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMK", "CCL5"],
    "Myeloid": ["LYZ", "S100A8", "S100A9", "FCN1", "CTSS", "LST1"],
    "NK": ["NKG7", "GNLY", "KLRD1", "PRF1", "GZMB", "FCGR3A"],
    "Platelet": ["PPBP", "PF4", "NRGN"],
    "RBC": ["HBA1", "HBA2", "HBB"],
    "pDC_DC": ["FCER1A", "CST3", "CLEC10A", "IRF7"],
    "Plasmablast": ["JCHAIN", "MZB1", "XBP1", "IGHG1"],
}
CORE_TYPES = {"B", "CD4T", "CD8T", "Myeloid", "NK"}


def sample_name_from_member(member_name: str) -> str:
    name = Path(member_name).name
    return name.replace("_count_matrix.csv.gz", "")


def add_qc_gene_flags(adata: ad.AnnData) -> None:
    gene_names = adata.var_names.astype(str).str.upper()
    adata.var["mt"] = gene_names.str.startswith("MT-")
    adata.var["ribo"] = gene_names.str.startswith(("RPS", "RPL"))
    hb_genes = {"HBA1", "HBA2", "HBB", "HBD", "HBE1", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ"}
    adata.var["hb"] = gene_names.isin(hb_genes)


def mad_threshold(values: np.ndarray, n_mads: float, side: str) -> float:
    values = np.asarray(values)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if side == "lower":
        return float(med - n_mads * mad)
    if side == "upper":
        return float(med + n_mads * mad)
    raise ValueError("side must be lower or upper")


def stream_count_csv_from_tar(
    raw_tar: Path,
    member_name: str,
    chunksize: int,
    dtype: np.dtype,
) -> ad.AnnData:
    t0 = time.time()
    sample_id = sample_name_from_member(member_name)
    print(f"[load] {sample_id}")

    gene_names: list[str] = []
    cell_names: pd.Index | None = None
    data_parts: list[np.ndarray] = []
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    row_offset = 0

    with tarfile.open(raw_tar, "r") as tar:
        extracted = tar.extractfile(member_name)
        if extracted is None:
            raise FileNotFoundError(member_name)
        with gzip.GzipFile(fileobj=extracted) as gz:
            reader = pd.read_csv(gz, chunksize=chunksize, low_memory=False)
            for chunk_id, chunk in enumerate(reader, start=1):
                if chunk.shape[1] < 2:
                    raise ValueError(f"{member_name} has no cell columns")
                if cell_names is None:
                    cell_names = pd.Index(chunk.columns[1:].astype(str))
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
                if chunk_id == 1 or chunk_id % 20 == 0:
                    nnz = int(sum(len(x) for x in data_parts))
                    print(f"  chunk={chunk_id:03d} genes={row_offset} nnz={nnz} elapsed={time.time() - t0:.1f}s")
                del chunk, vals, nz_r, nz_c
                gc.collect()

    if cell_names is None or row_offset == 0:
        raise ValueError(f"No matrix data read from {member_name}")
    if len(data_parts) == 0:
        raise ValueError(f"{member_name} contains no nonzero counts")

    X_gene_cell = sp.coo_matrix(
        (np.concatenate(data_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(row_offset, len(cell_names)),
        dtype=dtype,
    ).tocsr()
    X = X_gene_cell.T.tocsr()

    adata = ad.AnnData(X=X)
    adata.obs_names = pd.Index([f"{sample_id}_{bc}" for bc in cell_names.astype(str)])
    adata.var_names = pd.Index(gene_names).astype(str)
    adata.var_names_make_unique()
    adata.var["gene_symbol"] = adata.var_names.astype(str)
    adata.obs["barcode"] = cell_names.astype(str).values
    adata.obs["sample_id"] = sample_id
    for key, value in SAMPLE_INFO[sample_id].items():
        adata.obs[key] = value
    adata.obs["dataset"] = "GSE174609"
    adata.obs["batch_scvi"] = sample_id
    return adata


def filter_cells_samplewise(
    adata: ad.AnnData,
    min_genes_hard: int,
    min_counts_hard: int,
    mt_pct_hard: float,
    n_mads: float,
) -> ad.AnnData:
    sample_id = str(adata.obs["sample_id"].iloc[0])
    print(f"[qc] {sample_id}: before={adata.n_obs}")
    keep = (
        (adata.obs["n_genes_by_counts"] >= min_genes_hard)
        & (adata.obs["total_counts"] >= min_counts_hard)
        & (adata.obs["pct_counts_mt"] <= mt_pct_hard)
    )
    adata = adata[keep].copy()
    if adata.n_obs == 0:
        raise ValueError(f"{sample_id} has no cells after hard QC")

    ngenes = adata.obs["n_genes_by_counts"].to_numpy()
    ncounts = adata.obs["total_counts"].to_numpy()
    mtpct = adata.obs["pct_counts_mt"].to_numpy()
    keep = (
        (adata.obs["n_genes_by_counts"] >= max(min_genes_hard, mad_threshold(ngenes, n_mads, "lower")))
        & (adata.obs["n_genes_by_counts"] <= mad_threshold(ngenes, n_mads, "upper"))
        & (adata.obs["total_counts"] >= max(min_counts_hard, mad_threshold(ncounts, n_mads, "lower")))
        & (adata.obs["total_counts"] <= mad_threshold(ncounts, n_mads, "upper"))
        & (adata.obs["pct_counts_mt"] <= min(mt_pct_hard, mad_threshold(mtpct, n_mads, "upper")))
    )
    adata = adata[keep].copy()
    print(f"[qc] {sample_id}: after={adata.n_obs}")
    return adata


def run_scrublet_per_sample(adata: ad.AnnData, expected_doublet_rate: float) -> ad.AnnData:
    try:
        import scrublet as scr
    except ImportError as exc:
        raise ImportError("scrublet is required unless --skip-scrublet is set") from exc

    sample_id = str(adata.obs["sample_id"].iloc[0])
    print(f"[scrublet] {sample_id}")
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    counts = counts if sp.issparse(counts) else sp.csr_matrix(counts)
    scrub = scr.Scrublet(counts, expected_doublet_rate=expected_doublet_rate)
    doublet_scores, predicted_doublets = scrub.scrub_doublets()
    adata.obs["doublet_score"] = doublet_scores
    adata.obs["predicted_doublet"] = predicted_doublets.astype(bool)
    out = adata[~adata.obs["predicted_doublet"].values].copy()
    print(f"[scrublet] {sample_id}: removed={adata.n_obs - out.n_obs} remaining={out.n_obs}")
    return out


def preprocess_one_sample(args: argparse.Namespace, member_name: str, converted_dir: Path) -> ad.AnnData:
    sample_id = sample_name_from_member(member_name)
    raw_h5ad = converted_dir / f"{sample_id}_raw_counts.h5ad"
    if raw_h5ad.exists() and not args.force_reconvert:
        adata = ad.read_h5ad(raw_h5ad)
    else:
        adata = stream_count_csv_from_tar(args.raw_tar, member_name, args.chunksize, np.float32)
        adata.layers["counts"] = adata.X.copy()
        adata.write_h5ad(raw_h5ad)
    adata.uns["n_raw_cells"] = int(adata.n_obs)

    add_qc_gene_flags(adata)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=None, log1p=False)
    adata = filter_cells_samplewise(adata, args.min_genes, args.min_counts, args.max_pct_mt, args.n_mads)
    if args.skip_scrublet:
        adata.obs["doublet_score"] = np.nan
        adata.obs["predicted_doublet"] = False
    else:
        adata = run_scrublet_per_sample(adata, args.expected_doublet_rate)
    add_qc_gene_flags(adata)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=None, log1p=False)
    return adata


def annotate_major_cell_types(adata: ad.AnnData, cluster_key: str) -> None:
    valid = {k: [g for g in genes if g in adata.var_names] for k, genes in MARKER_DICT.items()}
    valid = {k: v for k, v in valid.items() if len(v) > 0}
    for label, genes in valid.items():
        sc.tl.score_genes(adata, genes, score_name=f"score_{label}", use_raw=False)

    score_cols = [f"score_{label}" for label in valid]
    cluster_scores = adata.obs.groupby(cluster_key, observed=True)[score_cols].mean()
    cluster_to_label = {}
    for cluster, row in cluster_scores.iterrows():
        best_col = str(row.idxmax())
        cluster_to_label[str(cluster)] = best_col.replace("score_", "")

    adata.obs["major_cell_type_manual"] = adata.obs[cluster_key].astype(str).map(cluster_to_label).astype("category")
    adata.obs["major_cell_type_core"] = (
        adata.obs["major_cell_type_manual"].astype(str).where(
            adata.obs["major_cell_type_manual"].astype(str).isin(CORE_TYPES),
            "exclude_round1",
        )
    ).astype("category")
    adata.uns["gse174609_marker_annotation"] = {
        "cluster_key": cluster_key,
        "cluster_to_label": cluster_to_label,
        "marker_genes_used": valid,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-tar", type=Path, default=RAW_TAR)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--chunksize", type=int, default=256)
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--min-counts", type=int, default=500)
    parser.add_argument("--max-pct-mt", type=float, default=20.0)
    parser.add_argument("--n-mads", type=float, default=3.0)
    parser.add_argument("--expected-doublet-rate", type=float, default=0.06)
    parser.add_argument("--skip-scrublet", action="store_true")
    parser.add_argument("--force-reconvert", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    converted_dir = args.out_dir / "converted_counts"
    converted_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.verbosity = 3

    with tarfile.open(args.raw_tar, "r") as tar:
        members = sorted(m.name for m in tar.getmembers() if m.name.endswith("_count_matrix.csv.gz"))
    expected = {f"{sample_id}_count_matrix.csv.gz" for sample_id in SAMPLE_INFO}
    found = {Path(m).name for m in members}
    missing = sorted(expected - found)
    if missing:
        raise FileNotFoundError(f"Missing expected raw members: {missing}")

    adatas = [preprocess_one_sample(args, member, converted_dir) for member in members]
    raw_cells = {str(a.obs["sample_id"].iloc[0]): int(a.uns.get("n_raw_cells", a.n_obs)) for a in adatas}

    print("[merge]")
    adata = ad.concat(adatas, axis=0, join="outer", merge="same", fill_value=0, index_unique=None)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=3000, batch_key="sample_id")
    adata_hvg = adata[:, adata.var["highly_variable"].values].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, svd_solver="arpack")
    sc.pp.neighbors(adata_hvg, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata_hvg)
    sc.tl.leiden(adata_hvg, resolution=0.5, key_added="leiden_r05")
    sc.tl.leiden(adata_hvg, resolution=1.0, key_added="leiden_r10")
    adata.obs["leiden_r05"] = adata_hvg.obs["leiden_r05"].copy()
    adata.obs["leiden_r10"] = adata_hvg.obs["leiden_r10"].copy()
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"].copy()
    adata.obsm["X_umap"] = adata_hvg.obsm["X_umap"].copy()

    print("[markers/annotation]")
    sc.tl.rank_genes_groups(adata, groupby="leiden_r05", method="wilcoxon", key_added="rank_genes_leiden_r05")
    annotate_major_cell_types(adata, "leiden_r05")

    valid_marker_dict = {k: [g for g in v if g in adata.var_names] for k, v in MARKER_DICT.items()}
    valid_marker_dict = {k: v for k, v in valid_marker_dict.items() if v}

    qc = {
        "n_raw_samples": len(raw_cells),
        "raw_cells_by_sample": raw_cells,
        "n_raw_cells_total": int(sum(raw_cells.values())),
        "n_cells_after_qc": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "timepoint_counts": adata.obs["timepoint"].astype(str).value_counts().to_dict(),
        "major_cell_type_core_counts": adata.obs["major_cell_type_core"].astype(str).value_counts().to_dict(),
        "sample_counts_after_qc": adata.obs["sample_id"].astype(str).value_counts().to_dict(),
    }
    with open(args.out_dir / "gse174609_preprocess_qc_summary.json", "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)

    output_h5ad = args.out_dir / "gse174609_preprocessed_annotated.h5ad"
    print(f"[write] {output_h5ad}")
    adata.write_h5ad(output_h5ad)


if __name__ == "__main__":
    main()
