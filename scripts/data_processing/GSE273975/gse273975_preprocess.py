import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scrublet as scr
from scipy import sparse
from pathlib import Path

sc.settings.verbosity = 3

DATA_ROOT = Path("data/GSE273975/gse273975_preproc")
OUT_ROOT = Path("data/GSE273975/gse273975_preprocessed_output")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


SAMPLE_INFO = {
    "GSM8440985_H1-Atx": {"patient_id": "H1", "timepoint": "pre"},
    "GSM8440986_H2-Atx": {"patient_id": "H2", "timepoint": "pre"},
    "GSM8440987_H1-Btx": {"patient_id": "H1", "timepoint": "post"},
    "GSM8440988_H2-Btx": {"patient_id": "H2", "timepoint": "post"},
}

def mad_threshold(values: np.ndarray, n_mads: float = 3.0, side: str = "lower") -> float:
    values = np.asarray(values)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if side == "lower":
        return med - n_mads * mad
    elif side == "upper":
        return med + n_mads * mad
    else:
        raise ValueError("side must be 'lower' or 'upper'")

def load_one_sample(sample_name: str, sample_dir: Path) -> ad.AnnData:
    print(f"Loading {sample_name} from {sample_dir}")
    
    prefix = ""
    adata = sc.read_mtx(sample_dir / f'{prefix}matrix.mtx.gz').T
    
    genes = pd.read_csv(sample_dir / f'{prefix}features.tsv.gz', header=None, sep='\t')
    adata.var_names = genes[1].values
    adata.var['gene_ids'] = genes[0].values
    
    barcodes = pd.read_csv(sample_dir / f'{prefix}barcodes.tsv.gz', header=None)
    adata.obs_names = barcodes[0].values
    
    adata.var_names_make_unique()
    adata.obs["sample_id"] = sample_name
    adata.obs["patient_id"] = SAMPLE_INFO[sample_name]["patient_id"]
    adata.obs["timepoint"] = SAMPLE_INFO[sample_name]["timepoint"]
    return adata

def add_qc_gene_flags(adata: ad.AnnData) -> None:
    gene_names = adata.var_names.str.upper()
    adata.var["mt"] = gene_names.str.startswith("MT-")
    adata.var["ribo"] = gene_names.str.startswith(("RPS", "RPL"))
    hb_genes = {"HBA1", "HBA2", "HBB", "HBD", "HBE1", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ"}
    adata.var["hb"] = gene_names.isin(hb_genes)

def compute_qc_metrics(adata: ad.AnnData) -> None:
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        inplace=True,
        percent_top=None,
        log1p=False,
    )

def filter_cells_samplewise(
    adata: ad.AnnData,
    min_genes_hard: int = 200,
    min_counts_hard: int = 500,
    mt_pct_hard: float = 20.0,
    n_mads: float = 3.0,
) -> ad.AnnData:
    sample_name = adata.obs["sample_id"].iloc[0]
    print(f"\n[QC] Processing sample: {sample_name}")
    print(f"Before QC: {adata.n_obs} cells")

    keep = (
        (adata.obs["n_genes_by_counts"] >= min_genes_hard)
        & (adata.obs["total_counts"] >= min_counts_hard)
        & (adata.obs["pct_counts_mt"] <= mt_pct_hard)
    )
    adata = adata[keep].copy()

    ngenes = adata.obs["n_genes_by_counts"].values
    ncounts = adata.obs["total_counts"].values
    mtpct = adata.obs["pct_counts_mt"].values

    lower_ngenes = max(min_genes_hard, mad_threshold(ngenes, n_mads, "lower"))
    upper_ngenes = mad_threshold(ngenes, n_mads, "upper")
    lower_ncounts = max(min_counts_hard, mad_threshold(ncounts, n_mads, "lower"))
    upper_ncounts = mad_threshold(ncounts, n_mads, "upper")
    upper_mtpct = min(mt_pct_hard, mad_threshold(mtpct, n_mads, "upper"))

    keep = (
        (adata.obs["n_genes_by_counts"] >= lower_ngenes)
        & (adata.obs["n_genes_by_counts"] <= upper_ngenes)
        & (adata.obs["total_counts"] >= lower_ncounts)
        & (adata.obs["total_counts"] <= upper_ncounts)
        & (adata.obs["pct_counts_mt"] <= upper_mtpct)
    )
    adata = adata[keep].copy()
    print(f"After QC: {adata.n_obs} cells")
    return adata

def run_scrublet_per_sample(adata: ad.AnnData, expected_doublet_rate: float = 0.06) -> ad.AnnData:
    sample_name = adata.obs["sample_id"].iloc[0]
    print(f"\n[Doublet] Running Scrublet for sample: {sample_name}")

    counts_matrix = adata.X
    if not sparse.issparse(counts_matrix):
        counts_matrix = sparse.csr_matrix(counts_matrix)

    scrub = scr.Scrublet(counts_matrix, expected_doublet_rate=expected_doublet_rate)
    doublet_scores, predicted_doublets = scrub.scrub_doublets()

    adata.obs["doublet_score"] = doublet_scores
    adata.obs["predicted_doublet"] = predicted_doublets.astype(bool)

    before = adata.n_obs
    adata = adata[~adata.obs["predicted_doublet"]].copy()
    after = adata.n_obs

    print(f"Removed doublets: {before - after}")
    print(f"Remaining cells: {after}")
    return adata

def preprocess_one_sample(sample_name: str, sample_dir: Path) -> ad.AnnData:
    adata = load_one_sample(sample_name, sample_dir)
    adata.layers["counts"] = adata.X.copy()
    add_qc_gene_flags(adata)
    compute_qc_metrics(adata)

    
    adata = filter_cells_samplewise(adata)
    adata = run_scrublet_per_sample(adata)

    add_qc_gene_flags(adata)
    compute_qc_metrics(adata)


    return adata

def main():
    print("=== GSE273975 Preprocessing Pipeline ===")
    
    adatas = []
    for sample_name in SAMPLE_INFO:
        sample_dir = DATA_ROOT / sample_name
        if sample_dir.exists():
            adata_sample = preprocess_one_sample(sample_name, sample_dir)
            adatas.append(adata_sample)
        else:
            print(f"Directory {sample_dir} not found!")

    print("\n[Merging Samples]")
    adata = ad.concat(
        adatas, axis=0, join="outer", label="batch", 
        keys=[a.obs["sample_id"].iloc[0] for a in adatas], fill_value=0, index_unique="-"
    )
    print(adata)

    print("\n[Normalization & HVG]")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=3000, batch_key="sample_id")
    
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, svd_solver="arpack")
    sc.pp.neighbors(adata_hvg, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata_hvg)

    print("\n[Clustering]")
    sc.tl.leiden(adata_hvg, resolution=0.5, key_added="leiden_r05")
    sc.tl.leiden(adata_hvg, resolution=1.0, key_added="leiden_r10")

    print("\n[Finding Markers on Full Log-Normalized Data]")
    adata.obs["leiden_r05"] = adata_hvg.obs["leiden_r05"].copy()
    adata.obs["leiden_r10"] = adata_hvg.obs["leiden_r10"].copy()
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"].copy()
    adata.obsm["X_umap"] = adata_hvg.obsm["X_umap"].copy()

    sc.tl.rank_genes_groups(
        adata,
        groupby="leiden_r05",
        method="wilcoxon",
        key_added="rank_genes_leiden_r05_full"
    )

    print("\n[Cluster-level QC]")
    cluster_qc = (
        adata.obs
        .groupby("leiden_r05", observed=True)
        .agg(
            n_cells=("leiden_r05", "size"),
            median_genes=("n_genes_by_counts", "median"),
            median_counts=("total_counts", "median"),
            median_pct_mt=("pct_counts_mt", "median"),
            median_pct_hb=("pct_counts_hb", "median"),
            mean_doublet_score=("doublet_score", "mean"),
        )
    )
    print(cluster_qc)
    cluster_qc.to_csv(OUT_ROOT / "cluster_qc_r05.csv")
    marker_dict = {
        "Myeloid": ["LYZ", "FCN1", "CTSS", "S100A8", "SAT1"],
        "CD4T": ["IL7R", "LTB", "MALAT1", "MTCYB"],
        "CD8T": ["CD3D", "CD3E", "TRBC1", "TRBC2", "CD8A", "CD8B"],
        "NK": ["KLRD1", "NCR1", "FCER1G", "TYROBP", "NKG7", "GNLY"],
        "Cytotoxic": ["CCL5", "GZMK", "GZMB", "FCGR3A"],
        "B": ["MS4A1", "CD79A", "CD74", "HLA-DRA"],
        "Platelet": ["PPBP", "PF4", "NRGN"],
        "RBC": ["HBA1", "HBA2", "HBB"],
        "pDC_DC": ["FCER1A", "CST3", "CLEC10A", "GZMB", "IRF7"],
        "Plasmablast": ["JCHAIN", "MZB1", "XBP1", "IGHG1", "IGKC"],
    }
    
    valid_marker_dict = {}
    for k, v in marker_dict.items():
        valid_genes = [g for g in v if g in adata.var_names]
        if valid_genes:
            valid_marker_dict[k] = valid_genes
            
    

    print("\n[Annotating Cell Types]")
    manual_mapping = {
        "0": "Myeloid",
        "1": "CD4T",
        "2": "CD8T",
        "3": "NK",
        "4": "CD4T",
        "5": "B",
        "6": "CD8T",
        "7": "Uncertain",
        "8": "Myeloid",
        "9": "CD4T",
        "10": "Platelet",
        "11": "pDC_DC",
        "12": "Plasmablast"
    }
    adata.obs["major_cell_type_manual"] = adata.obs["leiden_r05"].map(manual_mapping).astype("category")
    
    core_mapping = {
        "0": "Myeloid",
        "1": "CD4T",
        "2": "CD8T",
        "3": "NK",
        "4": "CD4T",
        "5": "B",
        "6": "CD8T",
        "7": "exclude_round1",
        "8": "Myeloid",
        "9": "CD4T",
        "10": "exclude_round1",
        "11": "exclude_round1",
        "12": "exclude_round1"
    }
    adata.obs["major_cell_type_core"] = adata.obs["leiden_r05"].map(core_mapping).astype("category")
    

    print(f"\n[Saving Results to {OUT_ROOT}]")
    output_h5ad = OUT_ROOT / "gse273975_preprocessed_annotated.h5ad"
    adata.write_h5ad(output_h5ad)
    print(f"Successfully saved to {output_h5ad}")

if __name__ == "__main__":
    main()
