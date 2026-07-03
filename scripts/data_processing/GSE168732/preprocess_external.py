#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tarfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp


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


GSE168732_SAMPLE_RE = re.compile(r"^(GSM\d+)_(P\d+|H\d+)_(before|after|health)_matrix\.mtx\.gz$")
GSE226598_H5_RE = re.compile(r"^(GSM\d+)_(.+)_raw_feature_bc_matrix\.h5$")
EGEAD635_H5_RE = re.compile(r"^(HD\d+|MPA\d+_\d+)\.h5$")


def add_qc_gene_flags(adata: ad.AnnData) -> None:
    genes = pd.Index(adata.var_names.astype(str).str.upper())
    adata.var["mt"] = genes.str.startswith("MT-")
    adata.var["ribo"] = genes.str.startswith(("RPS", "RPL"))
    hb_genes = {"HBA1", "HBA2", "HBB", "HBD", "HBE1", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ"}
    adata.var["hb"] = genes.isin(hb_genes)


def mad_threshold(values: np.ndarray, n_mads: float, side: str) -> float:
    values = np.asarray(values)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if side == "lower":
        return float(med - n_mads * mad)
    if side == "upper":
        return float(med + n_mads * mad)
    raise ValueError("side must be lower or upper")


def sample_meta_from_gse168732(sample_id: str) -> dict[str, str]:
    parts = sample_id.split("_")
    if len(parts) != 3:
        raise ValueError(f"Unexpected GSE168732 sample_id: {sample_id}")
    _, patient_id, stage = parts
    timepoint = {"before": "pre", "after": "post", "health": "control"}[stage]
    return {
        "dataset": "GSE168732",
        "sample_id": sample_id,
        "patient_id": patient_id,
        "timepoint": timepoint,
        "group": "healthy_control" if timepoint == "control" else "kawasaki_disease",
        "treatment_group": "IVIG" if timepoint == "post" else "none",
        "batch_scvi": sample_id,
    }


def sample_meta_from_gse226598(path: Path) -> dict[str, str]:
    match = GSE226598_H5_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected GSE226598 h5 name: {path.name}")
    _, label = match.groups()
    if label.startswith("C"):
        patient_id, timepoint, group, treatment = label, "control", "healthy_control", "none"
    else:
        patient = re.match(r"^(P\d+)_STING", label)
        if patient is None:
            raise ValueError(f"Cannot parse patient from {label}")
        patient_id = patient.group(1)
        timepoint = "post" if "_T" in label else "pre"
        group = "SAVI"
        treatment = "JAK-inhib" if timepoint == "post" else "none"
    sample_id = path.name.replace("_raw_feature_bc_matrix.h5", "")
    return {
        "dataset": "GSE226598",
        "sample_id": sample_id,
        "patient_id": patient_id,
        "timepoint": timepoint,
        "group": group,
        "treatment_group": treatment,
        "batch_scvi": sample_id,
    }


def sample_meta_from_egead635(path: Path) -> dict[str, str]:
    match = EGEAD635_H5_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected E-GEAD-635 h5 name: {path.name}")
    label = match.group(1)
    if label.startswith("HD"):
        patient_id, timepoint, group, treatment = label, "control", "healthy_control", "none"
    else:
        patient_part, visit = label.split("_", 1)
        patient_id = patient_part.replace("MPA", "P")
        timepoint = "post" if visit == "2" else "pre"
        group = "MPA"
        treatment = "immunosuppression_sensitivity" if timepoint == "post" else "none"
    return {
        "dataset": "E-GEAD-635",
        "sample_id": label,
        "patient_id": patient_id,
        "timepoint": timepoint,
        "group": group,
        "treatment_group": treatment,
        "batch_scvi": label,
    }


def extract_standard_10x_from_tar(raw_tar: Path, work_dir: Path, force: bool = False) -> list[Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(raw_tar, "r") as tar:
        names = tar.getnames()
        matrix_names = [n for n in names if Path(n).name.endswith("_matrix.mtx.gz")]
        sample_ids = []
        for name in matrix_names:
            base = Path(name).name
            match = GSE168732_SAMPLE_RE.match(base)
            if match is None:
                continue
            gsm, patient, stage = match.groups()
            sample_id = f"{gsm}_{patient}_{stage}"
            sample_ids.append(sample_id)
            sample_dir = work_dir / sample_id
            done = sample_dir / ".extract_complete"
            if done.exists() and not force:
                continue
            if sample_dir.exists():
                shutil.rmtree(sample_dir)
            sample_dir.mkdir(parents=True)
            for suffix, out_name in [
                ("matrix.mtx.gz", "matrix.mtx.gz"),
                ("features.tsv.gz", "features.tsv.gz"),
                ("barcodes.tsv.gz", "barcodes.tsv.gz"),
            ]:
                member_name = f"{sample_id}_{suffix}"
                member = tar.getmember(member_name)
                with tar.extractfile(member) as src, open(sample_dir / out_name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            done.write_text("ok\n", encoding="utf-8")
    return sorted(work_dir / sid for sid in sample_ids)


def read_one_10x_dir(sample_dir: Path) -> ad.AnnData:
    sample_id = sample_dir.name
    adata = sc.read_10x_mtx(sample_dir, var_names="gene_symbols", make_unique=True, cache=False)
    adata.obs_names = pd.Index([f"{sample_id}_{bc}" for bc in adata.obs_names.astype(str)])
    adata.var_names_make_unique()
    adata.var["gene_symbol"] = adata.var_names.astype(str)
    for key, value in sample_meta_from_gse168732(sample_id).items():
        adata.obs[key] = value
    return adata


def read_one_10x_h5(path: Path) -> ad.AnnData:
    adata = sc.read_10x_h5(path, gex_only=True)
    sample_id = path.name.replace("_raw_feature_bc_matrix.h5", "")
    if path.name.endswith(".h5") and not path.name.endswith("_raw_feature_bc_matrix.h5"):
        sample_id = path.stem
    adata.obs_names = pd.Index([f"{sample_id}_{bc}" for bc in adata.obs_names.astype(str)])
    adata.var_names_make_unique()
    adata.var["gene_symbol"] = adata.var_names.astype(str)
    if EGEAD635_H5_RE.match(path.name):
        meta = sample_meta_from_egead635(path)
    else:
        meta = sample_meta_from_gse226598(path)
    for key, value in meta.items():
        adata.obs[key] = value
    return adata


def filter_cells_samplewise(
    adata: ad.AnnData,
    min_genes: int,
    min_counts: int,
    max_pct_mt: float,
    n_mads: float,
) -> tuple[ad.AnnData, dict[str, int]]:
    sample_id = str(adata.obs["sample_id"].iloc[0])
    before = int(adata.n_obs)
    add_qc_gene_flags(adata)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=None, log1p=False)
    keep = (
        (adata.obs["n_genes_by_counts"] >= min_genes)
        & (adata.obs["total_counts"] >= min_counts)
        & (adata.obs["pct_counts_mt"] <= max_pct_mt)
    ).values
    adata = adata[keep].copy()
    after_hard = int(adata.n_obs)
    if after_hard == 0:
        raise ValueError(f"{sample_id} has no cells after hard QC")

    n_genes = adata.obs["n_genes_by_counts"].to_numpy()
    n_counts = adata.obs["total_counts"].to_numpy()
    mt_pct = adata.obs["pct_counts_mt"].to_numpy()
    lower_n_genes = max(float(min_genes), mad_threshold(n_genes, n_mads, "lower"))
    upper_n_genes = mad_threshold(n_genes, n_mads, "upper")
    lower_counts = max(float(min_counts), mad_threshold(n_counts, n_mads, "lower"))
    upper_counts = mad_threshold(n_counts, n_mads, "upper")
    upper_mt_pct = min(float(max_pct_mt), mad_threshold(mt_pct, n_mads, "upper"))

    keep = (
        (adata.obs["n_genes_by_counts"] >= lower_n_genes)
        & (adata.obs["n_genes_by_counts"] <= upper_n_genes)
        & (adata.obs["total_counts"] >= lower_counts)
        & (adata.obs["total_counts"] <= upper_counts)
        & (adata.obs["pct_counts_mt"] <= upper_mt_pct)
    ).values
    out = adata[keep].copy()
    if out.n_obs == 0:
        raise ValueError(f"{sample_id} has no cells after MAD QC")
    return out, {
        "raw_cells": before,
        "cells_after_hard_qc": after_hard,
        "cells_after_mad_qc": int(out.n_obs),
        "mad_thresholds": {
            "n_genes_by_counts_lower": lower_n_genes,
            "n_genes_by_counts_upper": upper_n_genes,
            "total_counts_lower": lower_counts,
            "total_counts_upper": upper_counts,
            "pct_counts_mt_upper": upper_mt_pct,
        },
    }


def run_scrublet_for_sample(adata: ad.AnnData, expected_doublet_rate: float) -> ad.AnnData:
    sample_id = str(adata.obs["sample_id"].iloc[0])
    try:
        return run_scrublet_per_sample(adata, expected_doublet_rate)
    except Exception as exc:
        raise RuntimeError(f"Scrublet failed for sample {sample_id}: {exc}") from exc


def run_scrublet_per_sample(adata: ad.AnnData, expected_doublet_rate: float) -> ad.AnnData:
    import scrublet as scr

    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    counts = counts if sp.issparse(counts) else sp.csr_matrix(counts)
    scrub = scr.Scrublet(counts, expected_doublet_rate=expected_doublet_rate)
    scores, calls = scrub.scrub_doublets()
    adata.obs["doublet_score"] = scores
    adata.obs["predicted_doublet"] = calls.astype(bool)
    return adata[~adata.obs["predicted_doublet"].values].copy()


def annotate_major_cell_types(adata: ad.AnnData, cluster_key: str) -> None:
    valid = {label: [g for g in genes if g in adata.var_names] for label, genes in MARKER_DICT.items()}
    valid = {label: genes for label, genes in valid.items() if genes}
    for label, genes in valid.items():
        sc.tl.score_genes(adata, genes, score_name=f"score_{label}", use_raw=False)
    score_cols = [f"score_{label}" for label in valid]
    cluster_scores = adata.obs.groupby(cluster_key, observed=True)[score_cols].mean()
    cluster_to_label = {
        str(cluster): str(row.idxmax()).replace("score_", "")
        for cluster, row in cluster_scores.iterrows()
    }
    adata.obs["major_cell_type_manual"] = adata.obs[cluster_key].astype(str).map(cluster_to_label).astype("category")
    adata.obs["major_cell_type_core"] = (
        adata.obs["major_cell_type_manual"]
        .astype(str)
        .where(adata.obs["major_cell_type_manual"].astype(str).isin(CORE_TYPES), "exclude_round1")
        .astype("category")
    )
    adata.uns["marker_annotation"] = {
        "cluster_key": cluster_key,
        "cluster_to_label": cluster_to_label,
        "marker_genes_used": valid,
    }


def load_samples(args: argparse.Namespace) -> tuple[list[ad.AnnData], dict[str, dict[str, int]]]:
    qc_by_sample: dict[str, dict[str, int]] = {}
    adatas: list[ad.AnnData] = []
    if args.dataset == "GSE168732":
        sample_dirs = extract_standard_10x_from_tar(args.raw_tar, args.extracted_dir, force=args.force_extract)
        for sample_dir in sample_dirs:
            adata = read_one_10x_dir(sample_dir)
            sample_id = str(adata.obs["sample_id"].iloc[0])
            adata.layers["counts"] = adata.X.copy()
            adata, qc = filter_cells_samplewise(
                adata,
                args.min_genes,
                args.min_counts,
                args.max_pct_mt,
                args.n_mads,
            )
            if args.run_scrublet:
                before = adata.n_obs
                adata = run_scrublet_for_sample(adata, args.expected_doublet_rate)
                qc["cells_after_scrublet"] = int(adata.n_obs)
                qc["doublets_removed"] = int(before - adata.n_obs)
            else:
                adata.obs["doublet_score"] = np.nan
                adata.obs["predicted_doublet"] = False
            add_qc_gene_flags(adata)
            sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=None, log1p=False)
            qc_by_sample[sample_id] = qc
            adatas.append(adata)
    elif args.dataset in {"GSE226598", "E-GEAD-635"}:
        pattern = "*_raw_feature_bc_matrix.h5" if args.dataset == "GSE226598" else "*.h5"
        h5_files = sorted(args.h5_dir.glob(pattern))
        if not h5_files:
            raise FileNotFoundError(f"No 10x h5 files found under {args.h5_dir}")
        for h5 in h5_files:
            adata = read_one_10x_h5(h5)
            sample_id = str(adata.obs["sample_id"].iloc[0])
            if args.strict_gse226598 and not (
                adata.obs["timepoint"].iloc[0] == "control"
                or adata.obs["patient_id"].iloc[0] in {"P1", "P2", "P4", "P6"}
            ):
                continue
            if args.strict_gse226598 and sample_id.endswith("_T2"):
                continue
            if args.strict_egead635 and not (
                adata.obs["timepoint"].iloc[0] == "control"
                or adata.obs["patient_id"].iloc[0] in {"P1", "P3", "P5"}
            ):
                continue
            adata.layers["counts"] = adata.X.copy()
            adata, qc = filter_cells_samplewise(
                adata,
                args.min_genes,
                args.min_counts,
                args.max_pct_mt,
                args.n_mads,
            )
            if args.run_scrublet:
                before = adata.n_obs
                adata = run_scrublet_for_sample(adata, args.expected_doublet_rate)
                qc["cells_after_scrublet"] = int(adata.n_obs)
                qc["doublets_removed"] = int(before - adata.n_obs)
            else:
                adata.obs["doublet_score"] = np.nan
                adata.obs["predicted_doublet"] = False
            add_qc_gene_flags(adata)
            sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=None, log1p=False)
            qc_by_sample[sample_id] = qc
            adatas.append(adata)
    else:
        raise KeyError(args.dataset)
    if not adatas:
        raise ValueError("No samples loaded after filtering.")
    return adatas, qc_by_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["GSE168732", "GSE226598", "E-GEAD-635"], required=True)
    parser.add_argument("--raw-tar", type=Path, default=None)
    parser.add_argument("--h5-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--extracted-dir", type=Path, default=None)
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--min-counts", type=int, default=500)
    parser.add_argument("--max-pct-mt", type=float, default=20.0)
    parser.add_argument("--n-mads", type=float, default=3.0)
    parser.add_argument("--run-scrublet", action="store_true")
    parser.add_argument("--expected-doublet-rate", type=float, default=0.06)
    parser.add_argument("--strict-gse226598", action="store_true")
    parser.add_argument("--strict-egead635", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--n-top-genes", type=int, default=3000)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--leiden-resolution", type=float, default=0.5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    if args.extracted_dir is None:
        args.extracted_dir = args.out_dir / "extracted_10x"
    sc.settings.figdir = str(args.fig_dir)
    sc.settings.verbosity = 2

    adatas, qc_by_sample = load_samples(args)
    adata = ad.concat(adatas, axis=0, join="outer", merge="same", fill_value=0, index_unique=None)
    adata.layers["counts"] = adata.X.copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=args.n_top_genes, batch_key="sample_id")
    adata_hvg = adata[:, adata.var["highly_variable"].values].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, svd_solver="arpack")
    sc.pp.neighbors(adata_hvg, n_neighbors=15, n_pcs=min(args.n_pcs, adata_hvg.obsm["X_pca"].shape[1]))
    sc.tl.umap(adata_hvg)
    cluster_keys: list[str] = []
    for resolution in sorted({0.5, 1.0, args.leiden_resolution}):
        key = f"leiden_r{str(resolution).replace('.', '')}"
        sc.tl.leiden(adata_hvg, resolution=resolution, key_added=key)
        adata.obs[key] = adata_hvg.obs[key].copy()
        cluster_keys.append(key)
    cluster_key = f"leiden_r{str(args.leiden_resolution).replace('.', '')}"
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"].copy()
    adata.obsm["X_umap"] = adata_hvg.obsm["X_umap"].copy()

    annotate_major_cell_types(adata, cluster_key)
    sc.tl.rank_genes_groups(adata, groupby=cluster_key, method="wilcoxon", key_added=f"rank_genes_{cluster_key}")

    sc.pl.umap(adata, color=["sample_id", "timepoint", "major_cell_type_core"], show=False, save=f"_{args.dataset}_annotated.png")
    valid_markers = {k: [g for g in v if g in adata.var_names] for k, v in MARKER_DICT.items()}
    valid_markers = {k: v for k, v in valid_markers.items() if v}
    sc.pl.dotplot(adata, valid_markers, groupby=cluster_key, standard_scale="var", show=False, save=f"_{args.dataset}_canonical_markers.png")

    qc = {
        "dataset": args.dataset,
        "n_samples": int(adata.obs["sample_id"].nunique()),
        "n_cells_after_qc": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "preprocessing_contract": "old_external",
        "qc_parameters": {
            "min_genes": args.min_genes,
            "min_counts": args.min_counts,
            "max_pct_mt": args.max_pct_mt,
            "n_mads": args.n_mads,
            "expected_doublet_rate": args.expected_doublet_rate,
            "mad_filter": True,
        },
        "hard_qc": {
            "min_genes": args.min_genes,
            "min_counts": args.min_counts,
            "max_pct_mt": args.max_pct_mt,
        },
        "mad_qc": {"n_mads": args.n_mads},
        "scrublet_run": bool(args.run_scrublet),
        "strict_gse226598": bool(args.strict_gse226598),
        "strict_egead635": bool(args.strict_egead635),
        "leiden_keys": cluster_keys,
        "sample_qc": qc_by_sample,
        "timepoint_counts": adata.obs["timepoint"].astype(str).value_counts().to_dict(),
        "major_cell_type_core_counts": adata.obs["major_cell_type_core"].astype(str).value_counts().to_dict(),
        "sample_counts_after_qc": adata.obs["sample_id"].astype(str).value_counts().to_dict(),
    }
    with open(args.out_dir / f"{args.dataset.lower()}_preprocess_qc_summary.json", "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)

    out_h5ad = args.out_dir / f"{args.dataset.lower()}_preprocessed_annotated.h5ad"
    adata.write_h5ad(out_h5ad)
    print(f"Saved {out_h5ad}")


if __name__ == "__main__":
    main()
