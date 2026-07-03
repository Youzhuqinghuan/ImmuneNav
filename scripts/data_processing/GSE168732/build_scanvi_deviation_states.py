#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tcm-mplconfig")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/tcm-numba-cache")

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import rankdata
from sklearn.decomposition import PCA

from common import (
    DATASET_RULES,
    DATASETS,
    RESOURCES_DIR,
    apply_dataset_pair_filters,
    assert_temp_path,
    deviation_dir,
    mapping_input_dir,
    reference_mapping_dir,
    setup_logging,
    write_json,
)


CELL_TYPES = ["B", "CD4T", "CD8T", "Myeloid", "NK"]
SCANVI_OBS_COLS = ["pred_label", "pred_confidence", "scanvi_label"]


def get_counts(adata: ad.AnnData):
    return adata.layers["counts"] if "counts" in adata.layers else adata.X


def sum_rows(X):
    return np.asarray(X.sum(axis=0)).ravel()


def logcpm(count_vec: np.ndarray, target_sum: float = 1e6) -> tuple[np.ndarray, float]:
    lib = float(count_vec.sum())
    if lib <= 0:
        return np.zeros_like(count_vec, dtype=np.float32), 0.0
    return np.log1p(count_vec / lib * target_sum).astype(np.float32), lib


def aggregate_pseudobulk(adata: ad.AnnData, group_cols: list[str], celltype_col: str, keep_types: list[str], min_cells: int) -> ad.AnnData:
    X = get_counts(adata)
    obs = adata.obs.copy()
    rows, count_mats, expr_mats = [], [], []
    for keys, idx in obs.groupby(group_cols, observed=True).indices.items():
        if not isinstance(keys, tuple):
            keys = (keys,)
        sub = obs.iloc[idx]
        cell_type = str(sub[celltype_col].iloc[0])
        if cell_type not in keep_types or len(idx) < min_cells:
            continue
        counts_vec = sum_rows(X[idx])
        expr_vec, lib_size = logcpm(counts_vec)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["cell_type"] = cell_type
        row["n_cells"] = int(len(idx))
        row["lib_size"] = float(lib_size)
        rows.append(row)
        count_mats.append(counts_vec.astype(np.float32))
        expr_mats.append(expr_vec)
    if not rows:
        raise ValueError(f"No pseudobulk groups passed min_cells={min_cells}")
    pb = ad.AnnData(X=np.vstack(expr_mats).astype(np.float32), obs=pd.DataFrame(rows), var=adata.var.copy())
    pb.layers["counts"] = np.vstack(count_mats).astype(np.float32)
    return pb


def rank_signed_from_delta(delta_vec: np.ndarray, match_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(delta_vec, dtype=np.float32)
    delta_match = delta_vec[match_mask]
    if len(delta_match) > 1:
        r = rankdata(delta_match, method="average")
        out[match_mask] = (2 * (r - 1) / (len(delta_match) - 1) - 1).astype(np.float32)
    return out


def read_gmt_as_decoupler_net(gmt_path: Path, min_size: int = 10, max_size: int = 5000, prefix: str = "HALLMARK__") -> pd.DataFrame:
    rows = []
    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = str(parts[0]).strip()
            genes = list(dict.fromkeys(g.strip() for g in parts[2:] if str(g).strip()))
            if min_size <= len(genes) <= max_size:
                rows.extend({"source": f"{prefix}{term}", "target": g, "weight": 1.0} for g in genes)
    if not rows:
        raise ValueError(f"No usable gene sets parsed from {gmt_path}")
    return pd.DataFrame(rows)


def compute_activity_matrix_from_net(adata_pb: ad.AnnData, net: pd.DataFrame, *, source: str, target: str, weight: str, method: str) -> pd.DataFrame:
    import decoupler as dc

    common_targets = np.intersect1d(adata_pb.var_names.astype(str), net[target].astype(str).unique())
    if len(common_targets) == 0:
        raise ValueError(f"No overlapping targets found for network with {net[source].nunique()} sources")
    work = adata_pb[:, common_targets].copy()
    if method == "mlm":
        dc.run_mlm(work, net, source=source, target=target, weight=weight, use_raw=False, verbose=False)
    elif method == "ulm":
        dc.run_ulm(work, net, source=source, target=target, weight=weight, use_raw=False, verbose=False)
    else:
        raise KeyError(method)
    acts = dc.get_acts(work, obsm_key=f"{method}_estimate")
    return pd.DataFrame(acts.X, index=acts.obs_names, columns=acts.var_names)


def compute_combined_pathway_activities(healthy_pb: ad.AnnData, query_pb: ad.AnnData, progeny_path: Path, hallmark_gmt: Path | None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    mats_h, mats_q = [], []
    meta: dict[str, list[str]] = {}
    progeny = pd.read_csv(progeny_path).copy()
    progeny["source"] = progeny["source"].astype(str).map(lambda x: f"PROGENY__{x}")
    mats_h.append(compute_activity_matrix_from_net(healthy_pb, progeny, source="source", target="target", weight="weight", method="mlm"))
    mats_q.append(compute_activity_matrix_from_net(query_pb, progeny, source="source", target="target", weight="weight", method="mlm"))
    meta["progeny"] = sorted(progeny["source"].astype(str).unique().tolist())
    if hallmark_gmt is not None and hallmark_gmt.exists():
        hallmark = read_gmt_as_decoupler_net(hallmark_gmt, prefix="HALLMARK__")
        mats_h.append(compute_activity_matrix_from_net(healthy_pb, hallmark, source="source", target="target", weight="weight", method="ulm"))
        mats_q.append(compute_activity_matrix_from_net(query_pb, hallmark, source="source", target="target", weight="weight", method="ulm"))
        meta["hallmark"] = sorted(hallmark["source"].astype(str).unique().tolist())
    else:
        meta["hallmark"] = []
    healthy_path = pd.concat(mats_h, axis=1)
    query_path = pd.concat(mats_q, axis=1)
    common_paths = healthy_path.columns.intersection(query_path.columns)
    meta["pathway_names"] = list(map(str, common_paths.tolist()))
    return healthy_path[common_paths].copy(), query_path[common_paths].copy(), meta


def load_query_with_scanvi_labels(query_counts_path: Path, mapped_obs_path: Path, full_query_path: Path | None, logger) -> ad.AnnData:
    query = None
    if full_query_path is not None and full_query_path.exists():
        candidate = sc.read_h5ad(full_query_path)
        if candidate.n_vars > 0:
            query = candidate
            logger.info("loaded full mapped query h5ad: %s", full_query_path)
        else:
            logger.info("mapped query h5ad is light with zero vars; using counts h5ad plus sidecar obs")
    if query is None:
        if not query_counts_path.exists():
            raise FileNotFoundError(query_counts_path)
        if not mapped_obs_path.exists():
            raise FileNotFoundError(mapped_obs_path)
        query = sc.read_h5ad(query_counts_path)
        mapped_obs = pd.read_parquet(mapped_obs_path)
        if query.n_obs != len(mapped_obs):
            raise ValueError(f"Query counts and mapped obs have different number of cells: {query.n_obs} vs {len(mapped_obs)}")
        if not query.obs_names.isin(mapped_obs.index).all():
            raise ValueError("Some query cells are missing from mapped obs parquet.")
        mapped_obs = mapped_obs.loc[query.obs_names].copy()
        cols = [c for c in mapped_obs.columns if c in SCANVI_OBS_COLS or c.startswith("prob_")]
        query.obs = query.obs.join(mapped_obs[cols], how="left", rsuffix="_scanvi")
    if "pred_label" not in query.obs.columns:
        raise ValueError("Mapped query is missing obs['pred_label']; marker labels are not accepted for same-flow states.")
    if query.obs["pred_label"].isna().any():
        raise ValueError("Mapped query contains missing pred_label values.")
    if "counts" not in query.layers:
        query.layers["counts"] = query.X.copy()
    return query


def parse_pair_config(path: Path | None, dataset: str) -> dict:
    rules = dict(DATASET_RULES[dataset])
    if path is None:
        return rules
    with open(path, "r", encoding="utf-8") as f:
        user_rules = json.load(f)
    rules.update(user_rules.get(dataset, user_rules))
    return rules


def select_pair_indices(dev: ad.AnnData, patient_id: str, cell_type: str, *, allow_duplicate_timepoints: bool) -> tuple[int, int] | None:
    sub_idx = np.where((dev.obs["patient_id"].astype(str) == patient_id) & (dev.obs["cell_type"].astype(str) == cell_type))[0]
    if len(sub_idx) == 0:
        return None
    sub_obs = dev.obs.iloc[sub_idx].copy()
    pre = sub_idx[np.where(sub_obs["timepoint"].astype(str).values == "pre")[0]]
    post = sub_idx[np.where(sub_obs["timepoint"].astype(str).values == "post")[0]]
    if len(pre) == 0 or len(post) == 0:
        return None
    if len(pre) != 1 or len(post) != 1:
        if not allow_duplicate_timepoints:
            raise ValueError(f"Duplicate strict pair states for patient={patient_id} cell_type={cell_type}: pre={len(pre)} post={len(post)}")
        pre = pre[:1]
        post = post[:1]
    return int(pre[0]), int(post[0])


def add_state_views(adata: ad.AnnData, rank, path, tf, pathway_names, pathway_sources, tf_names) -> None:
    adata.layers["rank_signed"] = np.vstack(rank).astype(np.float32)
    adata.obsm["X_path_progeny"] = np.vstack(path).astype(np.float32)
    adata.obsm["X_tf_dorothea"] = np.vstack(tf).astype(np.float32)
    adata.uns["pathway_names"] = list(map(str, pathway_names))
    adata.uns["pathway_sources"] = pathway_sources
    adata.uns["tf_names"] = list(map(str, tf_names))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build external deviation states from CIMA/SCANVI pred_label mappings.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--ref-path", type=Path, default=None)
    parser.add_argument("--query-counts-path", type=Path, default=None)
    parser.add_argument("--mapped-obs-path", type=Path, default=None)
    parser.add_argument("--full-query-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--pair-config", type=Path, default=None)
    parser.add_argument("--allow-duplicate-timepoints", action="store_true")
    parser.add_argument("--progeny-path", type=Path, default=RESOURCES_DIR / "progeny_human_top500.csv")
    parser.add_argument("--dorothea-path", type=Path, default=RESOURCES_DIR / "dorothea_human_ABC.csv")
    parser.add_argument("--hallmark-gmt", type=Path, default=RESOURCES_DIR / "h.all.v2026.1.Hs.symbols.gmt")
    parser.add_argument("--min-cells-per-group", type=int, default=20)
    parser.add_argument("--min-expr-fraction", type=float, default=0.05)
    parser.add_argument("--log-path", type=Path, default=None)
    args = parser.parse_args()

    dataset = args.dataset
    prefix = dataset.lower()
    ref_path = args.ref_path or (reference_mapping_dir(dataset) / "cima_reference_with_scanvi_latent.h5ad")
    query_counts_path = args.query_counts_path or (mapping_input_dir(dataset) / "gse_query_sharedgenes_counts.h5ad")
    mapped_obs_path = args.mapped_obs_path or (reference_mapping_dir(dataset) / "gse_query_mapped_obs.parquet")
    full_query_path = args.full_query_path or (reference_mapping_dir(dataset) / "gse_query_mapped_scanvi.h5ad")
    out_dir = args.out_dir or deviation_dir(dataset)
    assert_temp_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(dataset, "03_build_scanvi_deviation_states", args.log_path)
    pair_rules = parse_pair_config(args.pair_config, dataset)
    hallmark_gmt = args.hallmark_gmt if str(args.hallmark_gmt).strip() else None

    if not ref_path.exists():
        raise FileNotFoundError(ref_path)
    ref = sc.read_h5ad(ref_path)
    query = load_query_with_scanvi_labels(query_counts_path, mapped_obs_path, full_query_path, logger)
    if not np.array_equal(ref.var_names, query.var_names):
        raise ValueError("Reference and query genes are not aligned.")

    keep = apply_dataset_pair_filters(query.obs, dataset)
    before = query.n_obs
    query = query[keep].copy()
    logger.info("dataset strict filter kept query cells: %d / %d", query.n_obs, before)
    for col in ["group", "treatment_group"]:
        if col not in query.obs.columns:
            query.obs[col] = "NA"

    ref.obs["cell_type_for_pb"] = ref.obs["ref_major"].astype(str)
    healthy_pb = aggregate_pseudobulk(ref, ["batch_scvi", "cell_type_for_pb"], "cell_type_for_pb", CELL_TYPES, args.min_cells_per_group)
    healthy_pb.write_h5ad(out_dir / f"{prefix}_cima_healthy_pseudobulk.h5ad")

    query.obs["cell_type_for_pb"] = query.obs["pred_label"].astype(str)
    group_cols = ["sample_id", "patient_id", "timepoint", "group", "treatment_group", "cell_type_for_pb"]
    query_pb_all = aggregate_pseudobulk(query, group_cols, "cell_type_for_pb", CELL_TYPES, args.min_cells_per_group)
    query_pb_all.write_h5ad(out_dir / f"{prefix}_sample_pseudobulk_all_timepoints.h5ad")
    disease_mask = query_pb_all.obs["timepoint"].astype(str).isin(["pre", "post"]).values
    control_mask = query_pb_all.obs["timepoint"].astype(str).eq("control").values
    query_pb = query_pb_all[disease_mask].copy()
    query_pb.write_h5ad(out_dir / f"{prefix}_sample_pseudobulk.h5ad")

    h_counts = np.asarray(healthy_pb.layers["counts"])
    q_counts = np.asarray(query_pb.layers["counts"])
    use_for_matching = ((h_counts > 0).mean(axis=0) >= args.min_expr_fraction) | ((q_counts > 0).mean(axis=0) >= args.min_expr_fraction)
    query_pb.var["use_for_matching"] = use_for_matching
    healthy_pb.var["use_for_matching"] = use_for_matching

    healthy_mean = {}
    for ct in CELL_TYPES:
        idx = (healthy_pb.obs["cell_type"].astype(str) == ct).values
        if idx.sum() == 0:
            raise ValueError(f"No healthy pseudobulk for {ct}")
        healthy_mean[ct] = np.asarray(healthy_pb.X[idx], dtype=np.float32).mean(axis=0).astype(np.float32)
    pd.DataFrame(healthy_mean, index=query_pb.var_names).to_csv(out_dir / f"{prefix}_cima_healthy_centroid_logcpm.csv")

    healthy_path, query_path_df, path_meta = compute_combined_pathway_activities(healthy_pb, query_pb, args.progeny_path, hallmark_gmt)
    common_paths = pd.Index(path_meta["pathway_names"])
    healthy_path["cell_type"] = healthy_pb.obs["cell_type"].values
    healthy_path_centroid = healthy_path.groupby("cell_type", observed=True).mean().loc[CELL_TYPES]
    healthy_path_centroid_dict = {ct: healthy_path_centroid.loc[ct].values.astype(np.float32) for ct in CELL_TYPES}

    dorothea = pd.read_csv(args.dorothea_path)
    healthy_tf = compute_activity_matrix_from_net(healthy_pb, dorothea, source="source", target="target", weight="weight", method="mlm")
    query_tf = compute_activity_matrix_from_net(query_pb, dorothea, source="source", target="target", weight="weight", method="mlm")
    common_tfs = healthy_tf.columns.intersection(query_tf.columns)
    healthy_tf = healthy_tf[common_tfs].copy()
    query_tf = query_tf[common_tfs].copy()
    healthy_tf["cell_type"] = healthy_pb.obs["cell_type"].values
    healthy_tf_centroid = healthy_tf.groupby("cell_type", observed=True).mean().loc[CELL_TYPES]
    healthy_tf_centroid_dict = {ct: healthy_tf_centroid.loc[ct].values.astype(np.float32) for ct in CELL_TYPES}

    dev_rows, delta_list, rank_list, path_list, tf_list = [], [], [], [], []
    for i in range(query_pb.n_obs):
        row = query_pb.obs.iloc[i]
        ct = str(row["cell_type"])
        delta = np.asarray(query_pb.X[i], dtype=np.float32).ravel() - healthy_mean[ct]
        path_dev = np.asarray(query_path_df.iloc[i].values, dtype=np.float32).ravel() - healthy_path_centroid_dict[ct]
        tf_dev = np.asarray(query_tf.iloc[i].values, dtype=np.float32).ravel() - healthy_tf_centroid_dict[ct]
        state_id = f"{row['patient_id']}_{row['timepoint']}_{ct}"
        dev_rows.append({
            "dataset": dataset,
            "sample_id": str(row["sample_id"]),
            "patient_id": str(row["patient_id"]),
            "timepoint": str(row["timepoint"]),
            "group": str(row["group"]),
            "treatment_group": str(row["treatment_group"]),
            "cell_type": ct,
            "n_cells": int(row["n_cells"]),
            "lib_size": float(row["lib_size"]),
            "deviation_l2": float(np.linalg.norm(delta[use_for_matching])),
            "state_id": state_id,
            "state_kind": "disease",
            "is_matching_query": True,
            "cell_type_source": "SCANVI_pred_label",
        })
        delta_list.append(delta)
        rank_list.append(rank_signed_from_delta(delta, use_for_matching))
        path_list.append(path_dev)
        tf_list.append(tf_dev)

    dev = ad.AnnData(X=np.vstack(delta_list).astype(np.float32), obs=pd.DataFrame(dev_rows), var=query_pb.var.copy())
    dev.var["use_for_matching"] = use_for_matching
    add_state_views(dev, rank_list, path_list, tf_list, common_paths.to_list(), {"progeny": path_meta["progeny"], "hallmark": path_meta["hallmark"]}, common_tfs.to_list())
    dev.uns["state_semantics"] = f"{dataset}_pre_post_disease_deviation_to_CIMA_healthy"
    dev.uns["healthy_anchor_source"] = "CIMA"
    dev.uns["cell_type_source"] = "SCANVI_pred_label"
    dev.write_h5ad(out_dir / f"{prefix}_disease_state.h5ad")
    dev.obs.to_csv(out_dir / f"{prefix}_disease_state_summary.csv", index=False)

    ideal_rows, ideal_gene, ideal_rank, ideal_path, ideal_tf = [], [], [], [], []
    for i in range(dev.n_obs):
        row = dev.obs.iloc[i]
        ig = -np.asarray(dev.X[i], dtype=np.float32).ravel()
        ip = -np.asarray(dev.obsm["X_path_progeny"][i], dtype=np.float32).ravel()
        it = -np.asarray(dev.obsm["X_tf_dorothea"][i], dtype=np.float32).ravel()
        ideal_rows.append({
            "dataset": dataset,
            "patient_id": str(row["patient_id"]),
            "timepoint": str(row["timepoint"]),
            "cell_type": str(row["cell_type"]),
            "ideal_id": f"{row['state_id']}__to__CIMAhealthy",
            "pre_state_id": str(row["state_id"]),
            "post_state_id": f"CIMAhealthy_{row['cell_type']}",
            "pre_deviation_l2": float(row["deviation_l2"]),
            "post_deviation_l2": 0.0,
            "recovery_l2": float(np.linalg.norm(ig[use_for_matching])),
            "recovery_kind": "cima_ideal_healthy_alignment",
            "obs_ideal_cosine": 1.0,
        })
        ideal_gene.append(ig)
        ideal_rank.append(rank_signed_from_delta(ig, use_for_matching))
        ideal_path.append(ip)
        ideal_tf.append(it)
    ideal_ad = ad.AnnData(X=np.vstack(ideal_gene).astype(np.float32), obs=pd.DataFrame(ideal_rows), var=dev.var.copy())
    add_state_views(ideal_ad, ideal_rank, ideal_path, ideal_tf, common_paths.to_list(), dev.uns["pathway_sources"], common_tfs.to_list())
    ideal_ad.uns["recovery_semantics"] = "cima_ideal_recovery"
    ideal_ad.write_h5ad(out_dir / f"{prefix}_ideal_state.h5ad")
    ideal_ad.obs.to_csv(out_dir / f"{prefix}_ideal_state_summary.csv", index=False)

    observed_rows, observed_gene, observed_rank, observed_path, observed_tf = [], [], [], [], []
    match_mask = dev.var["use_for_matching"].values
    paired_patients = [p for p in pair_rules["paired_patients"] if p in set(dev.obs["patient_id"].astype(str))]
    for pid in paired_patients:
        for ct in CELL_TYPES:
            pair = select_pair_indices(dev, pid, ct, allow_duplicate_timepoints=args.allow_duplicate_timepoints)
            if pair is None:
                continue
            pre_i, post_i = pair
            rec_gene = np.asarray(dev.X[post_i] - dev.X[pre_i], dtype=np.float32).ravel()
            rec_path = np.asarray(dev.obsm["X_path_progeny"][post_i] - dev.obsm["X_path_progeny"][pre_i], dtype=np.float32).ravel()
            rec_tf = np.asarray(dev.obsm["X_tf_dorothea"][post_i] - dev.obsm["X_tf_dorothea"][pre_i], dtype=np.float32).ravel()
            ideal_gene_pre = -np.asarray(dev.X[pre_i], dtype=np.float32).ravel()
            observed_rows.append({
                "dataset": dataset,
                "patient_id": pid,
                "cell_type": ct,
                "recovery_id": f"{pid}_{ct}",
                "pre_state_id": str(dev.obs["state_id"].iloc[pre_i]),
                "post_state_id": str(dev.obs["state_id"].iloc[post_i]),
                "post_timepoint": "post",
                "pre_deviation_l2": float(dev.obs["deviation_l2"].iloc[pre_i]),
                "post_deviation_l2": float(dev.obs["deviation_l2"].iloc[post_i]),
                "recovery_l2": float(np.linalg.norm(rec_gene[match_mask])),
                "recovery_kind": "observed_paired_recovery",
                "treatment_group": str(dev.obs["treatment_group"].iloc[post_i]),
                "obs_ideal_cosine": float(np.dot(rec_gene[match_mask], ideal_gene_pre[match_mask]) / ((np.linalg.norm(rec_gene[match_mask]) + 1e-12) * (np.linalg.norm(ideal_gene_pre[match_mask]) + 1e-12))),
                "pairing_confidence": str(pair_rules.get("metadata_confidence", "unknown")),
            })
            observed_gene.append(rec_gene)
            observed_rank.append(rank_signed_from_delta(rec_gene, match_mask))
            observed_path.append(rec_path)
            observed_tf.append(rec_tf)
    if not observed_rows:
        raise ValueError(f"No strict paired pre/post recovery states were constructed for {dataset}.")
    obs_ad = ad.AnnData(X=np.vstack(observed_gene).astype(np.float32), obs=pd.DataFrame(observed_rows), var=dev.var.copy())
    add_state_views(obs_ad, observed_rank, observed_path, observed_tf, common_paths.to_list(), dev.uns["pathway_sources"], common_tfs.to_list())
    obs_ad.uns["recovery_semantics"] = "observed_paired_recovery"
    obs_ad.write_h5ad(out_dir / f"{prefix}_observed_state.h5ad")
    obs_ad.obs.to_csv(out_dir / f"{prefix}_observed_state_summary.csv", index=False)

    control_rows = []
    if control_mask.any():
        controls = query_pb_all[control_mask].copy()
        for i in range(controls.n_obs):
            row = controls.obs.iloc[i]
            ct = str(row["cell_type"])
            delta = np.asarray(controls.X[i], dtype=np.float32).ravel() - healthy_mean[ct]
            control_rows.append({
                "sample_id": str(row["sample_id"]),
                "patient_id": str(row["patient_id"]),
                "cell_type": ct,
                "n_cells": int(row["n_cells"]),
                "deviation_l2_to_CIMA_healthy": float(np.linalg.norm(delta[match_mask])),
            })
    pd.DataFrame(control_rows).to_csv(out_dir / f"{prefix}_control_distance_to_cima_healthy.csv", index=False)

    X_all = np.vstack([np.asarray(healthy_pb.X[:, match_mask], dtype=np.float32), np.asarray(query_pb_all.X[:, match_mask], dtype=np.float32)])
    obs_all = pd.concat(
        [
            pd.DataFrame({"dataset": "CIMA_healthy", "cell_type": healthy_pb.obs["cell_type"].astype(str).values, "patient_id": "healthy", "timepoint": "healthy"}),
            pd.DataFrame({"dataset": dataset, "cell_type": query_pb_all.obs["cell_type"].astype(str).values, "patient_id": query_pb_all.obs["patient_id"].astype(str).values, "timepoint": query_pb_all.obs["timepoint"].astype(str).values}),
        ],
        axis=0,
    ).reset_index(drop=True)
    pcs = PCA(n_components=2, random_state=42).fit_transform(X_all)
    pca_df = obs_all.copy()
    pca_df["PC1"] = pcs[:, 0]
    pca_df["PC2"] = pcs[:, 1]
    pca_df.to_csv(out_dir / f"{prefix}_global_pseudobulk_pca.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for label, marker, color in [("healthy", "o", "0.70"), ("control", "s", "#4C78A8"), ("pre", "^", "#D65F5F"), ("post", "v", "#5A9367")]:
        idx = pca_df["timepoint"].astype(str).eq(label).values
        if idx.any():
            ax.scatter(pcs[idx, 0], pcs[idx, 1], s=36, marker=marker, color=color, edgecolors="white", linewidths=0.4, label=label)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"{dataset} SCANVI pseudobulk vs CIMA healthy")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_global_pseudobulk_pca.png", dpi=300)
    plt.close(fig)

    feature_meta = {
        "dataset": dataset,
        "n_query_states": int(dev.n_obs),
        "n_observed_recoveries": int(obs_ad.n_obs),
        "n_ideal_recoveries": int(ideal_ad.n_obs),
        "n_genes_total_after_cima_intersection": int(dev.n_vars),
        "n_genes_matching": int(use_for_matching.sum()),
        "pathway_names": common_paths.to_list(),
        "pathway_sources": dev.uns["pathway_sources"],
        "tf_names": common_tfs.to_list(),
        "cell_types": CELL_TYPES,
        "paired_patients": paired_patients,
        "pair_rules": pair_rules,
        "cell_type_source": "SCANVI_pred_label",
    }
    write_json(out_dir / f"{prefix}_feature_metadata.json", feature_meta)
    write_json(
        out_dir / f"{prefix}_qc_summary.json",
        {
            "healthy_pseudobulk_n": int(healthy_pb.n_obs),
            "query_pseudobulk_n_prepost": int(query_pb.n_obs),
            "query_pseudobulk_n_control": int(control_mask.sum()),
            "query_stage_counts": query_pb.obs["timepoint"].astype(str).value_counts().to_dict(),
            "patient_ids_in_disease_states": sorted(query_pb.obs["patient_id"].astype(str).unique().tolist()),
            "hallmark_enabled": bool(hallmark_gmt is not None and hallmark_gmt.exists()),
            "cell_type_source": "SCANVI_pred_label",
            "pairing_confidence": str(pair_rules.get("metadata_confidence", "unknown")),
        },
    )
    logger.info("saved %s SCANVI state outputs to %s", dataset, out_dir)


if __name__ == "__main__":
    main()
