from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.decomposition import PCA
import decoupler as dc


def has_layer(adata_like, layer_name: str) -> bool:
    try:
        return layer_name in adata_like.layers.keys()
    except Exception:
        try:
            return layer_name in adata_like.layers
        except Exception:
            return False


def to_csr(x):
    if sp.issparse(x):
        return x.tocsr()
    return sp.csr_matrix(x)


def get_slice_matrix(adata_like, row_idx: np.ndarray, prefer_layer: str = "counts") -> sp.csr_matrix:
    view = adata_like[row_idx, :]
    if has_layer(view, prefer_layer):
        x = view.layers[prefer_layer]
    else:
        x = view.X
    return to_csr(x)


def sum_rows(x) -> np.ndarray:
    if sp.issparse(x):
        return np.asarray(x.sum(axis=0)).ravel()
    return np.asarray(x.sum(axis=0)).ravel()


def logcpm(count_vec: np.ndarray, target_sum: float = 1e6) -> Tuple[np.ndarray, float]:
    lib = float(count_vec.sum())
    if lib <= 0:
        return np.zeros_like(count_vec, dtype=np.float32), 0.0
    return np.log1p(count_vec / lib * target_sum).astype(np.float32), lib


def build_patient_equal_centroid(mat: np.ndarray, patient_ids: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"patient_id": patient_ids.astype(str)})
    centroids = []
    for _, idx in df.groupby("patient_id", observed=True).indices.items():
        centroids.append(np.asarray(mat[idx]).mean(axis=0))
    return np.vstack(centroids).mean(axis=0)


def rank_signed_from_delta(delta_vec: np.ndarray, match_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(delta_vec, dtype=np.float32)
    delta_match = delta_vec[match_mask]
    if len(delta_match) > 1:
        r = rankdata(delta_match, method="average")
        r = 2 * (r - 1) / (len(delta_match) - 1) - 1
        out[match_mask] = r.astype(np.float32)
    return out


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def stage5_order(stage5: str) -> int:
    order = {
        "healthy_control": 0,
        "mm_progression": 1,
        "mm_convalescence": 2,
        "sc_progression": 3,
        "sc_convalescence": 4,
        "other": 5,
    }
    return order.get(str(stage5), 99)


def stage5_display(stage5: str) -> str:
    mapping = {
        "healthy_control": "Healthy control",
        "mm_progression": "MM progression",
        "mm_convalescence": "MM convalescence",
        "sc_progression": "SC progression",
        "sc_convalescence": "SC convalescence",
        "other": "Other",
    }
    return mapping.get(str(stage5), str(stage5))


def aggregate_pseudobulk_backed_by_outer(
    adata_b,
    obs_df: pd.DataFrame,
    outer_col: str,
    group_cols: List[str],
    celltype_col: str,
    keep_types: Iterable[str],
    min_cells: int,
    prefer_layer: str = "counts",
) -> ad.AnnData:
    keep_types = set(map(str, keep_types))
    obs_df = obs_df.copy()
    obs_df[outer_col] = obs_df[outer_col].astype(str)
    obs_df[celltype_col] = obs_df[celltype_col].astype(str)

    rows = []
    count_mats = []
    expr_mats = []

    outer_groups = obs_df.groupby(outer_col, observed=True).indices
    for n_outer, (outer_id, outer_idx) in enumerate(outer_groups.items(), start=1):
        if n_outer == 1 or n_outer % 20 == 0:
            print(f"  [{outer_col}] chunk {n_outer}/{len(outer_groups)} -> {outer_id}")

        outer_idx = np.asarray(list(outer_idx), dtype=np.int64)
        x_outer = get_slice_matrix(adata_b, outer_idx, prefer_layer=prefer_layer)
        sub_obs = obs_df.iloc[outer_idx].copy()
        sub_obs["__local_row__"] = np.arange(len(sub_obs), dtype=np.int64)

        inner_groups = sub_obs.groupby(group_cols, observed=True).indices
        for keys, loc_idx in inner_groups.items():
            if not isinstance(keys, tuple):
                keys = (keys,)
            row_meta = {col: val for col, val in zip(group_cols, keys)}
            ct = str(row_meta[celltype_col])
            if ct not in keep_types:
                continue
            loc_idx = np.asarray(list(loc_idx), dtype=np.int64)
            if len(loc_idx) < min_cells:
                continue

            counts_vec = sum_rows(x_outer[loc_idx])
            expr_vec, lib_size = logcpm(counts_vec)
            row_meta["cell_type"] = ct
            row_meta["n_cells"] = int(len(loc_idx))
            row_meta["lib_size"] = float(lib_size)
            rows.append(row_meta)
            count_mats.append(counts_vec.astype(np.float32))
            expr_mats.append(expr_vec.astype(np.float32))

        del x_outer, sub_obs
        gc.collect()

    if len(rows) == 0:
        raise ValueError(f"No pseudobulk groups passed min_cells={min_cells} for {group_cols}")

    pb = ad.AnnData(
        X=np.vstack(expr_mats).astype(np.float32),
        obs=pd.DataFrame(rows),
        var=adata_b.var.copy(),
    )
    pb.layers["counts"] = np.vstack(count_mats).astype(np.float32)
    return pb


def aggregate_patient_stage_pseudobulk_from_querypb(query_pb: ad.AnnData, keep_types: Iterable[str]) -> ad.AnnData:
    x_counts = query_pb.layers["counts"] if "counts" in query_pb.layers else query_pb.X
    obs = query_pb.obs.copy()
    keep_types = set(map(str, keep_types))

    rows = []
    count_mats = []
    expr_mats = []
    group_cols = ["patient_id", "stage5", "severity_norm", "sample_time_norm", "cell_type"]

    for keys, idx in obs.groupby(group_cols, observed=True).indices.items():
        if not isinstance(keys, tuple):
            keys = (keys,)
        row_dict = {col: val for col, val in zip(group_cols, keys)}
        ct = str(row_dict["cell_type"])
        if ct not in keep_types:
            continue
        idx = np.asarray(list(idx), dtype=np.int64)
        counts_vec = sum_rows(x_counts[idx])
        expr_vec, lib_size = logcpm(counts_vec)
        row_dict["n_sample_pbs"] = int(len(idx))
        row_dict["lib_size"] = float(lib_size)
        row_dict["state_id"] = f"{row_dict['patient_id']}_{row_dict['stage5']}_{ct}"
        rows.append(row_dict)
        count_mats.append(counts_vec.astype(np.float32))
        expr_mats.append(expr_vec.astype(np.float32))

    pb = ad.AnnData(
        X=np.vstack(expr_mats).astype(np.float32),
        obs=pd.DataFrame(rows),
        var=query_pb.var.copy(),
    )
    pb.layers["counts"] = np.vstack(count_mats).astype(np.float32)
    return pb


def compute_activity_matrix_from_net(
    adata_pb: ad.AnnData,
    net: pd.DataFrame,
    *,
    source: str,
    target: str,
    weight: str,
    method: str,
) -> pd.DataFrame:
    common_targets = np.intersect1d(adata_pb.var_names, net[target].unique())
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


def read_gmt_as_decoupler_net(gmt_path: Path, min_size: int = 10, max_size: int = 5000, prefix: str = "HALLMARK__") -> pd.DataFrame:
    rows = []
    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = str(parts[0]).strip()
            genes = [g.strip() for g in parts[2:] if str(g).strip()]
            genes = list(dict.fromkeys(genes))
            if not (min_size <= len(genes) <= max_size):
                continue
            for g in genes:
                rows.append({"source": f"{prefix}{term}", "target": g, "weight": 1.0})
    if len(rows) == 0:
        raise ValueError(f"No usable gene sets parsed from {gmt_path}")
    return pd.DataFrame(rows)


def compute_combined_pathway_activities(
    healthy_pb: ad.AnnData,
    query_pb: ad.AnnData,
    patient_pb: ad.AnnData,
    progeny_path: Path,
    hallmark_gmt: Path | None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    nets = []
    meta: Dict[str, List[str]] = {}

    progeny_net = pd.read_csv(progeny_path).copy()
    progeny_net["source"] = progeny_net["source"].astype(str).map(lambda x: f"PROGENY__{x}")
    nets.append(("mlm", progeny_net))
    meta["progeny_names"] = sorted(progeny_net["source"].astype(str).unique().tolist())

    if hallmark_gmt is not None and hallmark_gmt.exists():
        hallmark_net = read_gmt_as_decoupler_net(hallmark_gmt, prefix="HALLMARK__")
        nets.append(("ulm", hallmark_net))
        meta["hallmark_names"] = sorted(hallmark_net["source"].astype(str).unique().tolist())
    else:
        meta["hallmark_names"] = []

    mats_h, mats_q, mats_p = [], [], []
    for method, net in nets:
        mats_h.append(compute_activity_matrix_from_net(healthy_pb, net, source="source", target="target", weight="weight", method=method))
        mats_q.append(compute_activity_matrix_from_net(query_pb, net, source="source", target="target", weight="weight", method=method))
        mats_p.append(compute_activity_matrix_from_net(patient_pb, net, source="source", target="target", weight="weight", method=method))

    healthy_path = pd.concat(mats_h, axis=1)
    query_path = pd.concat(mats_q, axis=1)
    patient_path = pd.concat(mats_p, axis=1)
    common_paths = healthy_path.columns.intersection(query_path.columns).intersection(patient_path.columns)
    healthy_path = healthy_path[common_paths].copy()
    query_path = query_path[common_paths].copy()
    patient_path = patient_path[common_paths].copy()
    meta["pathway_names"] = list(map(str, common_paths.tolist()))
    return healthy_path, query_path, patient_path, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-in-dir", type=str, default="data/GSE158055/mapping_input")
    parser.add_argument("--map-out-dir", type=str, default="data/GSE158055/reference_mapping_output")
    parser.add_argument("--out-dir", type=str, default="data/GSE158055/deviation_output")
    parser.add_argument("--progeny-path", type=str, default="data/resources/progeny_human_top500.csv")
    parser.add_argument("--dorothea-path", type=str, default="data/resources/dorothea_human_ABC.csv")
    parser.add_argument("--hallmark-gmt", type=str, default="data/resources/h.all.v2026.1.Hs.symbols.gmt")
    parser.add_argument("--target-sum", type=float, default=1e6)
    parser.add_argument("--min-cells-per-group", type=int, default=20)
    parser.add_argument("--min-expr-fraction", type=float, default=0.05)
    parser.add_argument("--prefer-layer", type=str, default="counts")
    args = parser.parse_args()

    MAP_IN_DIR = Path(args.map_in_dir)
    MAP_OUT_DIR = Path(args.map_out_dir)
    OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    REF_PATH = MAP_OUT_DIR / "cima_reference_with_scanvi_latent.h5ad"
    QUERY_COUNTS_PATH = MAP_IN_DIR / "gse_query_sharedgenes_counts.h5ad"
    QUERY_MAPPED_OBS_PATH = MAP_OUT_DIR / "gse_query_mapped_obs.parquet"
    PROGENY_PATH = Path(args.progeny_path)
    DOROTHEA_PATH = Path(args.dorothea_path)
    HALLMARK_GMT = Path(args.hallmark_gmt) if str(args.hallmark_gmt).strip() else None

    TARGET_SUM = float(args.target_sum)
    MIN_CELLS_PER_GROUP = int(args.min_cells_per_group)
    MIN_EXPR_FRACTION = float(args.min_expr_fraction)
    PREFER_LAYER = str(args.prefer_layer)
    CELL_TYPES = ["B", "CD4T", "CD8T", "Myeloid", "NK"]

    HEALTHY_PB_H5AD = OUT_DIR / "gse158055_cima_healthy_pseudobulk.h5ad"
    SAMPLE_PB_H5AD = OUT_DIR / "gse158055_sample_pseudobulk.h5ad"
    PATIENT_PB_H5AD = OUT_DIR / "gse158055_patient_stage_pseudobulk.h5ad"

    DISEASE_H5AD = OUT_DIR / "gse158055_disease_state.h5ad"
    IDEAL_H5AD = OUT_DIR / "gse158055_ideal_state.h5ad"
    TEMPORAL_H5AD = OUT_DIR / "gse158055_temporal_state.h5ad"

    DISEASE_SUMMARY_CSV = OUT_DIR / "gse158055_disease_state_summary.csv"
    IDEAL_SUMMARY_CSV = OUT_DIR / "gse158055_ideal_state_summary.csv"
    TEMPORAL_SUMMARY_CSV = OUT_DIR / "gse158055_temporal_state_summary.csv"

    FEATURE_META_JSON = OUT_DIR / "gse158055_feature_metadata.json"
    QC_JSON = OUT_DIR / "gse158055_qc_summary.json"

    RECOVERY_RATIO_CSV = OUT_DIR / "recovery_ratio_summary.csv"
    TEMPORAL_RATIO_CSV = OUT_DIR / "temporal_recovery_ratio_summary.csv"

    print("=== 1. Open reference/query in backed mode ===")
    ref_b = sc.read_h5ad(REF_PATH, backed="r")
    query_b = sc.read_h5ad(QUERY_COUNTS_PATH, backed="r")
    mapped_obs = pd.read_parquet(QUERY_MAPPED_OBS_PATH)

    if ref_b.n_vars != query_b.n_vars or not np.array_equal(ref_b.var_names, query_b.var_names):
        raise ValueError("Reference and query genes are not aligned.")
    if query_b.n_obs != len(mapped_obs):
        raise ValueError("Query counts and mapped obs have different number of cells.")
    if not query_b.obs_names.is_unique:
        raise ValueError("Query obs_names are not unique.")
    if not query_b.obs_names.isin(mapped_obs.index).all():
        raise ValueError("Some query barcodes are missing from mapped obs parquet.")

    query_obs = query_b.obs.copy()
    mapped_obs = mapped_obs.loc[query_b.obs_names].copy()
    query_obs["pred_label"] = mapped_obs["pred_label"].astype(str).values
    if "pred_confidence" in mapped_obs.columns:
        query_obs["pred_confidence"] = mapped_obs["pred_confidence"].values.astype(np.float32)

    required_query_cols = ["severity_norm", "sample_time_norm", "stage5", "patient_id", "sample_id"]
    for col in required_query_cols:
        if col not in query_obs.columns:
            raise ValueError(f"Query dataset is missing obs['{col}'].")

    query_obs["cell_type_for_pb"] = query_obs["pred_label"].astype(str)
    keep_mask = query_obs["cell_type_for_pb"].isin(CELL_TYPES).values
    query_obs = query_obs.loc[keep_mask].copy()
    query_row_idx = np.where(keep_mask)[0]

    ref_obs = ref_b.obs.copy()
    if "ref_major" not in ref_obs.columns:
        raise ValueError("Reference is missing obs['ref_major']")
    if "batch_scvi" not in ref_obs.columns:
        raise ValueError("Reference is missing obs['batch_scvi']")
    ref_obs["cell_type_for_pb"] = ref_obs["ref_major"].astype(str)
    ref_obs = ref_obs.loc[ref_obs["cell_type_for_pb"].isin(CELL_TYPES)].copy()
    ref_row_idx = np.where(ref_b.obs["ref_major"].astype(str).isin(CELL_TYPES).values)[0]

    print(f"Query cells kept after core-lineage filtering: {len(query_row_idx)} / {query_b.n_obs}")
    print(query_obs["stage5"].value_counts(dropna=False))

    print("=== 2. Memory-safe pseudobulk aggregation ===")
    ref_obs_sub = ref_obs.copy()
    ref_obs_sub["__row__"] = ref_row_idx
    healthy_pb = aggregate_pseudobulk_backed_by_outer(
        ref_b,
        obs_df=ref_obs_sub,
        outer_col="batch_scvi",
        group_cols=["batch_scvi", "cell_type_for_pb"],
        celltype_col="cell_type_for_pb",
        keep_types=CELL_TYPES,
        min_cells=MIN_CELLS_PER_GROUP,
        prefer_layer=PREFER_LAYER,
    )

    query_obs_sub = query_obs.copy()
    query_obs_sub["__row__"] = query_row_idx
    group_cols_q = ["sample_id", "patient_id", "stage5", "severity_norm", "sample_time_norm", "cell_type_for_pb"]
    pre_group = query_obs_sub.groupby(group_cols_q, observed=True).size().reset_index(name="n_cells_group")
    print("Pseudobulk groups before min_cells filter:")
    print(pre_group.groupby("stage5", observed=True)["n_cells_group"].agg(["count", "min", "median", "max"]))

    query_pb = aggregate_pseudobulk_backed_by_outer(
        query_b,
        obs_df=query_obs_sub,
        outer_col="sample_id",
        group_cols=group_cols_q,
        celltype_col="cell_type_for_pb",
        keep_types=CELL_TYPES,
        min_cells=MIN_CELLS_PER_GROUP,
        prefer_layer=PREFER_LAYER,
    )
    query_pb.obs["stage5"] = query_pb.obs["stage5"].astype(str)
    query_pb.obs["stage5_order"] = query_pb.obs["stage5"].apply(stage5_order)
    query_pb.obs["state_id"] = [f"{sid}_{st}_{ct}" for sid, st, ct in zip(query_pb.obs["sample_id"], query_pb.obs["stage5"], query_pb.obs["cell_type"])]

    patient_pb = aggregate_patient_stage_pseudobulk_from_querypb(query_pb, CELL_TYPES)
    patient_pb.obs["stage5"] = patient_pb.obs["stage5"].astype(str)
    patient_pb.obs["stage5_order"] = patient_pb.obs["stage5"].apply(stage5_order)

    healthy_pb.write_h5ad(HEALTHY_PB_H5AD)
    query_pb.write_h5ad(SAMPLE_PB_H5AD)
    patient_pb.write_h5ad(PATIENT_PB_H5AD)
    print(f"Saved pseudobulk objects to: {OUT_DIR}")

    print("=== 3. Matching genes and healthy centroids ===")
    h_counts = np.asarray(healthy_pb.layers["counts"], dtype=np.float32)
    q_counts = np.asarray(query_pb.layers["counts"], dtype=np.float32)
    frac_h = (h_counts > 0).mean(axis=0)
    frac_q = (q_counts > 0).mean(axis=0)
    use_for_matching = (frac_h >= MIN_EXPR_FRACTION) | (frac_q >= MIN_EXPR_FRACTION)
    healthy_pb.var["use_for_matching"] = use_for_matching
    query_pb.var["use_for_matching"] = use_for_matching
    patient_pb.var["use_for_matching"] = use_for_matching
    print(f"Genes kept for matching: {int(use_for_matching.sum())} / {len(use_for_matching)}")

    healthy_gene_centroid: Dict[str, np.ndarray] = {}
    for ct in CELL_TYPES:
        idx = (healthy_pb.obs["cell_type"].astype(str) == ct).values
        x_ct = np.asarray(healthy_pb.X[idx], dtype=np.float32)
        if x_ct.shape[0] == 0:
            raise ValueError(f"No healthy pseudobulk found for {ct}")
        healthy_gene_centroid[ct] = x_ct.mean(axis=0).astype(np.float32)

    print("=== 4. Pathway / TF activity on pseudobulks ===")
    healthy_path, query_path, patient_path, path_meta = compute_combined_pathway_activities(
        healthy_pb=healthy_pb,
        query_pb=query_pb,
        patient_pb=patient_pb,
        progeny_path=PROGENY_PATH,
        hallmark_gmt=HALLMARK_GMT,
    )
    common_paths = pd.Index(path_meta["pathway_names"])
    healthy_path["cell_type"] = healthy_pb.obs["cell_type"].values
    healthy_path_centroid = healthy_path.groupby("cell_type", observed=True).mean().loc[CELL_TYPES]
    healthy_path_centroid_dict = {ct: healthy_path_centroid.loc[ct].values.astype(np.float32) for ct in CELL_TYPES}

    tf_net = pd.read_csv(DOROTHEA_PATH)
    healthy_tf = compute_activity_matrix_from_net(healthy_pb, tf_net, source="source", target="target", weight="weight", method="mlm")
    query_tf = compute_activity_matrix_from_net(query_pb, tf_net, source="source", target="target", weight="weight", method="mlm")
    patient_tf = compute_activity_matrix_from_net(patient_pb, tf_net, source="source", target="target", weight="weight", method="mlm")
    common_tfs = healthy_tf.columns.intersection(query_tf.columns).intersection(patient_tf.columns)
    if len(common_tfs) == 0:
        raise ValueError("No overlapping TF activities between healthy and query pseudobulks.")
    healthy_tf = healthy_tf[common_tfs].copy()
    query_tf = query_tf[common_tfs].copy()
    patient_tf = patient_tf[common_tfs].copy()
    healthy_tf["cell_type"] = healthy_pb.obs["cell_type"].values
    healthy_tf_centroid = healthy_tf.groupby("cell_type", observed=True).mean().loc[CELL_TYPES]
    healthy_tf_centroid_dict = {ct: healthy_tf_centroid.loc[ct].values.astype(np.float32) for ct in CELL_TYPES}

    print("=== 5. Within-cohort healthy centroids ===")
    query_healthy_gene_centroid: Dict[str, np.ndarray] = {}
    query_healthy_path_centroid: Dict[str, np.ndarray] = {}
    query_healthy_tf_centroid: Dict[str, np.ndarray] = {}
    for ct in CELL_TYPES:
        idx = ((query_pb.obs["cell_type"].astype(str) == ct).values & (query_pb.obs["stage5"].astype(str) == "healthy_control").values)
        if idx.sum() == 0:
            continue
        patient_ids = query_pb.obs.loc[idx, "patient_id"].astype(str).values
        query_healthy_gene_centroid[ct] = build_patient_equal_centroid(np.asarray(query_pb.X[idx], dtype=np.float32), patient_ids).astype(np.float32)
        query_healthy_path_centroid[ct] = build_patient_equal_centroid(np.asarray(query_path.loc[query_pb.obs_names[idx], common_paths], dtype=np.float32), patient_ids).astype(np.float32)
        query_healthy_tf_centroid[ct] = build_patient_equal_centroid(np.asarray(query_tf.loc[query_pb.obs_names[idx], common_tfs], dtype=np.float32), patient_ids).astype(np.float32)
    print("Within-cohort healthy centroids available for:", sorted(query_healthy_gene_centroid.keys()))

    print("=== 6. Construct disease_state ===")
    obs_rows = []
    x_dev_gene = []
    x_dev_rank = []
    x_dev_path = []
    x_dev_tf = []
    QUERY_STAGES = {"mm_progression", "mm_convalescence", "sc_progression", "sc_convalescence"}

    for i in range(query_pb.n_obs):
        row = query_pb.obs.iloc[i]
        ct = str(row["cell_type"])
        stage5 = str(row["stage5"])
        if stage5 not in QUERY_STAGES:
            continue
        gene_dev = np.asarray(query_pb.X[i], dtype=np.float32).ravel() - healthy_gene_centroid[ct]
        path_dev = np.asarray(query_path.iloc[i].values, dtype=np.float32).ravel() - healthy_path_centroid_dict[ct]
        tf_dev = np.asarray(query_tf.iloc[i].values, dtype=np.float32).ravel() - healthy_tf_centroid_dict[ct]
        rank_dev = rank_signed_from_delta(gene_dev, use_for_matching)
        state_id = str(row["state_id"])
        obs_rows.append({
            "state_id": state_id,
            "sample_id": str(row["sample_id"]),
            "patient_id": str(row["patient_id"]),
            "cell_type": ct,
            "stage5": stage5,
            "severity_norm": str(row["severity_norm"]),
            "sample_time_norm": str(row["sample_time_norm"]),
            "stage5_order": int(row["stage5_order"]),
            "n_cells": int(row["n_cells"]),
            "lib_size": float(row["lib_size"]),
            "deviation_l2": float(np.linalg.norm(gene_dev[use_for_matching])),
            "state_kind": "disease",
            "is_matching_query": True,
        })
        x_dev_gene.append(gene_dev.astype(np.float32))
        x_dev_rank.append(rank_dev.astype(np.float32))
        x_dev_path.append(path_dev.astype(np.float32))
        x_dev_tf.append(tf_dev.astype(np.float32))

    dev_ad = ad.AnnData(X=np.vstack(x_dev_gene).astype(np.float32), obs=pd.DataFrame(obs_rows), var=query_pb.var.copy())
    dev_ad.layers["rank_signed"] = np.vstack(x_dev_rank).astype(np.float32)
    dev_ad.obsm["X_path_progeny"] = np.vstack(x_dev_path).astype(np.float32)
    dev_ad.obsm["X_tf_dorothea"] = np.vstack(x_dev_tf).astype(np.float32)
    dev_ad.var["use_for_matching"] = use_for_matching
    dev_ad.uns["pathway_names"] = common_paths.to_list()
    dev_ad.uns["tf_names"] = common_tfs.to_list()
    dev_ad.uns["pathway_sources"] = {
        "progeny": path_meta["progeny_names"],
        "hallmark": path_meta["hallmark_names"],
    }
    dev_ad.uns["view_gene"] = "delta_logCPM = query_logCPM - CIMA_healthy_centroid_logCPM"
    dev_ad.uns["view_rank"] = "signed gene rank within matching genes for disease deviation"
    dev_ad.uns["view_path"] = "query_pathway_score - CIMA_healthy_pathway_centroid_score; pathways are concatenated PROGENy footprints + optional MSigDB Hallmark ULM scores"
    dev_ad.uns["view_tf"] = "query_tf_activity - CIMA_healthy_tf_centroid_score (DoRothEA MLM)"
    dev_ad.uns["state_semantics"] = "pre_state_disease_deviation"
    dev_ad.uns["healthy_anchor_source"] = "CIMA"
    dev_ad.write_h5ad(DISEASE_H5AD)
    dev_ad.obs.to_csv(DISEASE_SUMMARY_CSV, index=False)

    print("=== 7. Construct ideal_state (CIMA prior) ===")
    ideal_obs_rows = []
    x_ideal_gene = []
    x_ideal_rank = []
    x_ideal_path = []
    x_ideal_tf = []
    for i in range(dev_ad.n_obs):
        row = dev_ad.obs.iloc[i]
        rg = -np.asarray(dev_ad.X[i], dtype=np.float32).ravel()
        rp = -np.asarray(dev_ad.obsm["X_path_progeny"][i], dtype=np.float32).ravel()
        rt = -np.asarray(dev_ad.obsm["X_tf_dorothea"][i], dtype=np.float32).ravel()
        rr = rank_signed_from_delta(rg, use_for_matching)
        ideal_obs_rows.append({
            "ideal_id": f"ideal__{row['state_id']}",
            "pre_state_id": str(row["state_id"]),
            "patient_id": str(row["patient_id"]),
            "cell_type": str(row["cell_type"]),
            "stage5": str(row["stage5"]),
            "severity_norm": str(row["severity_norm"]),
            "sample_time_norm": str(row["sample_time_norm"]),
            "pre_deviation_l2": float(row["deviation_l2"]),
            "ideal_l2": float(np.linalg.norm(rg[use_for_matching])),
            "recovery_kind": "cima_ideal_healthy_alignment",
        })
        x_ideal_gene.append(rg.astype(np.float32))
        x_ideal_rank.append(rr.astype(np.float32))
        x_ideal_path.append(rp.astype(np.float32))
        x_ideal_tf.append(rt.astype(np.float32))

    ideal_ad = ad.AnnData(X=np.vstack(x_ideal_gene).astype(np.float32), obs=pd.DataFrame(ideal_obs_rows), var=dev_ad.var.copy())
    ideal_ad.layers["rank_signed"] = np.vstack(x_ideal_rank).astype(np.float32)
    ideal_ad.obsm["X_path_progeny"] = np.vstack(x_ideal_path).astype(np.float32)
    ideal_ad.obsm["X_tf_dorothea"] = np.vstack(x_ideal_tf).astype(np.float32)
    ideal_ad.uns["pathway_names"] = common_paths.to_list()
    ideal_ad.uns["tf_names"] = common_tfs.to_list()
    ideal_ad.uns["pathway_sources"] = dev_ad.uns["pathway_sources"]
    ideal_ad.uns["view_gene"] = "ideal_gene = CIMA_healthy - query_state = - disease_deviation"
    ideal_ad.uns["view_rank"] = "signed gene rank of ideal recovery vector within matching genes"
    ideal_ad.uns["view_path"] = "ideal_path = CIMA_healthy_pathway - query_pathway = - disease_pathway_deviation"
    ideal_ad.uns["view_tf"] = "ideal_tf = CIMA_healthy_tf - query_tf = - disease_tf_deviation"
    ideal_ad.uns["recovery_semantics"] = "ideal_cima_recovery_prior"
    ideal_ad.write_h5ad(IDEAL_H5AD)
    ideal_ad.obs.to_csv(IDEAL_SUMMARY_CSV, index=False)

    print("=== 8. Construct temporal_state (same-patient progression -> convalescence) ===")
    patient_state_index = {}
    for i in range(patient_pb.n_obs):
        row = patient_pb.obs.iloc[i]
        patient_state_index[(str(row["patient_id"]), str(row["cell_type"]), str(row["stage5"]))] = i

    temp_obs_rows = []
    temp_gene = []
    temp_rank = []
    temp_path = []
    temp_tf = []

    def maybe_add_temporal(pre_key: Tuple[str, str, str], post_key: Tuple[str, str, str]) -> None:
        patient_id, ct, pre_stage = pre_key
        _, _, post_stage = post_key
        if pre_key not in patient_state_index or post_key not in patient_state_index:
            return
        pre_idx = patient_state_index[pre_key]
        post_idx = patient_state_index[post_key]
        pre_dev = np.asarray(patient_pb.X[pre_idx], dtype=np.float32).ravel() - healthy_gene_centroid[ct]
        post_dev = np.asarray(patient_pb.X[post_idx], dtype=np.float32).ravel() - healthy_gene_centroid[ct]
        pre_path_dev = np.asarray(patient_path.iloc[pre_idx].values, dtype=np.float32).ravel() - healthy_path_centroid_dict[ct]
        post_path_dev = np.asarray(patient_path.iloc[post_idx].values, dtype=np.float32).ravel() - healthy_path_centroid_dict[ct]
        pre_tf_dev = np.asarray(patient_tf.iloc[pre_idx].values, dtype=np.float32).ravel() - healthy_tf_centroid_dict[ct]
        post_tf_dev = np.asarray(patient_tf.iloc[post_idx].values, dtype=np.float32).ravel() - healthy_tf_centroid_dict[ct]
        rg = post_dev - pre_dev
        rp = post_path_dev - pre_path_dev
        rt = post_tf_dev - pre_tf_dev
        rr = rank_signed_from_delta(rg, use_for_matching)
        if ct in query_healthy_gene_centroid:
            ideal_proxy = np.asarray(query_healthy_gene_centroid[ct] - pre_dev, dtype=np.float32).ravel()
            obs_ideal_cos = cosine_1d(rg[use_for_matching], ideal_proxy[use_for_matching])
        else:
            obs_ideal_cos = np.nan
        temp_obs_rows.append({
            "recovery_id": f"{patient_id}_{ct}_{pre_stage}__to__{post_stage}",
            "patient_id": patient_id,
            "cell_type": ct,
            "pre_state_id": f"{patient_id}_{pre_stage}_{ct}",
            "post_state_id": f"{patient_id}_{post_stage}_{ct}",
            "pre_stage5": pre_stage,
            "post_stage5": post_stage,
            "pre_deviation_l2": float(np.linalg.norm(pre_dev[use_for_matching])),
            "post_deviation_l2": float(np.linalg.norm(post_dev[use_for_matching])),
            "recovery_l2": float(np.linalg.norm(rg[use_for_matching])),
            "recovery_kind": "same_patient_temporal_progression_to_convalescence",
            "obs_ideal_cosine": obs_ideal_cos,
        })
        temp_gene.append(rg.astype(np.float32))
        temp_rank.append(rr.astype(np.float32))
        temp_path.append(rp.astype(np.float32))
        temp_tf.append(rt.astype(np.float32))

    for patient_id in sorted(patient_pb.obs["patient_id"].astype(str).unique()):
        for ct in CELL_TYPES:
            maybe_add_temporal((patient_id, ct, "mm_progression"), (patient_id, ct, "mm_convalescence"))
            maybe_add_temporal((patient_id, ct, "sc_progression"), (patient_id, ct, "sc_convalescence"))

    if len(temp_obs_rows) > 0:
        temp_ad = ad.AnnData(X=np.vstack(temp_gene).astype(np.float32), obs=pd.DataFrame(temp_obs_rows), var=dev_ad.var.copy())
        temp_ad.layers["rank_signed"] = np.vstack(temp_rank).astype(np.float32)
        temp_ad.obsm["X_path_progeny"] = np.vstack(temp_path).astype(np.float32)
        temp_ad.obsm["X_tf_dorothea"] = np.vstack(temp_tf).astype(np.float32)
        temp_ad.uns["pathway_names"] = common_paths.to_list()
        temp_ad.uns["tf_names"] = common_tfs.to_list()
        temp_ad.uns["pathway_sources"] = dev_ad.uns["pathway_sources"]
        temp_ad.uns["view_gene"] = "same_patient_temporal_gene = post_deviation - pre_deviation"
        temp_ad.uns["view_rank"] = "signed gene rank of same-patient temporal vector within matching genes"
        temp_ad.uns["view_path"] = "same_patient_temporal_path = post_path_deviation - pre_path_deviation"
        temp_ad.uns["view_tf"] = "same_patient_temporal_tf = post_tf_deviation - pre_tf_deviation"
        temp_ad.uns["recovery_semantics"] = "observed_temporal_transition_same_patient"
        temp_ad.write_h5ad(TEMPORAL_H5AD)
        temp_ad.obs.to_csv(TEMPORAL_SUMMARY_CSV, index=False)
    else:
        temp_ad = None
        print("No same-patient temporal states found; skipping temporal state output.")

    print("=== 9. Save feature/QC metadata ===")
    with open(FEATURE_META_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "n_genes_total": int(query_pb.n_vars),
            "n_genes_matching": int(use_for_matching.sum()),
            "pathway_names": common_paths.to_list(),
            "pathway_sources": dev_ad.uns["pathway_sources"],
            "tf_names": common_tfs.to_list(),
            "cell_types": CELL_TYPES,
            "healthy_anchor_source": "CIMA",
            "state_outputs": {
                "disease_state": str(DISEASE_H5AD),
                "ideal_state": str(IDEAL_H5AD),
                "temporal_state": str(TEMPORAL_H5AD) if temp_ad is not None else None,
            },
        }, f, indent=2)

    with open(QC_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "query_cells_total": int(query_b.n_obs),
            "query_cells_kept_core_lineages": int(len(query_row_idx)),
            "healthy_pb_n": int(healthy_pb.n_obs),
            "sample_pb_n": int(query_pb.n_obs),
            "patient_pb_n": int(patient_pb.n_obs),
            "disease_state_n": int(dev_ad.n_obs),
            "ideal_state_n": int(ideal_ad.n_obs),
            "temporal_state_n": int(temp_ad.n_obs) if temp_ad is not None else 0,
            "within_cohort_healthy_cell_types": sorted(query_healthy_gene_centroid.keys()),
            "hallmark_enabled": bool(HALLMARK_GMT is not None),
        }, f, indent=2)

    print("=== 10. Visualizations ===")
    x_pat_all = np.vstack([np.asarray(healthy_pb.X[:, match_mask], dtype=np.float32), np.asarray(patient_pb.X[:, match_mask], dtype=np.float32)])
    obs_pat = pd.concat([
        pd.DataFrame({"dataset": "CIMA", "group": "CIMA healthy", "cell_type": healthy_pb.obs["cell_type"].astype(str).values, "patient_id": "CIMA"}),
        pd.DataFrame({"dataset": "GSE158055_patient_stage", "group": patient_pb.obs["stage5"].astype(str).map(stage5_display).values, "cell_type": patient_pb.obs["cell_type"].astype(str).values, "patient_id": patient_pb.obs["patient_id"].astype(str).values}),
    ], axis=0).reset_index(drop=True)
    pca_pat_model = PCA(n_components=2, random_state=42)
    pcs_pat = pca_pat_model.fit_transform(x_pat_all)
    obs_pat["PC1"] = pcs_pat[:, 0]
    obs_pat["PC2"] = pcs_pat[:, 1]
    var_exp_pat = pca_pat_model.explained_variance_ratio_ * 100
    rows = []
    for i in range(query_pb.n_obs):
        row = query_pb.obs.iloc[i]
        ct = str(row["cell_type"])
        stage5 = str(row["stage5"])
        if ct not in query_healthy_gene_centroid:
            continue
        d = np.asarray(query_healthy_gene_centroid[ct] - query_pb.X[i], dtype=np.float32).ravel()
        rows.append({"cell_type": ct, "stage5": stage5, "distance_to_gsehealthy": float(np.linalg.norm(d[match_mask]))})
    dist_df = pd.DataFrame(rows)
    present_dist = [s for s in stage5_order_all if s in set(dist_df["stage5"].astype(str))]
    ratio_rows = []
    for ct in CELL_TYPES:
        if ct not in query_healthy_gene_centroid:
            continue
        for sev_prefix, prog_stage, conv_stage in [("MM", "mm_progression", "mm_convalescence"), ("SC", "sc_progression", "sc_convalescence")]:
            prog_idx = ((patient_pb.obs["cell_type"].astype(str) == ct).values & (patient_pb.obs["stage5"].astype(str) == prog_stage).values)
            conv_idx = ((patient_pb.obs["cell_type"].astype(str) == ct).values & (patient_pb.obs["stage5"].astype(str) == conv_stage).values)
            if prog_idx.sum() == 0 or conv_idx.sum() == 0:
                continue
            healthy_ref = query_healthy_gene_centroid[ct]
            prog_states = np.asarray(patient_pb.X[prog_idx], dtype=np.float32)
            conv_states = np.asarray(patient_pb.X[conv_idx], dtype=np.float32)
            prog_dist = np.linalg.norm((prog_states - healthy_ref[None, :])[:, match_mask], axis=1)
            conv_dist = np.linalg.norm((conv_states - healthy_ref[None, :])[:, match_mask], axis=1)
            for d in prog_dist:
                ratio_rows.append({"cell_type": ct, "stage_group": prog_stage, "distance": float(d), "recovery_ratio": np.nan})
            for d in conv_dist:
                ratio_rows.append({"cell_type": ct, "stage_group": conv_stage, "distance": float(d), "recovery_ratio": np.nan})
            prog_mean = prog_dist.mean()
            conv_mean = conv_dist.mean()
            rr = (prog_mean - conv_mean) / prog_mean if prog_mean > 1e-12 else np.nan
            ratio_rows.append({"cell_type": ct, "stage_group": f"{sev_prefix}_pair", "distance": np.nan, "recovery_ratio": float(rr)})
    ratio_df = pd.DataFrame(ratio_rows)
    ratio_df.to_csv(RECOVERY_RATIO_CSV, index=False)
    pair_df = ratio_df[ratio_df["stage_group"].astype(str).str.endswith("_pair")].copy()

    if temp_ad is not None and temp_ad.n_obs > 0:
        temp_ratio_df = temp_ad.obs.copy()
        temp_ratio_df["temporal_recovery_ratio"] = np.where(
            temp_ratio_df["pre_deviation_l2"].astype(float) > 1e-12,
            (temp_ratio_df["pre_deviation_l2"].astype(float) - temp_ratio_df["post_deviation_l2"].astype(float)) / temp_ratio_df["pre_deviation_l2"].astype(float),
            np.nan,
        )
        temp_ratio_df.to_csv(TEMPORAL_RATIO_CSV, index=False)

    try:
        ref_b.file.close()
    except Exception:
        pass
    try:
        query_b.file.close()
    except Exception:
        pass

    print("Done.")
    print(f"Saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
