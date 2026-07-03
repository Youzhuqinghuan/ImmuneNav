from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd


CELL_TYPES = ["B", "CD4T", "CD8T", "Myeloid", "NK"]

DATASET_CONFIGS = {
    "GSE273975": {
        "external_disease": "data/GSE273975/deviation_output/gse273975_disease_state.h5ad",
        "external_ideal": "data/GSE273975/deviation_output/gse273975_ideal_state.h5ad",
        "external_observed": "data/GSE273975/deviation_output/gse273975_observed_state.h5ad",
        "out_dir": "outputs/runs/external_gse273975",
    },
    "GSE174609": {
        "external_disease": "data/GSE174609/deviation_output/gse174609_disease_state.h5ad",
        "external_ideal": "data/GSE174609/deviation_output/gse174609_ideal_state.h5ad",
        "external_observed": "data/GSE174609/deviation_output/gse174609_observed_state.h5ad",
        "out_dir": "outputs/runs/external_gse174609",
    },
    "GSE226598": {
        "external_disease": "outputs/GSE226598/deviation_output/gse226598_disease_state.h5ad",
        "external_ideal": "outputs/GSE226598/deviation_output/gse226598_ideal_state.h5ad",
        "external_observed": "outputs/GSE226598/deviation_output/gse226598_observed_state.h5ad",
        "out_dir": "outputs/runs/external_gse226598",
    },
    "E-GEAD-635": {
        "external_disease": "outputs/E-GEAD-635/deviation_output/e-gead-635_disease_state.h5ad",
        "external_ideal": "outputs/E-GEAD-635/deviation_output/e-gead-635_ideal_state.h5ad",
        "external_observed": "outputs/E-GEAD-635/deviation_output/e-gead-635_observed_state.h5ad",
        "out_dir": "outputs/runs/external_egead635",
    },
    "GSE168732": {
        "external_disease": "outputs/GSE168732/deviation_output/gse168732_disease_state.h5ad",
        "external_ideal": "outputs/GSE168732/deviation_output/gse168732_ideal_state.h5ad",
        "external_observed": "outputs/GSE168732/deviation_output/gse168732_observed_state.h5ad",
        "out_dir": "outputs/runs/external_gse168732",
    },
}


def get_dataset_config(dataset: str) -> dict:
    key = str(dataset).upper()
    if key not in DATASET_CONFIGS:
        raise KeyError(f"Unsupported external dataset: {dataset}. Supported: {sorted(DATASET_CONFIGS)}")
    return DATASET_CONFIGS[key]


def get_rank_layer(adata: ad.AnnData) -> np.ndarray:
    if "rank_signed" not in adata.layers:
        raise KeyError("Missing layers['rank_signed']")
    return np.asarray(adata.layers["rank_signed"], dtype=np.float32)


def zscore_from_ref(x: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = ref.mean(axis=0, keepdims=True)
    sd = ref.std(axis=0, keepdims=True) + eps
    out = (x - mu) / sd
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)


def extract_gene_view_with_fill(adata: ad.AnnData, selected_genes: List[str]) -> Tuple[np.ndarray, List[str]]:
    gene_all = get_rank_layer(adata)
    idx_map = {str(g): i for i, g in enumerate(adata.var_names.astype(str))}
    out = np.zeros((adata.n_obs, len(selected_genes)), dtype=np.float32)
    missing = []
    for j, g in enumerate(selected_genes):
        i = idx_map.get(str(g))
        if i is None:
            missing.append(str(g))
            continue
        out[:, j] = gene_all[:, i]
    return out, missing


def extract_obsm_with_fill(adata: ad.AnnData, key: str, names_key: str, selected_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    if key not in adata.obsm:
        raise KeyError(f"Missing obsm['{key}']")
    if names_key not in adata.uns:
        raise KeyError(f"Missing uns['{names_key}']")
    arr = np.asarray(adata.obsm[key], dtype=np.float32)
    all_names = list(map(str, adata.uns[names_key]))
    idx_map = {n: i for i, n in enumerate(all_names)}
    out = np.zeros((adata.n_obs, len(selected_names)), dtype=np.float32)
    missing = []
    for j, n in enumerate(selected_names):
        i = idx_map.get(str(n))
        if i is None:
            missing.append(str(n))
            continue
        out[:, j] = arr[:, i]
    return out, missing


def extract_views(adata: ad.AnnData, shared_genes: List[str], shared_paths: List[str], shared_tfs: List[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, List[str]]]:
    gene, miss_gene = extract_gene_view_with_fill(adata, shared_genes)
    path, miss_path = extract_obsm_with_fill(adata, "X_path_progeny", "pathway_names", shared_paths)
    tf, miss_tf = extract_obsm_with_fill(adata, "X_tf_dorothea", "tf_names", shared_tfs)
    missing = {
        "genes": miss_gene,
        "pathways": miss_path,
        "tfs": miss_tf,
    }
    return {"gene": gene, "path": path, "tf": tf}, missing


def build_ideal_index(ideal_obs: pd.DataFrame, id_col: str = "pre_state_id") -> Dict[str, int]:
    out = {}
    for i, sid in enumerate(ideal_obs[id_col].astype(str).tolist()):
        if sid not in out:
            out[sid] = i
    return out


def build_external_units(
    dev_ext: ad.AnnData,
    ideal_ext: ad.AnnData,
    obs_ext: ad.AnnData,
    v_dev: Dict[str, np.ndarray],
    v_ideal: Dict[str, np.ndarray],
    v_obs: Dict[str, np.ndarray],
) -> tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    dev_obs = dev_ext.obs.reset_index(drop=True).copy()
    ideal_obs = ideal_ext.obs.reset_index(drop=True).copy()
    obs_obs = obs_ext.obs.reset_index(drop=True).copy()

    dev_obs["state_id"] = dev_obs["state_id"].astype(str)
    ideal_obs["pre_state_id"] = ideal_obs["pre_state_id"].astype(str)
    ideal_obs["ideal_id"] = ideal_obs["ideal_id"].astype(str)
    obs_obs["pre_state_id"] = obs_obs["pre_state_id"].astype(str)
    obs_obs["post_state_id"] = obs_obs["post_state_id"].astype(str)
    obs_obs["recovery_id"] = obs_obs["recovery_id"].astype(str)

    state2idx = {sid: i for i, sid in enumerate(dev_obs["state_id"].tolist())}
    ideal_pre2idx = build_ideal_index(ideal_obs, id_col="pre_state_id")

    rows = []
    pre_gene, pre_path, pre_tf = [], [], []
    obs_gene, obs_path, obs_tf = [], [], []
    ideal_gene, ideal_path, ideal_tf = [], [], []

    skipped = 0
    for i, row in obs_obs.iterrows():
        pre_sid = str(row["pre_state_id"])
        if pre_sid not in state2idx or pre_sid not in ideal_pre2idx:
            skipped += 1
            continue
        pre_idx = state2idx[pre_sid]
        ideal_idx = ideal_pre2idx[pre_sid]
        pre_row = dev_obs.iloc[pre_idx]
        rows.append({
            "bundle_idx": len(rows),
            "role": "external",
            "dataset": str(row.get("dataset", "GSE273975")),
            "patient_id": str(row.get("patient_id", pre_row.get("patient_id", "NA"))),
            "cell_type": str(row.get("cell_type", pre_row.get("cell_type", "NA"))),
            "pre_state_id": pre_sid,
            "obs_state_id": str(row["recovery_id"]),
            "ideal_state_id": str(ideal_obs.iloc[ideal_idx].get("ideal_id", f"ideal__{pre_sid}")),
            "post_state_id": str(row["post_state_id"]),
            "recovery_id": str(row["recovery_id"]),
            "recovery_kind": str(row.get("recovery_kind", "observed_paired_recovery")),
            "treatment_group": str(row.get("treatment_group", pre_row.get("treatment_group", "NA"))),
            "set_group": str(pre_row.get("set_group", "NA")),
            "timepoint_pre": str(pre_row.get("timepoint", "pre")),
            "timepoint_post": str(row.get("post_timepoint", "post")),
            "pre_deviation_l2": float(row.get("pre_deviation_l2", np.nan)),
            "post_deviation_l2": float(row.get("post_deviation_l2", np.nan)),
            "obs_l2": float(row.get("recovery_l2", np.nan)),
            "ideal_l2": float(ideal_obs.iloc[ideal_idx].get("recovery_l2", np.nan)),
            "obs_ideal_cosine": float(row.get("obs_ideal_cosine", np.nan)),
        })
        pre_gene.append(v_dev["gene"][pre_idx])
        pre_path.append(v_dev["path"][pre_idx])
        pre_tf.append(v_dev["tf"][pre_idx])
        obs_gene.append(v_obs["gene"][i])
        obs_path.append(v_obs["path"][i])
        obs_tf.append(v_obs["tf"][i])
        ideal_gene.append(v_ideal["gene"][ideal_idx])
        ideal_path.append(v_ideal["path"][ideal_idx])
        ideal_tf.append(v_ideal["tf"][ideal_idx])

    if len(rows) == 0:
        raise ValueError("No valid external units constructed.")
    if skipped > 0:
        print(f"[WARN] skipped {skipped} observed rows without matched pre/ideal states")

    return pd.DataFrame(rows), {
        "ext_q_pre_gene": np.vstack(pre_gene).astype(np.float32),
        "ext_q_pre_path": np.vstack(pre_path).astype(np.float32),
        "ext_q_pre_tf": np.vstack(pre_tf).astype(np.float32),
        "ext_q_obs_gene": np.vstack(obs_gene).astype(np.float32),
        "ext_q_obs_path": np.vstack(obs_path).astype(np.float32),
        "ext_q_obs_tf": np.vstack(obs_tf).astype(np.float32),
        "ext_q_ideal_gene": np.vstack(ideal_gene).astype(np.float32),
        "ext_q_ideal_path": np.vstack(ideal_path).astype(np.float32),
        "ext_q_ideal_tf": np.vstack(ideal_tf).astype(np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="GSE273975", choices=sorted(DATASET_CONFIGS))
    ap.add_argument("--feature-panel", type=str, default="outputs/runs/trainprep/feature_panel.json")
    ap.add_argument("--itcm-pair-state", type=str, default="outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad")
    ap.add_argument("--external-disease", type=str, default=None)
    ap.add_argument("--external-ideal", type=str, default=None)
    ap.add_argument("--external-observed", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--clip-z", type=float, default=5.0)
    args = ap.parse_args()

    cfg = get_dataset_config(args.dataset)
    args.external_disease = args.external_disease or cfg["external_disease"]
    args.external_ideal = args.external_ideal or cfg["external_ideal"]
    args.external_observed = args.external_observed or cfg["external_observed"]
    args.out_dir = args.out_dir or cfg["out_dir"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.feature_panel, "r", encoding="utf-8") as f:
        panel = json.load(f)
    shared_genes = list(panel["shared_genes"])
    shared_paths = list(panel["shared_pathways"])
    shared_tfs = list(panel["shared_tfs"])

    dev_ext = ad.read_h5ad(args.external_disease)
    ideal_ext = ad.read_h5ad(args.external_ideal)
    obs_ext = ad.read_h5ad(args.external_observed)
    itcm_pair = ad.read_h5ad(args.itcm_pair_state)

    v_dev, miss_dev = extract_views(dev_ext, shared_genes, shared_paths, shared_tfs)
    v_ideal, miss_ideal = extract_views(ideal_ext, shared_genes, shared_paths, shared_tfs)
    v_obs, miss_obs = extract_views(obs_ext, shared_genes, shared_paths, shared_tfs)
    v_itcm, miss_itcm = extract_views(itcm_pair, shared_genes, shared_paths, shared_tfs)

    if len(miss_itcm["genes"]) or len(miss_itcm["pathways"]) or len(miss_itcm["tfs"]):
        raise ValueError("ITCM pair state is missing frozen-panel features; check feature_panel / ITCM consistency.")

    ref_path = v_itcm["path"].copy()
    ref_tf = v_itcm["tf"].copy()
    for d in [v_dev, v_ideal, v_obs]:
        d["path"] = zscore_from_ref(d["path"], ref_path)
        d["tf"] = zscore_from_ref(d["tf"], ref_tf)
        if args.clip_z is not None and args.clip_z > 0:
            d["path"] = np.clip(d["path"], -args.clip_z, args.clip_z)
            d["tf"] = np.clip(d["tf"], -args.clip_z, args.clip_z)

    ext_meta, ext_arrays = build_external_units(dev_ext, ideal_ext, obs_ext, v_dev, v_ideal, v_obs)
    np.savez_compressed(out_dir / "external_bundle.npz", **ext_arrays)
    ext_meta.to_csv(out_dir / "external_query_meta.csv", index=False)

    summary = {
        "dataset": str(ext_meta["dataset"].iloc[0]),
        "n_external_queries": int(len(ext_meta)),
        "n_external_patients": int(ext_meta["patient_id"].nunique()),
        "cell_types": sorted(ext_meta["cell_type"].astype(str).unique().tolist()),
        "shared_genes_frozen": int(len(shared_genes)),
        "shared_pathways_frozen": int(len(shared_paths)),
        "shared_tfs_frozen": int(len(shared_tfs)),
        "missing_external_genes_disease": int(len(miss_dev["genes"])),
        "missing_external_genes_ideal": int(len(miss_ideal["genes"])),
        "missing_external_genes_observed": int(len(miss_obs["genes"])),
        "missing_external_pathways_disease": int(len(miss_dev["pathways"])),
        "missing_external_pathways_ideal": int(len(miss_ideal["pathways"])),
        "missing_external_pathways_observed": int(len(miss_obs["pathways"])),
        "missing_external_tfs_disease": int(len(miss_dev["tfs"])),
        "missing_external_tfs_ideal": int(len(miss_ideal["tfs"])),
        "missing_external_tfs_observed": int(len(miss_obs["tfs"])),
        "zero_fill_policy": "Missing external frozen-panel features were filled with 0.0 (neutral value).",
        "example_missing_genes": miss_dev["genes"][:20],
    }
    with open(out_dir / "external_prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Done.")
    print(f"Saved external bundle to: {out_dir}")
    print(f"Missing external genes (disease/ideal/observed): {len(miss_dev['genes'])}/{len(miss_ideal['genes'])}/{len(miss_obs['genes'])}")
    print(f"Missing external pathways (disease/ideal/observed): {len(miss_dev['pathways'])}/{len(miss_ideal['pathways'])}/{len(miss_obs['pathways'])}")
    print(f"Missing external TFs (disease/ideal/observed): {len(miss_dev['tfs'])}/{len(miss_ideal['tfs'])}/{len(miss_obs['tfs'])}")


if __name__ == "__main__":
    main()
