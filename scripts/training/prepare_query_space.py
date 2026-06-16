from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd


CELL_TYPES = ["B", "CD4T", "CD8T", "Myeloid", "NK"]
STAGE5_KEYS = ["healthy_control", "mm_progression", "mm_convalescence", "sc_progression", "sc_convalescence"]



def get_default_input_paths(base_dir: str | Path) -> Dict[str, Path]:
    base = Path(base_dir)
    return {
        "gse158055_disease": base / "GSE158055/deviation_output/gse158055_disease_state.h5ad",
        "gse158055_ideal": base / "GSE158055/deviation_output/gse158055_ideal_state.h5ad",
        "gse265753_disease": base / "GSE265753/deviation_output/gse265753_disease_state.h5ad",
        "gse265753_ideal": base / "GSE265753/deviation_output/gse265753_ideal_state.h5ad",
        "gse265753_observed": base / "GSE265753/deviation_output/gse265753_observed_state.h5ad",
        "itcm_pair_state": base / "ITCM/itcm_preproc/itcm_pair_state.h5ad",
    }


def get_rank_layer(adata: ad.AnnData) -> np.ndarray:
    if "rank_signed" not in adata.layers:
        raise KeyError("Missing layers['rank_signed']")
    return np.asarray(adata.layers["rank_signed"], dtype=np.float32)


def maybe_filter_matching_genes(adata: ad.AnnData) -> List[str]:
    genes = np.asarray(adata.var_names.astype(str))
    if "use_for_matching" in adata.var.columns:
        mask = adata.var["use_for_matching"].values.astype(bool)
        genes = genes[mask]
    return genes.tolist()


def get_obsm_by_names(adata: ad.AnnData, key: str, names_key: str, selected_names: List[str]) -> np.ndarray:
    if key not in adata.obsm:
        raise KeyError(f"Missing obsm['{key}']")
    if names_key not in adata.uns:
        raise KeyError(f"Missing uns['{names_key}']")
    arr = np.asarray(adata.obsm[key], dtype=np.float32)
    all_names = list(map(str, adata.uns[names_key]))
    idx_map = {n: i for i, n in enumerate(all_names)}
    missing = [n for n in selected_names if n not in idx_map]
    if missing:
        raise KeyError(f"Missing names in {names_key}: {missing[:5]}")
    use_idx = [idx_map[n] for n in selected_names]
    return arr[:, use_idx]


def zscore_from_ref(x: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = ref.mean(axis=0, keepdims=True)
    sd = ref.std(axis=0, keepdims=True) + eps
    out = (x - mu) / sd
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def summarize_array(name: str, x: np.ndarray) -> Dict:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return {"name": name, "shape": list(x.shape), "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "name": name,
        "shape": list(x.shape),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def infer_stage5_from_state_id(state_id: str) -> str:
    s = str(state_id)
    for ct in CELL_TYPES:
        suffix = f"_{ct}"
        if not s.endswith(suffix):
            continue
        trunk = s[: -len(suffix)]
        for stage in STAGE5_KEYS:
            token = f"_{stage}"
            if trunk.endswith(token):
                return stage
    return "NA"



def build_training_panel(dev_158: ad.AnnData, dev_265: ad.AnnData, itcm_pair: ad.AnnData) -> Tuple[List[str], List[str], List[str]]:
    genes_158 = set(maybe_filter_matching_genes(dev_158))
    genes_265 = set(maybe_filter_matching_genes(dev_265))
    genes_itcm = set(maybe_filter_matching_genes(itcm_pair))
    shared_genes = sorted(genes_158 & genes_265 & genes_itcm)
    if len(shared_genes) == 0:
        raise ValueError("No shared genes across GSE158055 disease, GSE265753 disease, and ITCM pair state.")

    paths_158 = set(map(str, dev_158.uns["pathway_names"]))
    paths_265 = set(map(str, dev_265.uns["pathway_names"]))
    paths_itcm = set(map(str, itcm_pair.uns["pathway_names"]))
    shared_paths = sorted(paths_158 & paths_265 & paths_itcm)
    if len(shared_paths) == 0:
        raise ValueError("No shared pathways across training datasets and ITCM.")

    tfs_158 = set(map(str, dev_158.uns["tf_names"]))
    tfs_265 = set(map(str, dev_265.uns["tf_names"]))
    tfs_itcm = set(map(str, itcm_pair.uns["tf_names"]))
    shared_tfs = sorted(tfs_158 & tfs_265 & tfs_itcm)
    if len(shared_tfs) == 0:
        raise ValueError("No shared TFs across training datasets and ITCM.")

    return shared_genes, shared_paths, shared_tfs



def extract_views(adata: ad.AnnData, shared_genes: List[str], shared_paths: List[str], shared_tfs: List[str]) -> Dict[str, np.ndarray]:
    gene_all = get_rank_layer(adata)
    gene_idx = [adata.var_names.get_loc(g) for g in shared_genes]
    gene = gene_all[:, gene_idx].astype(np.float32)
    path = get_obsm_by_names(adata, "X_path_progeny", "pathway_names", shared_paths)
    tf = get_obsm_by_names(adata, "X_tf_dorothea", "tf_names", shared_tfs)
    return {"gene": gene, "path": path, "tf": tf}



def build_pretrain_units_from_158055(
    dev_158: ad.AnnData,
    ideal_158: ad.AnnData,
    v_dev: Dict[str, np.ndarray],
    v_ideal: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    dev_obs = dev_158.obs.reset_index(drop=True).copy()
    ideal_obs = ideal_158.obs.reset_index(drop=True).copy()

    for col in ["state_id", "patient_id", "cell_type"]:
        if col not in dev_obs.columns:
            raise KeyError(f"GSE158055 disease_state is missing obs['{col}']")
    if "pre_state_id" not in ideal_obs.columns:
        raise KeyError("GSE158055 ideal_state is missing obs['pre_state_id']")

    dev_obs["state_id"] = dev_obs["state_id"].astype(str)
    ideal_obs["pre_state_id"] = ideal_obs["pre_state_id"].astype(str)
    ideal_index = build_ideal_index(ideal_obs, id_col="pre_state_id")

    rows = []
    pre_gene, pre_path, pre_tf = [], [], []
    ideal_gene, ideal_path, ideal_tf = [], [], []

    skipped_missing_ideal = 0
    for i, row in dev_obs.iterrows():
        if str(row.get("state_kind", "disease")) != "disease":
            continue
        pre_sid = str(row["state_id"])
        if pre_sid not in ideal_index:
            skipped_missing_ideal += 1
            continue
        ideal_idx = ideal_index[pre_sid]
        ideal_row = ideal_obs.iloc[ideal_idx]
        ideal_l2 = ideal_row.get("ideal_l2", ideal_row.get("recovery_l2", np.nan))
        rows.append({
            "bundle_idx": len(rows),
            "role": "pretrain",
            "dataset": "GSE158055",
            "patient_id": str(row.get("patient_id", "NA")),
            "cell_type": str(row.get("cell_type", "NA")),
            "pre_state_id": pre_sid,
            "ideal_state_id": str(ideal_row.get("ideal_id", f"ideal__{pre_sid}")),
            "sample_id": str(row.get("sample_id", "NA")),
            "stage5": str(row.get("stage5", infer_stage5_from_state_id(pre_sid))),
            "severity_norm": str(row.get("severity_norm", "NA")),
            "sample_time_norm": str(row.get("sample_time_norm", "NA")),
            "pre_deviation_l2": float(row.get("deviation_l2", np.nan)),
            "ideal_l2": float(ideal_l2),
        })
        pre_gene.append(v_dev["gene"][i])
        pre_path.append(v_dev["path"][i])
        pre_tf.append(v_dev["tf"][i])
        ideal_gene.append(v_ideal["gene"][ideal_idx])
        ideal_path.append(v_ideal["path"][ideal_idx])
        ideal_tf.append(v_ideal["tf"][ideal_idx])

    if len(rows) == 0:
        raise ValueError("No valid GSE158055 pretrain states constructed.")
    if skipped_missing_ideal > 0:
        print(f"[WARN] GSE158055: skipped {skipped_missing_ideal} disease rows because matched ideal_state was not found.")

    return pd.DataFrame(rows), {
        "pretrain_q_pre_gene": np.vstack(pre_gene).astype(np.float32),
        "pretrain_q_pre_path": np.vstack(pre_path).astype(np.float32),
        "pretrain_q_pre_tf": np.vstack(pre_tf).astype(np.float32),
        "pretrain_q_ideal_gene": np.vstack(ideal_gene).astype(np.float32),
        "pretrain_q_ideal_path": np.vstack(ideal_path).astype(np.float32),
        "pretrain_q_ideal_tf": np.vstack(ideal_tf).astype(np.float32),
    }



def build_ideal_index(ideal_obs: pd.DataFrame, id_col: str = "pre_state_id") -> Dict[str, int]:
    out = {}
    for i, sid in enumerate(ideal_obs[id_col].astype(str).tolist()):
        if sid not in out:
            out[sid] = i
    return out


def build_train_units_from_265753(
    dev_265: ad.AnnData,
    ideal_265: ad.AnnData,
    obs_265: ad.AnnData,
    v_dev: Dict[str, np.ndarray],
    v_ideal: Dict[str, np.ndarray],
    v_obs: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    dev_obs = dev_265.obs.reset_index(drop=True).copy()
    ideal_obs = ideal_265.obs.reset_index(drop=True).copy()
    obs_obs = obs_265.obs.reset_index(drop=True).copy()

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
    skipped_missing_pre = 0
    skipped_missing_ideal = 0

    for i, row in obs_obs.iterrows():
        pre_sid = str(row["pre_state_id"])
        post_sid = str(row["post_state_id"])
        if pre_sid not in state2idx:
            skipped_missing_pre += 1
            continue
        if pre_sid not in ideal_pre2idx:
            skipped_missing_ideal += 1
            continue

        pre_idx = state2idx[pre_sid]
        ideal_idx = ideal_pre2idx[pre_sid]
        pre_row = dev_obs.iloc[pre_idx]
        post_timepoint = str(row.get("post_timepoint", "post"))
        obs_ideal_cos = row.get("obs_ideal_cosine", np.nan)
        if pd.isna(obs_ideal_cos):
            obs_ideal_cos = cosine_1d(v_obs["gene"][i], v_ideal["gene"][ideal_idx])

        rows.append({
            "bundle_idx": len(rows),
            "role": "train",
            "dataset": "GSE265753",
            "patient_id": str(row.get("patient_id", pre_row.get("patient_id", "NA"))),
            "cell_type": str(row.get("cell_type", pre_row.get("cell_type", "NA"))),
            "pre_state_id": pre_sid,
            "obs_state_id": str(row["recovery_id"]),
            "ideal_state_id": str(ideal_obs.iloc[ideal_idx].get("ideal_id", f"ideal__{pre_sid}")),
            "post_state_id": post_sid,
            "recovery_id": str(row["recovery_id"]),
            "recovery_kind": str(row.get("recovery_kind", "observed_paired_recovery")),
            "treatment_group": str(row.get("treatment_group", pre_row.get("treatment_group", "NA"))),
            "set_group": str(pre_row.get("set_group", "NA")),
            "timepoint_pre": str(pre_row.get("timepoint", "pre")),
            "timepoint_post": post_timepoint,
            "pre_deviation_l2": float(row.get("pre_deviation_l2", np.nan)),
            "post_deviation_l2": float(row.get("post_deviation_l2", np.nan)),
            "obs_l2": float(row.get("recovery_l2", np.nan)),
            "ideal_l2": float(ideal_obs.iloc[ideal_idx].get("recovery_l2", np.nan)),
            "obs_ideal_cosine": float(obs_ideal_cos),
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
        raise ValueError("No valid GSE265753 train units constructed.")
    if skipped_missing_pre > 0:
        print(f"[WARN] GSE265753: skipped {skipped_missing_pre} observed rows because pre_state_id was not found in disease_state.")
    if skipped_missing_ideal > 0:
        print(f"[WARN] GSE265753: skipped {skipped_missing_ideal} observed rows because pre_state_id was not found in ideal_state.")

    return pd.DataFrame(rows), {
        "train_q_pre_gene": np.vstack(pre_gene).astype(np.float32),
        "train_q_pre_path": np.vstack(pre_path).astype(np.float32),
        "train_q_pre_tf": np.vstack(pre_tf).astype(np.float32),
        "train_q_obs_gene": np.vstack(obs_gene).astype(np.float32),
        "train_q_obs_path": np.vstack(obs_path).astype(np.float32),
        "train_q_obs_tf": np.vstack(obs_tf).astype(np.float32),
        "train_q_ideal_gene": np.vstack(ideal_gene).astype(np.float32),
        "train_q_ideal_path": np.vstack(ideal_path).astype(np.float32),
        "train_q_ideal_tf": np.vstack(ideal_tf).astype(np.float32),
    }



def build_itcm_pair_and_ingredient_arrays(itcm_pair: ad.AnnData, v_pair: Dict[str, np.ndarray]):
    itcm_meta = itcm_pair.obs.reset_index(drop=True).copy()
    if "ingredient_id" not in itcm_meta.columns:
        raise KeyError("ITCM pair state must have obs['ingredient_id']")
    itcm_meta["ingredient_id"] = itcm_meta["ingredient_id"].astype(str)
    itcm_meta["bank_type"] = "pair"

    pair_arrays = {
        "itcm_pair_gene": v_pair["gene"].astype(np.float32),
        "itcm_pair_path": v_pair["path"].astype(np.float32),
        "itcm_pair_tf": v_pair["tf"].astype(np.float32),
    }

    rows = []
    ing_gene, ing_path, ing_tf = [], [], []
    for ing, idx in itcm_meta.groupby("ingredient_id", observed=True).indices.items():
        idx = list(idx)
        first = itcm_meta.loc[idx[0]]
        rows.append({
            "bank_type": "ingredient",
            "ingredient_id": str(ing),
            "ingredient_name_en": str(first.get("ingredient_name_en", "")),
            "ingredient_name_zh": str(first.get("ingredient_name_zh", "")),
            "PUBCHEM_CID": str(first.get("PUBCHEM_CID", "")),
            "dose": str(first.get("dose", "")),
            "cSMILES": str(first.get("cSMILES", "")),
            "iSMILES": str(first.get("iSMILES", "")),
            "n_pairs": int(len(idx)),
        })
        ing_gene.append(np.asarray(v_pair["gene"][idx]).mean(axis=0))
        ing_path.append(np.asarray(v_pair["path"][idx]).mean(axis=0))
        ing_tf.append(np.asarray(v_pair["tf"][idx]).mean(axis=0))

    ing_meta = pd.DataFrame(rows)
    ing_arrays = {
        "itcm_ing_gene": np.vstack(ing_gene).astype(np.float32),
        "itcm_ing_path": np.vstack(ing_path).astype(np.float32),
        "itcm_ing_tf": np.vstack(ing_tf).astype(np.float32),
    }

    all_itcm_meta = pd.concat([itcm_meta, ing_meta], axis=0, ignore_index=True, sort=False)
    return all_itcm_meta, pair_arrays, ing_arrays



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="data/runs/trainprep")
    parser.add_argument("--clip-z", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_input_paths(args.base_dir)
    print("Loading state files...")
    for k, v in paths.items():
        print(f"  {k}: {v}")
        if not v.exists():
            raise FileNotFoundError(f"Missing required file: {v}")

    dev_158 = ad.read_h5ad(paths["gse158055_disease"])
    ideal_158 = ad.read_h5ad(paths["gse158055_ideal"])
    dev_265 = ad.read_h5ad(paths["gse265753_disease"])
    ideal_265 = ad.read_h5ad(paths["gse265753_ideal"])
    obs_265 = ad.read_h5ad(paths["gse265753_observed"])
    itcm_pair = ad.read_h5ad(paths["itcm_pair_state"])

    print("Building frozen training feature panel...")
    shared_genes, shared_paths, shared_tfs = build_training_panel(dev_158, dev_265, itcm_pair)
    print(f"  shared_genes    : {len(shared_genes)}")
    print(f"  shared_pathways : {len(shared_paths)}")
    print(f"  shared_tfs      : {len(shared_tfs)}")

    print("Extracting views under the frozen panel...")
    v_dev_158 = extract_views(dev_158, shared_genes, shared_paths, shared_tfs)
    v_ideal_158 = extract_views(ideal_158, shared_genes, shared_paths, shared_tfs)
    v_dev_265 = extract_views(dev_265, shared_genes, shared_paths, shared_tfs)
    v_ideal_265 = extract_views(ideal_265, shared_genes, shared_paths, shared_tfs)
    v_obs_265 = extract_views(obs_265, shared_genes, shared_paths, shared_tfs)
    v_itcm_pair = extract_views(itcm_pair, shared_genes, shared_paths, shared_tfs)

    print("Standardizing pathway / TF views using ITCM pair state as reference...")
    ref_path = v_itcm_pair["path"].copy()
    ref_tf = v_itcm_pair["tf"].copy()
    for d in [v_dev_158, v_ideal_158, v_dev_265, v_ideal_265, v_obs_265, v_itcm_pair]:
        d["path"] = zscore_from_ref(d["path"], ref_path)
        d["tf"] = zscore_from_ref(d["tf"], ref_tf)
        if args.clip_z is not None and args.clip_z > 0:
            d["path"] = np.clip(d["path"], -args.clip_z, args.clip_z)
            d["tf"] = np.clip(d["tf"], -args.clip_z, args.clip_z)

    print("Building GSE158055 pretrain units...")
    meta_158, arr_158 = build_pretrain_units_from_158055(dev_158, ideal_158, v_dev_158, v_ideal_158)
    print(f"  built pretrain units: {len(meta_158)}")

    print("Building GSE265753 train units...")
    meta_265, arr_265 = build_train_units_from_265753(dev_265, ideal_265, obs_265, v_dev_265, v_ideal_265, v_obs_265)
    print(f"  built train units: {len(meta_265)}")

    print("Preparing ITCM pair/ingredient arrays...")
    itcm_meta, itcm_pair_arrays, itcm_ing_arrays = build_itcm_pair_and_ingredient_arrays(itcm_pair, v_itcm_pair)

    query_meta = pd.concat([meta_158, meta_265], axis=0, ignore_index=True)

    print("Saving space bundle...")
    np.savez_compressed(out_dir / "space_bundle.npz", **arr_158, **arr_265, **itcm_pair_arrays, **itcm_ing_arrays)
    query_meta.to_csv(out_dir / "query_meta.csv", index=False)
    itcm_meta.to_csv(out_dir / "itcm_meta.csv", index=False)

    feature_panel = {
        "panel_name": "train_panel_158055_265753_itcm",
        "datasets_used": ["GSE158055", "GSE265753", "ITCM"],
        "shared_genes": shared_genes,
        "shared_pathways": shared_paths,
        "shared_tfs": shared_tfs,
        "n_pretrain_queries": int(len(meta_158)),
        "n_train_queries": int(len(meta_265)),
        "n_itcm_pairs": int((itcm_meta["bank_type"] == "pair").sum()),
        "n_itcm_ingredients": int((itcm_meta["bank_type"] == "ingredient").sum()),
    }
    with open(out_dir / "feature_panel.json", "w", encoding="utf-8") as f:
        json.dump(feature_panel, f, indent=2)

    print("Summary:")
    for name, arr in {**arr_158, **arr_265, **itcm_pair_arrays, **itcm_ing_arrays}.items():
        s = summarize_array(name, arr)
        print(f"  {name:24s} shape={tuple(s['shape'])} mean={s['mean']:.4f} std={s['std']:.4f}")

    print(f"Saved training-prep bundle to: {out_dir}")


if __name__ == "__main__":
    main()
