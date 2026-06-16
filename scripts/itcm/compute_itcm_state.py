from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import anndata as ad
import decoupler as dc
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def signed_rank_like_gse(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return np.zeros_like(x, dtype=np.float32)
    r = rankdata(x, method="average")
    r = 2 * (r - 1) / (len(x) - 1) - 1
    return r.astype(np.float32)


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


def compute_activity_matrix_from_net(adata_pb: ad.AnnData, net: pd.DataFrame, *, source: str, target: str, weight: str, method: str) -> pd.DataFrame:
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


def compute_combined_activities(adata_pb: ad.AnnData, progeny_path: Path, hallmark_gmt: Path | None) -> tuple[pd.DataFrame, dict]:
    mats = []
    meta = {}

    progeny = pd.read_csv(progeny_path).copy()
    progeny["source"] = progeny["source"].astype(str).map(lambda x: f"PROGENY__{x}")
    mats.append(compute_activity_matrix_from_net(adata_pb, progeny, source="source", target="target", weight="weight", method="mlm"))
    meta["progeny"] = sorted(progeny["source"].astype(str).unique().tolist())

    if hallmark_gmt is not None and hallmark_gmt.exists():
        hallmark = read_gmt_as_decoupler_net(hallmark_gmt, prefix="HALLMARK__")
        mats.append(compute_activity_matrix_from_net(adata_pb, hallmark, source="source", target="target", weight="weight", method="ulm"))
        meta["hallmark"] = sorted(hallmark["source"].astype(str).unique().tolist())
    else:
        meta["hallmark"] = []

    acts = pd.concat(mats, axis=1)
    acts = acts.loc[:, ~acts.columns.duplicated()].copy()
    meta["pathway_names"] = list(map(str, acts.columns.tolist()))
    return acts, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-dir", type=str, default="data/ITCM/itcm_preproc")
    parser.add_argument("--resources-dir", type=str, default="data/resources")
    parser.add_argument("--hallmark-gmt", type=str, default="data/resources/h.all.v2026.1.Hs.symbols.gmt")
    args = parser.parse_args()

    TARGET_DIR = Path(args.target_dir)
    RESOURCES_DIR = Path(args.resources_dir)
    PROGENY_PATH = RESOURCES_DIR / "progeny_human_top500.csv"
    DOROTHEA_PATH = RESOURCES_DIR / "dorothea_human_ABC.csv"
    HALLMARK_GMT = Path(args.hallmark_gmt) if str(args.hallmark_gmt).strip() else None

    print("1. Loading Data...")
    pairs = pd.read_csv(TARGET_DIR / "itcm_preprocessed.csv")
    pairs["usable_for_model"] = pairs["usable_for_model"].astype(str).str.upper()
    pairs = pairs[pairs["usable_for_model"] == "TRUE"].copy()
    assert len(pairs) > 0, "No usable pairs found after filtering usable_for_model"

    for col in ["treat_sample_id", "control_sample_id", "ingredient_id"]:
        assert col in pairs.columns, f"Missing required column: {col}"
    for col in ["cSMILES", "iSMILES"]:
        if col not in pairs.columns:
            pairs[col] = ""
    pairs["replicate_id"] = pairs["replicate_id"].astype(str)

    expr = pd.read_csv(TARGET_DIR / "expression matrix.txt", sep="\t")
    expr = expr.set_index(expr.columns[0])

    print("2. Normalizing Expression Matrix (log1p)...")
    expr_log = np.log1p(expr).astype(np.float32)
    del expr
    gc.collect()

    print("3. Building Pair AnnData...")
    treat_samples = pairs["treat_sample_id"].values
    control_samples = pairs["control_sample_id"].values
    X_treat = expr_log[treat_samples].T.values.astype(np.float32)
    X_ctrl = expr_log[control_samples].T.values.astype(np.float32)
    X_delta = (X_treat - X_ctrl).astype(np.float32)

    pair_ad = ad.AnnData(
        X=X_delta,
        obs=pairs.copy().reset_index(drop=True),
        var=pd.DataFrame(index=expr_log.index),
    )

    print("4. Computing signed ranks (rank_signed)...")
    pair_ad.layers["rank_signed"] = np.apply_along_axis(signed_rank_like_gse, 1, X_delta)

    print("5. Computing Pathway (PROGENy + optional Hallmark) and TF (DoRothEA) activity...")
    treat_ad = ad.AnnData(X=X_treat, obs=pairs.copy().reset_index(drop=True), var=pd.DataFrame(index=expr_log.index))
    ctrl_ad = ad.AnnData(X=X_ctrl, obs=pairs.copy().reset_index(drop=True), var=pd.DataFrame(index=expr_log.index))

    print("   Running PROGENy + Hallmark...")
    path_t, path_meta = compute_combined_activities(treat_ad, PROGENY_PATH, HALLMARK_GMT)
    path_c, _ = compute_combined_activities(ctrl_ad, PROGENY_PATH, HALLMARK_GMT)
    common_paths = path_t.columns.intersection(path_c.columns)
    path_t = path_t[common_paths]
    path_c = path_c[common_paths]
    pair_ad.obsm["X_path_progeny"] = (path_t.values - path_c.values).astype(np.float32)
    pair_ad.uns["pathway_names"] = list(map(str, common_paths.tolist()))
    pair_ad.uns["pathway_sources"] = {
        "progeny": path_meta["progeny"],
        "hallmark": path_meta["hallmark"],
    }

    print("   Running DoRothEA...")
    dorothea = pd.read_csv(DOROTHEA_PATH)
    tf_t = compute_activity_matrix_from_net(treat_ad, dorothea, source="source", target="target", weight="weight", method="mlm")
    tf_c = compute_activity_matrix_from_net(ctrl_ad, dorothea, source="source", target="target", weight="weight", method="mlm")
    common_tfs = tf_t.columns.intersection(tf_c.columns)
    tf_t = tf_t[common_tfs]
    tf_c = tf_c[common_tfs]
    pair_ad.obsm["X_tf_dorothea"] = (tf_t.values - tf_c.values).astype(np.float32)
    pair_ad.uns["tf_names"] = list(map(str, common_tfs.tolist()))

    pair_ad.uns["view_gene"] = "delta_log = log1p(treat) - log1p(control)"
    pair_ad.uns["view_rank"] = "signed gene rank based on delta"
    pair_ad.uns["view_path"] = "pathway(treat) - pathway(control); pathways are concatenated PROGENy footprints + optional MSigDB Hallmark ULM scores"
    pair_ad.uns["view_tf"] = "tf(treat) - tf(control) (DoRothEA MLM)"

    pair_path = TARGET_DIR / "itcm_pair_state.h5ad"
    pair_ad.write_h5ad(pair_path)
    print(f"Saved: {pair_path}")

    print("6. Aggregating to Ingredient State...")
    obs = pair_ad.obs.reset_index(drop=True)
    rows = []
    X_mean = []
    P_mean = []
    T_mean = []
    for ing, idx in obs.groupby("ingredient_id", observed=True).indices.items():
        idx = list(idx)
        rows.append({
            "ingredient_id": ing,
            "ingredient_name_en": obs.loc[idx[0], "ingredient_name_en"],
            "ingredient_name_zh": obs.loc[idx[0], "ingredient_name_zh"],
            "PUBCHEM_CID": obs.loc[idx[0], "PUBCHEM_CID"],
            "dose": obs.loc[idx[0], "dose"],
            "cSMILES": obs.loc[idx[0], "cSMILES"],
            "iSMILES": obs.loc[idx[0], "iSMILES"],
            "n_reps": len(idx),
        })
        X_mean.append(np.asarray(pair_ad.X[idx]).mean(axis=0))
        P_mean.append(np.asarray(pair_ad.obsm["X_path_progeny"][idx]).mean(axis=0))
        T_mean.append(np.asarray(pair_ad.obsm["X_tf_dorothea"][idx]).mean(axis=0))

    ing_ad = ad.AnnData(
        X=np.vstack(X_mean).astype(np.float32),
        obs=pd.DataFrame(rows),
        var=pair_ad.var.copy(),
    )
    ing_ad.obsm["X_path_progeny"] = np.vstack(P_mean).astype(np.float32)
    ing_ad.obsm["X_tf_dorothea"] = np.vstack(T_mean).astype(np.float32)
    ing_ad.layers["rank_signed"] = np.apply_along_axis(signed_rank_like_gse, 1, ing_ad.X)
    ing_ad.uns = pair_ad.uns.copy()

    ing_path = TARGET_DIR / "itcm_ingredient_state.h5ad"
    ing_ad.write_h5ad(ing_path)
    print(f"Saved: {ing_path}")

    feature_json = TARGET_DIR / "itcm_feature_metadata.json"
    with open(feature_json, "w", encoding="utf-8") as f:
        json.dump({
            "n_pairs": int(pair_ad.n_obs),
            "n_ingredients": int(ing_ad.n_obs),
            "n_genes": int(pair_ad.n_vars),
            "pathway_names": pair_ad.uns["pathway_names"],
            "pathway_sources": pair_ad.uns["pathway_sources"],
            "tf_names": pair_ad.uns["tf_names"],
            "hallmark_enabled": bool(HALLMARK_GMT is not None and HALLMARK_GMT.exists()),
        }, f, indent=2)
    print(f"Saved: {feature_json}")

    print("Done! Both states created successfully.")


if __name__ == "__main__":
    main()
