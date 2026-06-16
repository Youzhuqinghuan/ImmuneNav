from __future__ import annotations

import argparse
import gc
import inspect
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scvi
import torch


REF_PATH = Path("data/GSE174609/mapping_input/cima_ref_sharedgenes_counts.h5ad")
QUERY_PATH = Path("data/GSE174609/mapping_input/gse_query_sharedgenes_counts.h5ad")
OUT_DIR = Path("data/GSE174609/reference_mapping_output")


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


def build_in_memory_from_view(view, prefer_layer: str = "counts") -> ad.AnnData:
    x = view.layers[prefer_layer] if has_layer(view, prefer_layer) else view.X
    out = ad.AnnData(X=to_csr(x), obs=view.obs.copy(), var=view.var.copy())
    out.layers["counts"] = out.X
    return out


def quick_count_sanity(adata: ad.AnnData, name: str) -> None:
    x = adata.layers["counts"]
    vals = x.data[:10000] if sp.issparse(x) else np.ravel(x)[:10000]
    vals = np.asarray(vals)
    frac_integer = np.mean(np.abs(vals - np.round(vals)) < 1e-6)
    print(f"[{name}] min={vals.min():.4f} max={vals.max():.4f} frac_integer={frac_integer:.4f}")


def model_dir_ready(model_dir: Path) -> bool:
    return model_dir.exists() and any(model_dir.iterdir())


@contextmanager
def torch_load_compat_weights_only_false():
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        sig = inspect.signature(original_torch_load)
        if "weights_only" in sig.parameters and "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load
    try:
        yield
    finally:
        torch.load = original_torch_load


def load_scvi_model_compat(model_dir: Path, adata: ad.AnnData):
    with torch_load_compat_weights_only_false():
        return scvi.model.SCVI.load(model_dir, adata=adata)


def load_scanvi_model_compat(model_dir: Path, adata: ad.AnnData):
    with torch_load_compat_weights_only_false():
        return scvi.model.SCANVI.load(model_dir, adata=adata)


def sample_query_for_vis(obs_df: pd.DataFrame, max_cells: int, random_state: int):
    rng = np.random.default_rng(random_state)
    if len(obs_df) <= max_cells:
        return np.arange(len(obs_df))
    group_col = "pred_label" if "pred_label" in obs_df.columns else None
    if group_col is None:
        return np.sort(rng.choice(np.arange(len(obs_df)), size=max_cells, replace=False))
    picked = []
    groups = obs_df.reset_index(drop=True).groupby(group_col, observed=True)
    quota = max(1, max_cells // max(1, len(groups)))
    for _, df in groups:
        idx = df.index.to_numpy()
        picked.append(rng.choice(idx, size=min(len(idx), quota), replace=False))
    picked = np.concatenate(picked) if picked else np.array([], dtype=int)
    if len(picked) < max_cells:
        remain = np.setdiff1d(np.arange(len(obs_df)), picked)
        picked = np.concatenate([picked, rng.choice(remain, size=min(len(remain), max_cells - len(picked)), replace=False)])
    return np.sort(picked[:max_cells])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-path", type=Path, default=REF_PATH)
    parser.add_argument("--query-path", type=Path, default=QUERY_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--scvi-max-epochs", type=int, default=100)
    parser.add_argument("--scanvi-max-epochs", type=int, default=50)
    parser.add_argument("--query-tune-epochs", type=int, default=1)
    parser.add_argument("--latent", type=int, default=20)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--query-batch-col", type=str, default="batch_scvi")
    parser.add_argument("--vis-max-query-cells", type=int, default=80000)
    parser.add_argument("--force-retrain-scvi", action="store_true")
    parser.add_argument("--force-retrain-scanvi", action="store_true")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scvi_dir = args.out_dir / "scvi_ref"
    scanvi_dir = args.out_dir / "scanvi_cima_ref_model"
    scvi_dir.mkdir(parents=True, exist_ok=True)
    scanvi_dir.mkdir(parents=True, exist_ok=True)
    scvi.settings.seed = args.random_seed
    np.random.seed(args.random_seed)
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    print("=== Loading CIMA reference ===")
    ref = sc.read_h5ad(args.ref_path)
    if "ref_major" not in ref.obs.columns:
        raise ValueError("Reference is missing obs['ref_major']")
    if "batch_scvi" not in ref.obs.columns:
        raise ValueError("Reference is missing obs['batch_scvi']")
    if "counts" not in ref.layers:
        raise ValueError("Reference is missing layers['counts']")
    ref.obs["scanvi_label"] = ref.obs["ref_major"].astype(str)
    quick_count_sanity(ref, "Reference")

    print("=== Opening query in backed mode ===")
    query_b = sc.read_h5ad(args.query_path, backed="r")
    if args.query_batch_col not in query_b.obs.columns:
        raise ValueError(f"Query is missing obs['{args.query_batch_col}']")
    if ref.n_vars != query_b.n_vars or not np.array_equal(ref.var_names, query_b.var_names):
        raise ValueError("Reference and query var_names are not aligned")
    query_obs_all = query_b.obs.copy()
    query_obs_all["__orig_order__"] = np.arange(query_b.n_obs)
    query_batches = query_obs_all[args.query_batch_col].astype(str).unique().tolist()
    print(f"Query backed shape: {query_b.shape}")
    print(f"Query batches: {len(query_batches)}")

    print("=== Train/load SCVI and SCANVI on reference ===")
    scvi.model.SCVI.setup_anndata(ref, layer="counts", batch_key="batch_scvi")
    if model_dir_ready(scvi_dir) and not args.force_retrain_scvi:
        print(f"Loading existing SCVI model: {scvi_dir}")
        vae = load_scvi_model_compat(scvi_dir, ref)
    else:
        vae = scvi.model.SCVI(ref, n_layers=args.n_layers, n_latent=args.latent, gene_likelihood="nb")
        vae.train(max_epochs=args.scvi_max_epochs, accelerator=accelerator, devices="auto", early_stopping=True)
        vae.save(scvi_dir, overwrite=True)

    if model_dir_ready(scanvi_dir) and not args.force_retrain_scanvi:
        print(f"Loading existing SCANVI model: {scanvi_dir}")
        scanvi = load_scanvi_model_compat(scanvi_dir, ref)
    else:
        scanvi = scvi.model.SCANVI.from_scvi_model(vae, labels_key="scanvi_label", unlabeled_category="Unknown")
        scanvi.train(max_epochs=args.scanvi_max_epochs, accelerator=accelerator, devices="auto", early_stopping=True)
        scanvi.save(scanvi_dir, overwrite=True)

    print("=== Save reference latent ===")
    ref.obsm["X_scanvi"] = scanvi.get_latent_representation(ref).astype(np.float32)
    ref.obs["pred_label_ref"] = scanvi.predict(ref)
    ref.write_h5ad(args.out_dir / "cima_reference_with_scanvi_latent.h5ad")

    print("=== Map query in sample chunks ===")
    obs_chunks = []
    latent_chunks = []
    for i, batch_id in enumerate(query_batches, start=1):
        print(f"--- Query chunk {i}/{len(query_batches)}: {args.query_batch_col}={batch_id} ---")
        chunk_idx = query_obs_all.index[query_obs_all[args.query_batch_col].astype(str) == batch_id].to_numpy()
        print(f"  cells={len(chunk_idx)}")
        query_view = query_b[chunk_idx, :]
        query_chunk = build_in_memory_from_view(query_view, prefer_layer="counts")
        query_chunk.obs["scanvi_label"] = "Unknown"
        scvi.model.SCANVI.prepare_query_anndata(query_chunk, scanvi)
        scanvi_chunk = scvi.model.SCANVI.load_query_data(query_chunk, scanvi)
        scanvi_chunk.train(max_epochs=max(1, args.query_tune_epochs), accelerator=accelerator, devices="auto", early_stopping=False)

        pred_label = scanvi_chunk.predict(query_chunk)
        soft_pred = scanvi_chunk.predict(query_chunk, soft=True)
        if isinstance(soft_pred, pd.DataFrame):
            prob_df = soft_pred.copy()
        else:
            labels = scanvi_chunk.adata_manager.get_state_registry("labels")["categorical_mapping"]
            prob_df = pd.DataFrame(soft_pred, index=query_chunk.obs_names, columns=labels)
        latent = scanvi_chunk.get_latent_representation(query_chunk).astype(np.float32)

        obs_out = query_chunk.obs.copy()
        obs_out["pred_label"] = np.asarray(pred_label).astype(str)
        for col in prob_df.columns:
            obs_out[f"prob_{col}"] = prob_df.loc[obs_out.index, col].values.astype(np.float32)
        obs_out["pred_confidence"] = prob_df.max(axis=1).values.astype(np.float32)
        obs_out["__orig_order__"] = query_obs_all.loc[obs_out.index, "__orig_order__"].values
        obs_chunks.append(obs_out)
        latent_chunks.append(latent)

        del query_view, query_chunk, scanvi_chunk, pred_label, soft_pred, prob_df, latent, obs_out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("=== Concatenate query mapping outputs ===")
    query_obs_df = pd.concat(obs_chunks, axis=0)
    query_latent = np.concatenate(latent_chunks, axis=0)
    order = np.argsort(query_obs_df["__orig_order__"].values)
    query_obs_df = query_obs_df.iloc[order].copy()
    query_latent = query_latent[order]
    query_obs_df.drop(columns=["__orig_order__"], inplace=True)
    query_obs_df.to_parquet(args.out_dir / "gse_query_mapped_obs.parquet")
    np.save(args.out_dir / "gse_query_latent.npy", query_latent)
    query_mapped = ad.AnnData(X=sp.csr_matrix((query_obs_df.shape[0], 0), dtype=np.float32), obs=query_obs_df)
    query_mapped.obsm["X_scanvi"] = query_latent
    query_mapped.write_h5ad(args.out_dir / "gse_query_mapped_scanvi_light.h5ad")

    manual_col = None
    if "major_cell_type_manual" in query_obs_df.columns:
        manual_col = "major_cell_type_manual"
    elif "major_cell_type_core" in query_obs_df.columns:
        manual_col = "major_cell_type_core"

    if manual_col is not None:
        pd.crosstab(query_obs_df[manual_col], query_obs_df["pred_label"], dropna=False).to_csv(args.out_dir / "manual_vs_pred_count.csv")
        pd.crosstab(query_obs_df[manual_col], query_obs_df["pred_label"], normalize="index", dropna=False).to_csv(args.out_dir / "manual_vs_pred_row_normalized.csv")
        conf_summary = (
            query_obs_df.groupby([manual_col, "pred_label"], observed=True)["pred_confidence"]
            .mean()
            .reset_index()
            .rename(columns={manual_col: "major_cell_type_manual"})
            .sort_values("pred_confidence", ascending=False)
        )
        conf_summary.to_csv(args.out_dir / "manual_vs_pred_confidence_summary.csv", index=False)
    ref_vis = ad.AnnData(X=ref.obsm["X_scanvi"].copy())
    ref_vis.obs["dataset"] = "CIMA"
    ref_vis.obs["plot_label"] = ref.obs["ref_major"].astype(str).values
    q_idx = sample_query_for_vis(query_obs_df, args.vis_max_query_cells, args.random_seed)
    query_vis = ad.AnnData(X=query_latent[q_idx])
    query_vis.obs = query_obs_df.iloc[q_idx][["pred_label", "pred_confidence"]].copy()
    query_vis.obs["dataset"] = "GSE174609"
    query_vis.obs["plot_label"] = query_vis.obs["pred_label"].astype(str).values
    joint = ad.concat([ref_vis, query_vis], join="outer", merge="same")
    joint.obsm["X_scanvi"] = joint.X.copy()
    sc.pp.neighbors(joint, use_rep="X_scanvi", n_neighbors=15)
    sc.tl.umap(joint)
    joint.write_h5ad(args.out_dir / "joint_ref_query_scanvi_latent_umap_sampled.h5ad")

    try:
        query_b.file.close()
    except Exception:
        pass
    print(f"Outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
