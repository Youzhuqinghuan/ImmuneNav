#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import inspect
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tcm-mplconfig")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/tcm-numba-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/tcm-xdg-cache")

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scvi
import torch

from common import DATASETS, assert_temp_path, mapping_input_dir, reference_mapping_dir, setup_logging, write_json


def has_layer(adata_like, layer_name: str) -> bool:
    try:
        return layer_name in adata_like.layers.keys()
    except Exception:
        return layer_name in adata_like.layers


def to_csr(x):
    return x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)


def build_in_memory_from_view(view, prefer_layer: str = "counts") -> ad.AnnData:
    x = view.layers[prefer_layer] if has_layer(view, prefer_layer) else view.X
    out = ad.AnnData(X=to_csr(x), obs=view.obs.copy(), var=view.var.copy())
    out.layers["counts"] = out.X
    return out


def quick_count_sanity(adata: ad.AnnData, name: str, logger) -> None:
    x = adata.layers["counts"]
    vals = x.data[:10000] if sp.issparse(x) else np.ravel(x)[:10000]
    vals = np.asarray(vals)
    frac_integer = float(np.mean(np.abs(vals - np.round(vals)) < 1e-6)) if vals.size else 0.0
    logger.info("[%s] min=%.4f max=%.4f frac_integer=%.4f", name, float(vals.min()), float(vals.max()), frac_integer)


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


def balanced_ref_subset(ref: ad.AnnData, max_cells: int, seed: int) -> ad.AnnData:
    if max_cells <= 0 or ref.n_obs <= max_cells:
        return ref
    rng = np.random.default_rng(seed)
    picked = []
    groups = ref.obs.reset_index(drop=True).groupby("ref_major", observed=True)
    quota = max(1, max_cells // max(1, len(groups)))
    for _, df in groups:
        idx = df.index.to_numpy()
        picked.append(rng.choice(idx, size=min(len(idx), quota), replace=False))
    picked = np.concatenate(picked) if picked else np.array([], dtype=int)
    if len(picked) < max_cells:
        remain = np.setdiff1d(np.arange(ref.n_obs), picked)
        picked = np.concatenate([picked, rng.choice(remain, size=min(len(remain), max_cells - len(picked)), replace=False)])
    return ref[np.sort(picked[:max_cells])].copy()


def enforce_runtime_gate(args: argparse.Namespace, logger) -> tuple[str, bool]:
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        return "gpu", False
    if args.allow_cpu_probe:
        logger.warning("CUDA is not available; running explicit limited CPU probe.")
        args.scvi_max_epochs = min(args.scvi_max_epochs, 1)
        args.scanvi_max_epochs = min(args.scanvi_max_epochs, 1)
        args.query_tune_epochs = min(args.query_tune_epochs, 1)
        args.vis_max_query_cells = min(args.vis_max_query_cells, 2000)
        return "cpu", True
    raise RuntimeError("CUDA is not visible. Full SCANVI mapping is GPU-gated by default; use --allow-cpu-probe only for a capped test.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GSE174609-style CIMA SCVI/SCANVI mapping with a GPU gate.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--ref-path", type=Path, default=None)
    parser.add_argument("--query-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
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
    parser.add_argument("--require-gpu", action="store_true", default=True, help="Documented default: full mapping requires CUDA.")
    parser.add_argument("--allow-cpu-probe", action="store_true", help="Run a capped CPU probe instead of full mapping when CUDA is absent.")
    parser.add_argument("--cpu-probe-max-ref-cells", type=int, default=1500)
    parser.add_argument("--cpu-probe-max-query-batches", type=int, default=1)
    parser.add_argument("--log-path", type=Path, default=None)
    args = parser.parse_args()

    dataset = args.dataset
    ref_path = args.ref_path or (mapping_input_dir(dataset) / "cima_ref_sharedgenes_counts.h5ad")
    query_path = args.query_path or (mapping_input_dir(dataset) / "gse_query_sharedgenes_counts.h5ad")
    out_dir = args.out_dir or reference_mapping_dir(dataset)
    assert_temp_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(dataset, "02_run_scanvi_mapping", args.log_path)
    accelerator, cpu_probe = enforce_runtime_gate(args, logger)

    torch.set_float32_matmul_precision("high")
    scvi.settings.seed = args.random_seed
    np.random.seed(args.random_seed)
    scvi_dir = out_dir / "scvi_ref"
    scanvi_dir = out_dir / "scanvi_cima_ref_model"
    scvi_dir.mkdir(parents=True, exist_ok=True)
    scanvi_dir.mkdir(parents=True, exist_ok=True)

    logger.info("dataset=%s ref_path=%s query_path=%s out_dir=%s accelerator=%s cpu_probe=%s", dataset, ref_path, query_path, out_dir, accelerator, cpu_probe)
    if not ref_path.exists():
        raise FileNotFoundError(ref_path)
    if not query_path.exists():
        raise FileNotFoundError(query_path)

    logger.info("loading CIMA reference")
    ref = sc.read_h5ad(ref_path)
    for col in ("ref_major", "batch_scvi"):
        if col not in ref.obs.columns:
            raise ValueError(f"Reference is missing obs['{col}']")
    if "counts" not in ref.layers:
        raise ValueError("Reference is missing layers['counts']")
    if cpu_probe:
        before = ref.n_obs
        ref = balanced_ref_subset(ref, args.cpu_probe_max_ref_cells, args.random_seed)
        logger.warning("CPU probe subset reference cells: %d -> %d", before, ref.n_obs)
    ref.obs["scanvi_label"] = ref.obs["ref_major"].astype(str)
    quick_count_sanity(ref, "Reference", logger)

    logger.info("opening query in backed mode")
    query_b = sc.read_h5ad(query_path, backed="r")
    if args.query_batch_col not in query_b.obs.columns:
        raise ValueError(f"Query is missing obs['{args.query_batch_col}']")
    if ref.n_vars != query_b.n_vars or not np.array_equal(ref.var_names, query_b.var_names):
        raise ValueError("Reference and query var_names are not aligned")
    query_obs_all = query_b.obs.copy()
    query_obs_all["__orig_order__"] = np.arange(query_b.n_obs)
    query_batches = query_obs_all[args.query_batch_col].astype(str).unique().tolist()
    if cpu_probe:
        query_batches = query_batches[: max(1, args.cpu_probe_max_query_batches)]
        logger.warning("CPU probe query batches limited to: %s", query_batches)
    logger.info("query backed shape=%s batches=%d", query_b.shape, len(query_batches))

    logger.info("train/load SCVI and SCANVI on reference")
    scvi.model.SCVI.setup_anndata(ref, layer="counts", batch_key="batch_scvi")
    if model_dir_ready(scvi_dir) and not args.force_retrain_scvi and not cpu_probe:
        logger.info("loading existing SCVI model: %s", scvi_dir)
        vae = load_scvi_model_compat(scvi_dir, ref)
    else:
        vae = scvi.model.SCVI(ref, n_layers=args.n_layers, n_latent=args.latent, gene_likelihood="nb")
        vae.train(max_epochs=args.scvi_max_epochs, accelerator=accelerator, devices="auto", early_stopping=True)
        vae.save(scvi_dir, overwrite=True)

    if model_dir_ready(scanvi_dir) and not args.force_retrain_scanvi and not cpu_probe:
        logger.info("loading existing SCANVI model: %s", scanvi_dir)
        scanvi = load_scanvi_model_compat(scanvi_dir, ref)
    else:
        scanvi = scvi.model.SCANVI.from_scvi_model(vae, labels_key="scanvi_label", unlabeled_category="Unknown")
        scanvi.train(max_epochs=args.scanvi_max_epochs, accelerator=accelerator, devices="auto", early_stopping=True)
        scanvi.save(scanvi_dir, overwrite=True)

    logger.info("saving reference latent")
    ref.obsm["X_scanvi"] = scanvi.get_latent_representation(ref).astype(np.float32)
    ref.obs["pred_label_ref"] = scanvi.predict(ref)
    ref.write_h5ad(out_dir / "cima_reference_with_scanvi_latent.h5ad")

    logger.info("mapping query in sample chunks")
    obs_chunks = []
    latent_chunks = []
    for i, batch_id in enumerate(query_batches, start=1):
        logger.info("query chunk %d/%d: %s=%s", i, len(query_batches), args.query_batch_col, batch_id)
        chunk_idx = query_obs_all.index[query_obs_all[args.query_batch_col].astype(str) == batch_id].to_numpy()
        logger.info("cells=%d", len(chunk_idx))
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

    if not obs_chunks:
        raise ValueError("No query chunks were mapped.")
    logger.info("concatenating query mapping outputs")
    query_obs_df = pd.concat(obs_chunks, axis=0)
    query_latent = np.concatenate(latent_chunks, axis=0)
    order = np.argsort(query_obs_df["__orig_order__"].values)
    query_obs_df = query_obs_df.iloc[order].copy()
    query_latent = query_latent[order]
    query_obs_df.drop(columns=["__orig_order__"], inplace=True)
    query_obs_df.to_parquet(out_dir / "gse_query_mapped_obs.parquet")
    np.save(out_dir / "gse_query_latent.npy", query_latent)
    query_mapped = ad.AnnData(X=sp.csr_matrix((query_obs_df.shape[0], 0), dtype=np.float32), obs=query_obs_df)
    query_mapped.obsm["X_scanvi"] = query_latent
    query_mapped.uns["dataset"] = dataset
    query_mapped.uns["cpu_probe"] = bool(cpu_probe)
    query_mapped.write_h5ad(out_dir / "gse_query_mapped_scanvi_light.h5ad")

    manual_col = "major_cell_type_manual" if "major_cell_type_manual" in query_obs_df.columns else "major_cell_type_core" if "major_cell_type_core" in query_obs_df.columns else None
    if manual_col is not None:
        pd.crosstab(query_obs_df[manual_col], query_obs_df["pred_label"], dropna=False).to_csv(out_dir / "manual_vs_pred_count.csv")
        pd.crosstab(query_obs_df[manual_col], query_obs_df["pred_label"], normalize="index", dropna=False).to_csv(out_dir / "manual_vs_pred_row_normalized.csv")
        conf_summary = (
            query_obs_df.groupby([manual_col, "pred_label"], observed=True)["pred_confidence"]
            .mean()
            .reset_index()
            .rename(columns={manual_col: "major_cell_type_manual"})
            .sort_values("pred_confidence", ascending=False)
        )
        conf_summary.to_csv(out_dir / "manual_vs_pred_confidence_summary.csv", index=False)

    logger.info("building sampled joint latent UMAP")
    ref_vis = ad.AnnData(X=ref.obsm["X_scanvi"].copy())
    ref_vis.obs["dataset"] = "CIMA"
    ref_vis.obs["plot_label"] = ref.obs["ref_major"].astype(str).values
    q_idx = sample_query_for_vis(query_obs_df, args.vis_max_query_cells, args.random_seed)
    query_vis = ad.AnnData(X=query_latent[q_idx])
    query_vis.obs = query_obs_df.iloc[q_idx][["pred_label", "pred_confidence"]].copy()
    query_vis.obs["dataset"] = dataset
    query_vis.obs["plot_label"] = query_vis.obs["pred_label"].astype(str).values
    joint = ad.concat([ref_vis, query_vis], join="outer", merge="same")
    joint.obsm["X_scanvi"] = joint.X.copy()
    sc.pp.neighbors(joint, use_rep="X_scanvi", n_neighbors=15)
    sc.tl.umap(joint)
    joint.write_h5ad(out_dir / "joint_ref_query_scanvi_latent_umap_sampled.h5ad")
    sc.pl.umap(joint, color=["dataset", "plot_label"], show=False)
    plt.savefig(out_dir / "joint_umap_dataset_label_sampled.png", bbox_inches="tight", dpi=150)
    plt.close()

    summary = {
        "dataset": dataset,
        "ref_path": str(ref_path),
        "query_path": str(query_path),
        "out_dir": str(out_dir),
        "accelerator": accelerator,
        "cpu_probe": bool(cpu_probe),
        "n_reference_cells": int(ref.n_obs),
        "n_query_cells_mapped": int(query_obs_df.shape[0]),
        "n_query_batches_mapped": int(len(query_batches)),
        "label_counts": query_obs_df["pred_label"].astype(str).value_counts().to_dict(),
        "median_pred_confidence": float(query_obs_df["pred_confidence"].median()),
    }
    write_json(out_dir / "scanvi_mapping_summary.json", summary)

    try:
        query_b.file.close()
    except Exception:
        pass
    logger.info("outputs saved to %s", out_dir)


if __name__ == "__main__":
    main()
