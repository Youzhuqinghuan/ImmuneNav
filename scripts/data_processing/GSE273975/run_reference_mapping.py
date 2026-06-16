import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scvi
import torch
torch.set_float32_matmul_precision("high")
REF_PATH = Path("data/GSE273975/mapping_input/cima_ref_sharedgenes_counts.h5ad")
QUERY_PATH = Path("data/GSE273975/mapping_input/gse_query_sharedgenes_counts.h5ad")

OUT_DIR = Path("data/GSE273975/reference_mapping_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = OUT_DIR / "scanvi_cima_ref_model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
scvi.settings.seed = RANDOM_SEED
np.random.seed(RANDOM_SEED)

ACCELERATOR = "gpu" if torch.cuda.is_available() else "cpu"
DEVICE = "auto"

SCVI_LATENT = 20
SCVI_N_LAYERS = 2
SCVI_MAX_EPOCHS = 100
SCANVI_MAX_EPOCHS = 50
QUERY_TUNE_EPOCHS = 1

USE_BATCH_KEY = True

print("=== Loading reference and query datasets ===")
ref = sc.read_h5ad(REF_PATH)
query = sc.read_h5ad(QUERY_PATH)

print("Reference:", ref)
print("Query:", query)

required_ref_obs = ["ref_major"]
for col in required_ref_obs:
    if col not in ref.obs.columns:
        raise ValueError(f"Reference is missing required obs column: {col}")

if USE_BATCH_KEY:
    if "batch_scvi" not in ref.obs.columns:
        raise ValueError("Reference is missing 'batch_scvi'")
    if "batch_scvi" not in query.obs.columns:
        raise ValueError("Query is missing 'batch_scvi'")

if "counts" not in ref.layers:
    raise ValueError("Reference does not contain layers['counts']")
if "counts" not in query.layers:
    raise ValueError("Query does not contain layers['counts']")

if ref.n_vars != query.n_vars:
    raise ValueError("Reference and query have different n_vars after preprocessing")
if not np.array_equal(ref.var_names, query.var_names):
    raise ValueError("Reference and query var_names are not aligned")

ref.obs["scanvi_label"] = ref.obs["ref_major"].astype(str)
query.obs["scanvi_label"] = "Unknown"

print("\nReference label distribution:")
print(ref.obs["scanvi_label"].value_counts())
print("\nCounts layer checks passed.")
print("Reference genes:", ref.n_vars)
print("Query genes:", query.n_vars)

def quick_count_sanity(adata: ad.AnnData, name: str):
    x = adata.layers["counts"]
    import scipy.sparse as sp
    if sp.issparse(x):
        vals = x.data[:10000]
    else:
        vals = np.ravel(x)[:10000]

    vals = np.asarray(vals)
    frac_integer = np.mean(np.abs(vals - np.round(vals)) < 1e-6)
    print(f"\n[{name}] count sanity:")
    print(f"  min={vals.min():.4f}, max={vals.max():.4f}, frac_integer≈{frac_integer:.4f}")

quick_count_sanity(ref, "Reference")
quick_count_sanity(query, "Query")

print("\n=== Training SCVI on reference ===")

setup_kwargs = dict(
    layer="counts",
)
if USE_BATCH_KEY:
    setup_kwargs["batch_key"] = "batch_scvi"

scvi.model.SCVI.setup_anndata(ref, **setup_kwargs)

vae = scvi.model.SCVI(
    ref,
    n_layers=SCVI_N_LAYERS,
    n_latent=SCVI_LATENT,
    gene_likelihood="nb",
)

vae.train(
    max_epochs=SCVI_MAX_EPOCHS,
    accelerator=ACCELERATOR,
    devices=DEVICE,
    early_stopping=True,
)

vae.save(OUT_DIR / "scvi_ref", overwrite=True)

print("\n=== Training SCANVI on reference ===")

scanvi = scvi.model.SCANVI.from_scvi_model(
    vae,
    labels_key="scanvi_label",
    unlabeled_category="Unknown",
)

scanvi.train(
    max_epochs=SCANVI_MAX_EPOCHS,
    accelerator=ACCELERATOR,
    devices=DEVICE,
    early_stopping=True,
)

scanvi.save(MODEL_DIR, overwrite=True)

ref.obsm["X_scanvi"] = scanvi.get_latent_representation(ref)
ref.obs["pred_label_ref"] = scanvi.predict(ref)

ref.write_h5ad(OUT_DIR / "cima_reference_with_scanvi_latent.h5ad")

print("\n=== Mapping query onto reference ===")


scvi.model.SCANVI.prepare_query_anndata(query, scanvi)

scanvi_q = scvi.model.SCANVI.load_query_data(
    query,
    scanvi,
)

scanvi_q.train(
    max_epochs=QUERY_TUNE_EPOCHS,
    accelerator=ACCELERATOR,
    devices=DEVICE,
    early_stopping=True,
)

query.obs["pred_label"] = scanvi_q.predict(query)

soft_pred = scanvi_q.predict(query, soft=True)

if isinstance(soft_pred, pd.DataFrame):
    prob_df = soft_pred.copy()
else:
    label_order = scanvi_q.adata_manager.get_state_registry("labels")["categorical_mapping"]
    prob_df = pd.DataFrame(
        soft_pred,
        index=query.obs_names,
        columns=label_order
    )

prob_df = prob_df.loc[query.obs_names]
for col in prob_df.columns:
    query.obs[f"prob_{col}"] = prob_df[col].values

query.obs["pred_confidence"] = prob_df.max(axis=1).values

query.obsm["X_scanvi"] = scanvi_q.get_latent_representation(query)

query.write_h5ad(OUT_DIR / "gse_query_mapped_scanvi.h5ad")

print("\n=== Comparing manual labels with predicted labels ===")

if "major_cell_type_manual" in query.obs.columns:
    ctab_count = pd.crosstab(
        query.obs["major_cell_type_manual"],
        query.obs["pred_label"],
        dropna=False
    )
    ctab_count.to_csv(OUT_DIR / "manual_vs_pred_count.csv")
    print("\nManual vs Pred (count):")
    print(ctab_count)

    ctab_row = pd.crosstab(
        query.obs["major_cell_type_manual"],
        query.obs["pred_label"],
        normalize="index",
        dropna=False
    )
    ctab_row.to_csv(OUT_DIR / "manual_vs_pred_row_normalized.csv")
    print("\nManual vs Pred (row-normalized):")
    print(ctab_row)

    conf_summary = (
        query.obs
        .groupby(["major_cell_type_manual", "pred_label"], observed=True)["pred_confidence"]
        .mean()
        .reset_index()
        .sort_values("pred_confidence", ascending=False)
    )
    conf_summary.to_csv(OUT_DIR / "manual_vs_pred_confidence_summary.csv", index=False)

else:
    print("WARNING: 'major_cell_type_manual' not found in query.obs; skipping consistency comparison.")

ref_vis = ad.AnnData(X=ref.obsm["X_scanvi"].copy())
ref_vis.obs_names = ref.obs_names.copy()
ref_vis.obs["dataset"] = "CIMA"
ref_vis.obs["plot_label"] = ref.obs["ref_major"].astype(str).values
ref_vis.obs["ref_major"] = ref.obs["ref_major"].astype(str).values

query_vis = ad.AnnData(X=query.obsm["X_scanvi"].copy())
query_vis.obs_names = query.obs_names.copy()
query_vis.obs["dataset"] = "GSE273975"
query_vis.obs["plot_label"] = query.obs["pred_label"].astype(str).values
query_vis.obs["pred_label"] = query.obs["pred_label"].astype(str).values
query_vis.obs["pred_confidence"] = query.obs["pred_confidence"].values

if "major_cell_type_manual" in query.obs.columns:
    query_vis.obs["major_cell_type_manual"] = query.obs["major_cell_type_manual"].astype(str).values

joint = ad.concat([ref_vis, query_vis], join="outer", merge="same")
joint.obsm["X_scanvi"] = joint.X.copy()

sc.pp.neighbors(joint, use_rep="X_scanvi", n_neighbors=15)
sc.tl.umap(joint)

joint.write_h5ad(OUT_DIR / "joint_ref_query_scanvi_latent_umap.h5ad")



joint_query = joint[joint.obs["dataset"] == "GSE273975"].copy()


print("\nAll done.")
print(f"Outputs saved to: {OUT_DIR}")
