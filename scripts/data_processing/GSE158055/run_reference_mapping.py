import os
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import scvi
import torch
from contextlib import contextmanager
import inspect

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_tmp"
torch.set_float32_matmul_precision("high")

REF_PATH = Path("data/GSE158055/mapping_input/cima_ref_sharedgenes_counts.h5ad")
QUERY_PATH = Path("data/GSE158055/mapping_input/gse_query_sharedgenes_counts.h5ad")

OUT_DIR = Path("data/GSE158055/reference_mapping_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCVI_DIR = OUT_DIR / "scvi_ref"
SCANVI_DIR = OUT_DIR / "scanvi_cima_ref_model"
SCVI_DIR.mkdir(parents=True, exist_ok=True)
SCANVI_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
scvi.settings.seed = RANDOM_SEED
np.random.seed(RANDOM_SEED)

ACCELERATOR = "gpu" if torch.cuda.is_available() else "cpu"
DEVICE = "auto"

SCVI_LATENT = 20
SCVI_N_LAYERS = 2
SCVI_MAX_EPOCHS = 100
SCANVI_MAX_EPOCHS = 50
USE_BATCH_KEY = True

QUERY_BATCH_COL = "batch_scvi"
QUERY_DATASET_NAME = "GSE158055"

QUERY_ADAPT_EPOCHS = 1

VIS_MAX_QUERY_CELLS = 100000

FORCE_RETRAIN_SCVI = False
FORCE_RETRAIN_SCANVI = False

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
    """
    从 backed/view 对象中，只取一个矩阵（优先 counts，否则 X），
    避免 to_memory() 把所有 layers 一起搬进内存。
    """
    if has_layer(view, prefer_layer):
        print(f"  Using layer '{prefer_layer}' as matrix source.")
        X = view.layers[prefer_layer]
    else:
        print(f"  Layer '{prefer_layer}' not found in this view. Using X as matrix source.")
        X = view.X

    X = to_csr(X)
    obs = view.obs.copy()
    var = view.var.copy()

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["counts"] = adata.X
    return adata


def quick_count_sanity(adata: ad.AnnData, name: str):
    if "counts" not in adata.layers:
        print(f"[{name}] WARNING: no counts layer found.")
        return

    x = adata.layers["counts"]
    if sp.issparse(x):
        vals = x.data[:10000]
    else:
        vals = np.ravel(x)[:10000]

    vals = np.asarray(vals)
    if vals.size == 0:
        print(f"[{name}] WARNING: counts layer appears empty.")
        return

    frac_integer = np.mean(np.abs(vals - np.round(vals)) < 1e-6)
    print(f"\n[{name}] count sanity:")
    print(f"  min={vals.min():.4f}, max={vals.max():.4f}, frac_integer≈{frac_integer:.4f}")


def sample_query_for_vis(obs_df: pd.DataFrame, max_cells: int, random_state: int = 42):
    rng = np.random.default_rng(random_state)

    if len(obs_df) <= max_cells:
        return np.arange(len(obs_df))

    if "pred_label" in obs_df.columns:
        picked = []
        groups = obs_df.groupby("pred_label", observed=True)
        quota = max(1, max_cells // max(1, len(groups)))

        for _, df in groups:
            idx = df.index.to_numpy()
            k = min(len(idx), quota)
            picked.append(rng.choice(idx, size=k, replace=False))

        picked = np.concatenate(picked) if picked else np.array([], dtype=int)

        if len(picked) < max_cells:
            remain = np.setdiff1d(obs_df.index.to_numpy(), picked)
            extra = min(len(remain), max_cells - len(picked))
            if extra > 0:
                picked = np.concatenate([picked, rng.choice(remain, size=extra, replace=False)])

        return np.sort(picked)[:max_cells]

    return np.sort(rng.choice(obs_df.index.to_numpy(), size=max_cells, replace=False))


def model_dir_ready(model_dir: Path) -> bool:
    return model_dir.exists() and any(model_dir.iterdir())


@contextmanager
def torch_load_compat_weights_only_false():
    """
    Compatibility patch for PyTorch >=2.6, where torch.load defaults to weights_only=True.
    scvi-tools saved checkpoints may require weights_only=False to load older model metadata.
    """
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


print("=== Loading reference dataset ===")
ref = sc.read_h5ad(REF_PATH)
print("Reference:", ref)

required_ref_obs = ["ref_major"]
for col in required_ref_obs:
    if col not in ref.obs.columns:
        raise ValueError(f"Reference is missing required obs column: {col}")

if USE_BATCH_KEY and "batch_scvi" not in ref.obs.columns:
    raise ValueError("Reference is missing 'batch_scvi'")

if "counts" not in ref.layers:
    raise ValueError("Reference does not contain layers['counts']")

ref.obs["scanvi_label"] = ref.obs["ref_major"].astype(str)

quick_count_sanity(ref, "Reference")

print("\n=== Opening query dataset in backed mode ===")
query_b = sc.read_h5ad(QUERY_PATH, backed="r")
print(f"Query backed shape: {query_b.shape}")

if USE_BATCH_KEY and QUERY_BATCH_COL not in query_b.obs.columns:
    raise ValueError(f"Query is missing '{QUERY_BATCH_COL}'")

if ref.n_vars != query_b.n_vars:
    raise ValueError("Reference and query have different n_vars after preprocessing")

if not np.array_equal(ref.var_names, query_b.var_names):
    raise ValueError("Reference and query var_names are not aligned")

print("Reference genes:", ref.n_vars)
print("Query genes:", query_b.n_vars)

query_obs_all = query_b.obs.copy()
query_obs_all["__orig_order__"] = np.arange(query_b.n_obs)
query_batches = query_obs_all[QUERY_BATCH_COL].astype(str).unique().tolist()
print(f"Unique query batches ({QUERY_BATCH_COL}): {len(query_batches)}")

print("\n=== Preparing reference SCVI / SCANVI ===")
setup_kwargs = dict(layer="counts")
if USE_BATCH_KEY:
    setup_kwargs["batch_key"] = "batch_scvi"

scvi.model.SCVI.setup_anndata(ref, **setup_kwargs)

if model_dir_ready(SCVI_DIR) and not FORCE_RETRAIN_SCVI:
    print(f"Loading existing SCVI model from: {SCVI_DIR}")
    vae = load_scvi_model_compat(SCVI_DIR, adata=ref)
else:
    print("Training SCVI on reference ...")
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
    vae.save(SCVI_DIR, overwrite=True)
    print(f"Saved SCVI model to: {SCVI_DIR}")

if model_dir_ready(SCANVI_DIR) and not FORCE_RETRAIN_SCANVI:
    print(f"Loading existing SCANVI model from: {SCANVI_DIR}")
    scanvi = load_scanvi_model_compat(SCANVI_DIR, adata=ref)
else:
    print("Training SCANVI on reference ...")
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
    scanvi.save(SCANVI_DIR, overwrite=True)
    print(f"Saved SCANVI model to: {SCANVI_DIR}")

print("\n=== Computing reference latent / predictions ===")
ref.obsm["X_scanvi"] = scanvi.get_latent_representation(ref).astype(np.float32)
ref.obs["pred_label_ref"] = scanvi.predict(ref)
ref.write_h5ad(OUT_DIR / "cima_reference_with_scanvi_latent.h5ad")
print("Saved reference mapped result.")

print("\n=== Mapping query onto reference in chunks ===")
obs_chunks = []
latent_chunks = []

for i, batch_id in enumerate(query_batches, start=1):
    print(f"\n--- Query chunk {i}/{len(query_batches)}: batch_scvi={batch_id} ---")

    chunk_idx = query_obs_all.index[query_obs_all[QUERY_BATCH_COL].astype(str) == batch_id].to_numpy()
    if len(chunk_idx) == 0:
        print("  No cells in this batch. Skipping.")
        continue

    print(f"  Cells in chunk: {len(chunk_idx)}")

    query_view = query_b[chunk_idx, :]
    query_chunk = build_in_memory_from_view(query_view, prefer_layer="counts")
    query_chunk.obs["scanvi_label"] = "Unknown"

    scvi.model.SCANVI.prepare_query_anndata(query_chunk, scanvi)
    scanvi_chunk = scvi.model.SCANVI.load_query_data(query_chunk, scanvi)

    adapt_epochs = max(1, QUERY_ADAPT_EPOCHS)
    print(f"  Adapting query chunk for {adapt_epochs} epoch(s) ...")
    scanvi_chunk.train(
        max_epochs=adapt_epochs,
        accelerator=ACCELERATOR,
        devices=DEVICE,
        early_stopping=False,
    )

    pred_label = scanvi_chunk.predict(query_chunk)

    soft_pred = scanvi_chunk.predict(query_chunk, soft=True)
    if isinstance(soft_pred, pd.DataFrame):
        prob_df = soft_pred.copy()
    else:
        label_order = scanvi_chunk.adata_manager.get_state_registry("labels")["categorical_mapping"]
        prob_df = pd.DataFrame(
            soft_pred,
            index=query_chunk.obs_names,
            columns=label_order,
        )

    latent = scanvi_chunk.get_latent_representation(query_chunk).astype(np.float32)

    obs_out = query_chunk.obs.copy()
    obs_out["pred_label"] = np.asarray(pred_label).astype(str)
    for col in prob_df.columns:
        obs_out[f"prob_{col}"] = prob_df.loc[obs_out.index, col].values.astype(np.float32)
    obs_out["pred_confidence"] = prob_df.max(axis=1).values.astype(np.float32)

    if "__orig_order__" not in obs_out.columns:
        obs_out["__orig_order__"] = query_obs_all.loc[obs_out.index, "__orig_order__"].values

    obs_chunks.append(obs_out)
    latent_chunks.append(latent)

    del query_view, query_chunk, scanvi_chunk, pred_label, soft_pred, prob_df, latent, obs_out
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\n=== Concatenating query chunk results ===")
query_obs_df = pd.concat(obs_chunks, axis=0)
query_latent = np.concatenate(latent_chunks, axis=0)

sort_order = np.argsort(query_obs_df["__orig_order__"].values)
query_obs_df = query_obs_df.iloc[sort_order].copy()
query_latent = query_latent[sort_order]
query_obs_df.drop(columns=["__orig_order__"], inplace=True)

print(f"Combined query obs shape: {query_obs_df.shape}")
print(f"Combined query latent shape: {query_latent.shape}")

del obs_chunks, latent_chunks, sort_order
gc.collect()

query_mapped = ad.AnnData(
    X=sp.csr_matrix((query_obs_df.shape[0], 0), dtype=np.float32),
    obs=query_obs_df,
)
query_mapped.obsm["X_scanvi"] = query_latent

query_mapped.write_h5ad(OUT_DIR / "gse_query_mapped_scanvi_light.h5ad")
query_obs_df.to_parquet(OUT_DIR / "gse_query_mapped_obs.parquet")
np.save(OUT_DIR / "gse_query_latent.npy", query_latent)
print("Saved lightweight query mapping outputs.")

print("\n=== Comparing manual labels with predicted labels ===")
manual_col = None
if "major_cell_type_manual" in query_mapped.obs.columns:
    manual_col = "major_cell_type_manual"
elif "major_cell_type_core" in query_mapped.obs.columns:
    manual_col = "major_cell_type_core"
if manual_col in query_mapped.obs.columns:
    ctab_count = pd.crosstab(
        query_mapped.obs[manual_col],
        query_mapped.obs["pred_label"],
        dropna=False,
    )
    ctab_count.to_csv(OUT_DIR / "manual_vs_pred_count.csv")
    print("\nManual vs Pred (count):")
    print(ctab_count)

    ctab_row = pd.crosstab(
        query_mapped.obs[manual_col],
        query_mapped.obs["pred_label"],
        normalize="index",
        dropna=False,
    )
    ctab_row.to_csv(OUT_DIR / "manual_vs_pred_row_normalized.csv")
    print("\nManual vs Pred (row-normalized):")
    print(ctab_row)

    conf_summary = (
        query_mapped.obs
        .groupby([manual_col, "pred_label"], observed=True)["pred_confidence"]
        .mean()
        .reset_index()
        .sort_values("pred_confidence", ascending=False)
    )
    conf_summary.to_csv(OUT_DIR / "manual_vs_pred_confidence_summary.csv", index=False)
else:
    print("WARNING: 'major_cell_type_manual' not found in query.obs; skipping consistency comparison.")
query_obs_for_vis = query_mapped.obs.copy()
query_obs_for_vis = query_obs_for_vis.reset_index(drop=False).rename(columns={"index": "obs_name"})
query_obs_for_vis.index = np.arange(query_obs_for_vis.shape[0])

vis_idx = sample_query_for_vis(query_obs_for_vis, max_cells=VIS_MAX_QUERY_CELLS, random_state=RANDOM_SEED)

query_vis = ad.AnnData(
    X=sp.csr_matrix((len(vis_idx), 0), dtype=np.float32),
    obs=query_mapped.obs.iloc[vis_idx].copy(),
)
query_vis.obsm["X_scanvi"] = query_mapped.obsm["X_scanvi"][vis_idx].copy()
query_vis.obs["dataset"] = QUERY_DATASET_NAME
query_vis.obs["plot_label"] = query_vis.obs["pred_label"].astype(str).values

ref_vis = ad.AnnData(
    X=sp.csr_matrix((ref.n_obs, 0), dtype=np.float32),
    obs=ref.obs.copy(),
)
ref_vis.obsm["X_scanvi"] = ref.obsm["X_scanvi"].copy()
ref_vis.obs["dataset"] = "CIMA"
ref_vis.obs["plot_label"] = ref.obs["ref_major"].astype(str).values

joint = ad.concat([ref_vis, query_vis], join="outer", merge="same")
joint.obsm["X_scanvi"] = np.vstack([ref_vis.obsm["X_scanvi"], query_vis.obsm["X_scanvi"]])

sc.pp.neighbors(joint, use_rep="X_scanvi", n_neighbors=15)
sc.tl.umap(joint)

joint.write_h5ad(OUT_DIR / "joint_ref_query_scanvi_latent_umap_sampled.h5ad")



joint_query = joint[joint.obs["dataset"] == QUERY_DATASET_NAME].copy()


if "major_cell_type_manual" or "major_cell_type_core" in joint_query.obs.columns:
    MAJOR_CELL_TYPE = "major_cell_type_manual" if "major_cell_type_manual" in joint_query.obs.columns else "major_cell_type_core"

if "severity_group" in joint_query.obs.columns:
    pass
else:
    print("WARNING: 'severity_group' not found in joint_query.obs")


q_umap = pd.DataFrame(
    joint_query.obsm["X_umap"],
    index=joint_query.obs_names,
    columns=["UMAP1", "UMAP2"]
)
cols_to_keep = [c for c in ["sample_id", "patient_id", "severity_group", "pred_label", "pred_confidence"] 
                if c in joint_query.obs.columns]
q_umap = q_umap.join(joint_query.obs[cols_to_keep])


if "sample_id" in q_umap.columns:
    sample_centroid = (
        q_umap.groupby("sample_id", observed=True)
        .agg({
            "UMAP1": "median",
            "UMAP2": "median",
            **({"severity_group": lambda x: x.mode().iat[0]} if "severity_group" in q_umap.columns else {}),
            **({"patient_id": lambda x: x.mode().iat[0]} if "patient_id" in q_umap.columns else {}),
        })
        .reset_index()
    )
    sample_centroid.to_csv(OUT_DIR / "sample_centroid_on_joint_umap.csv", index=False)



if "patient_id" in q_umap.columns:
    patient_centroid = (
        q_umap.groupby("patient_id", observed=True)
        .agg({
            "UMAP1": "median",
            "UMAP2": "median",
            **({"severity_group": lambda x: x.mode().iat[0]} if "severity_group" in q_umap.columns else {}),
        })
        .reset_index()
    )
    patient_centroid.to_csv(OUT_DIR / "patient_centroid_on_joint_umap.csv", index=False)



for lineage in ["CD4T", "CD8T", "NK"]:
    sub = q_umap[q_umap["pred_label"].astype(str) == lineage].copy()
    if sub.empty:
        continue

    if "patient_id" in sub.columns:
        cent = (
            sub.groupby("patient_id", observed=True)
            .agg({
                "UMAP1": "median",
                "UMAP2": "median",
                **({"severity_group": lambda x: x.mode().iat[0]} if "severity_group" in sub.columns else {}),
            })
            .reset_index()
        )


try:
    query_b.file.close()
except Exception:
    pass

del query_b, query_obs_all, query_mapped, query_obs_df, query_latent, ref, ref_vis, query_vis, joint, joint_query
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\nAll done.")
print(f"Outputs saved to: {OUT_DIR}")
