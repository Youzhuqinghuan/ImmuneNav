# Reproducing the TCM State-Matching Pipeline

## Overview
This repository contains the code needed to reproduce the manuscript's main data-processing, model-training, and external-validation workflow. It does not include large input data, trained checkpoints, generated matrices, plotting code, or comparison-method implementations.

## System requirements
Create the conda environment and run commands from the repository root:

```bash
conda env create -f environment.yml
conda activate tcm-state-model
export PYTHONPATH="$PWD/src:$PWD/scripts/training:$PWD/scripts/evaluation"
```

A CUDA GPU is recommended for scVI/scANVI mapping and model training.

## Input data preparation
Prepare the following local inputs before running the pipeline:

- GEO supplementary files for GSE158055, GSE265753, GSE273975, and GSE174609.
- CIMA reference AnnData files for B, CD4T, CD8T, Myeloid, and NK lineages.
- ITCM ingredient metadata and expression/signature inputs required by `scripts/itcm/compute_itcm_state.py`.
- PROGENy, DoRothEA, and Hallmark GMT resources.

Use `configs/paths.example.yaml` as the path template. The commands below use `data/` for inputs and `outputs/` for generated files.

## Configuration
Most scripts expose explicit CLI path arguments. Replace the paths in the examples with the local files prepared above. Generated outputs should be written under `outputs/`.

## Step-by-step reproduction
Preprocess each single-cell dataset:

```bash
python scripts/data_processing/GSE158055/gse158055_preprocess.py
python scripts/data_processing/GSE265753/gse265753_preprocess.py
python scripts/data_processing/GSE273975/gse273975_preprocess.py
python scripts/data_processing/GSE174609/gse174609_preprocess.py --raw-tar data/GSE174609/suppl/GSE174609_RAW.tar --out-dir outputs/GSE174609/preprocessed
```

Prepare CIMA/query mapping inputs and run scANVI mapping for each dataset:

```bash
python scripts/data_processing/GSE158055/prepare_reference_mapping.py
python scripts/data_processing/GSE158055/run_reference_mapping.py
python scripts/data_processing/GSE265753/prepare_reference_mapping.py
python scripts/data_processing/GSE265753/run_reference_mapping.py
python scripts/data_processing/GSE273975/prepare_reference_mapping.py
python scripts/data_processing/GSE273975/run_reference_mapping.py
python scripts/data_processing/GSE174609/prepare_reference_mapping.py --gse-path outputs/GSE174609/preprocessed/gse174609_preprocessed_annotated.h5ad --out-dir outputs/GSE174609/mapping_input
python scripts/data_processing/GSE174609/run_reference_mapping.py --ref-path outputs/GSE174609/mapping_input/cima_ref_sharedgenes_counts.h5ad --query-path outputs/GSE174609/mapping_input/gse_query_sharedgenes_counts.h5ad --out-dir outputs/GSE174609/reference_mapping_output
```

Build deviation-state matrices:

```bash
python scripts/data_processing/GSE158055/compute_deviation_vectors.py --map-in-dir outputs/GSE158055/mapping_input --map-out-dir outputs/GSE158055/reference_mapping_output --out-dir outputs/GSE158055/deviation_output
python scripts/data_processing/GSE265753/compute_deviation_vectors.py --map-in-dir outputs/GSE265753/mapping_input --map-out-dir outputs/GSE265753/reference_mapping_output --out-dir outputs/GSE265753/deviation_output
python scripts/data_processing/GSE273975/compute_deviation_vectors.py --ref-path outputs/GSE273975/reference_mapping_output/cima_reference_with_scanvi_latent.h5ad --query-path outputs/GSE273975/reference_mapping_output/gse_query_mapped_scanvi.h5ad --out-dir outputs/GSE273975/deviation_output
python scripts/data_processing/GSE174609/compute_deviation_vectors.py --ref-path outputs/GSE174609/reference_mapping_output/cima_reference_with_scanvi_latent.h5ad --query-path outputs/GSE174609/reference_mapping_output/gse_query_mapped_scanvi.h5ad --query-counts-path outputs/GSE174609/mapping_input/gse_query_sharedgenes_counts.h5ad --mapped-obs-path outputs/GSE174609/reference_mapping_output/gse_query_mapped_obs.parquet --out-dir outputs/GSE174609/deviation_output
```

Build the ITCM state bank and model query spaces:

```bash
python scripts/itcm/compute_itcm_state.py --target-dir outputs/ITCM/itcm_preproc --resources-dir data/resources
python scripts/training/prepare_query_space.py --base-dir outputs --out-dir outputs/runs/trainprep
python scripts/training/prepare_external_query_space.py --dataset GSE273975 --feature-panel outputs/runs/trainprep/feature_panel.json --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad --external-disease outputs/GSE273975/deviation_output/gse273975_disease_state.h5ad --external-ideal outputs/GSE273975/deviation_output/gse273975_ideal_state.h5ad --external-observed outputs/GSE273975/deviation_output/gse273975_observed_state.h5ad --out-dir outputs/runs/external_gse273975
python scripts/training/prepare_external_query_space.py --dataset GSE174609 --feature-panel outputs/runs/trainprep/feature_panel.json --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad --external-disease outputs/GSE174609/deviation_output/gse174609_disease_state.h5ad --external-ideal outputs/GSE174609/deviation_output/gse174609_ideal_state.h5ad --external-observed outputs/GSE174609/deviation_output/gse174609_observed_state.h5ad --out-dir outputs/runs/external_gse174609
```

Train and evaluate the model:

```bash
python scripts/training/train_stage1_pretrain.py --bundle outputs/runs/trainprep/space_bundle.npz --query-meta outputs/runs/trainprep/query_meta.csv --out-dir outputs/runs/stage1_pretrain
python scripts/training/train_stage2_matcher.py --bundle outputs/runs/trainprep/space_bundle.npz --query-meta outputs/runs/trainprep/query_meta.csv --itcm-meta outputs/runs/trainprep/itcm_meta.csv --feature-panel outputs/runs/trainprep/feature_panel.json --stage1-ckpt outputs/runs/stage1_pretrain/stage1_pretrain_best.pt --out-dir outputs/runs/stage2_matcher
python scripts/evaluation/external_validate.py --dataset GSE273975 --train-bundle outputs/runs/trainprep/space_bundle.npz --train-query-meta outputs/runs/trainprep/query_meta.csv --itcm-meta outputs/runs/trainprep/itcm_meta.csv --external-bundle outputs/runs/external_gse273975/external_bundle.npz --external-query-meta outputs/runs/external_gse273975/external_query_meta.csv --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt --feature-panel outputs/runs/trainprep/feature_panel.json --out-dir outputs/runs/external_gse273975
python scripts/evaluation/external_validate.py --dataset GSE174609 --train-bundle outputs/runs/trainprep/space_bundle.npz --train-query-meta outputs/runs/trainprep/query_meta.csv --itcm-meta outputs/runs/trainprep/itcm_meta.csv --external-bundle outputs/runs/external_gse174609/external_bundle.npz --external-query-meta outputs/runs/external_gse174609/external_query_meta.csv --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt --feature-panel outputs/runs/trainprep/feature_panel.json --out-dir outputs/runs/external_gse174609
```

