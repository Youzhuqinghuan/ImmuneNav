# ImmuneNavi

Code release for the manuscript **"Reference-guided immune recovery matching prioritizes traditional Chinese medicine ingredients."**

ImmuneNavi ranks traditional Chinese medicine (TCM) ingredients by comparing ingredient-induced perturbation states with patient immune recovery states measured in paired single-cell PBMC cohorts. The workflow maps heterogeneous patient cohorts to a healthy immune reference, builds disease, reference-restoration and observed-recovery vectors for each patient-cell-type query, converts ITCM treated-control profiles into a fixed ingredient perturbation bank, and trains a multi-view matcher over gene, pathway and transcription-factor features.

This repository contains the reproducible code path for data processing, model training and external validation. It does not include large input datasets, trained checkpoints, generated matrices, plotting code or comparison-method implementations.

![Figure 1. ImmuneNavi workflow.](assets/Fig1.png)

**Figure 1. ImmuneNavi workflow.** Paired single-cell disease cohorts are mapped to a healthy immune reference to define patient- and cell-type-specific disease, reference-restoration and observed-recovery states. ITCM treated-control profiles are processed into ingredient-level perturbation states in the same feature space. Gene, pathway and transcription-factor views are then used to rank candidate ingredients for each patient-cell-type query and to test transfer across internal and external PBMC cohorts.

## Study design

ImmuneNavi treats ingredient prioritization as a recovery-matching problem rather than a simple disease-reversal task. The healthy reference supplies a shared coordinate system. The ranking target comes from the observed post-minus-pre treatment movement in paired PBMC data.

The released workflow uses seven public single-cell datasets:

- `GSE158055`: COVID-19 immune atlas used for Stage-I pretraining.
- `GSE265753`: paired long-COVID herbal-therapy cohort used for supervised recovery matching.
- `GSE273975`: paired allergic-rhinitis cohort used as an external transfer cohort.
- `GSE174609`: paired periodontitis cohort used as an external transfer cohort.
- `GSE226598`: paired SAVI cohort used as an external transfer cohort.
- `E-GEAD-635`: paired microscopic-polyangiitis cohort used as an external transfer cohort.
- `GSE168732`: paired Kawasaki-disease cohort used as an external transfer cohort.

On the perturbation side, ITCM treated-control expression profiles are converted into ingredient states. The candidate bank used by the manuscript contains 496 ingredients after preprocessing and feature alignment.

## System requirements

Create the conda environment and run commands from the repository root:

```bash
conda env create -f environment.yml
conda activate tcm-state-model
export PYTHONPATH="$PWD/src:$PWD/scripts/training:$PWD/scripts/evaluation"
```

A CUDA GPU is recommended for scVI/scANVI reference mapping and model training.

## Input data

Prepare these local inputs before running the workflow:

- GEO or public repository supplementary files for `GSE158055`, `GSE265753`, `GSE273975`, `GSE174609`, `GSE226598`, `E-GEAD-635` and `GSE168732`.
- CIMA reference AnnData files for B, CD4T, CD8T, Myeloid and NK lineages.
- ITCM ingredient metadata and expression or signature inputs required by `scripts/itcm/compute_itcm_state.py`.
- PROGENy, DoRothEA and Hallmark GMT resources.

Use `configs/paths.example.yaml` as the path template. The examples below use `data/` for inputs and `outputs/` for generated files. Most scripts expose explicit path arguments, so replace the example paths with local paths before running the full pipeline.

## Reproduction workflow

### 1. Preprocess the single-cell cohorts

```bash
python scripts/data_processing/GSE158055/gse158055_preprocess.py
python scripts/data_processing/GSE265753/gse265753_preprocess.py
python scripts/data_processing/GSE273975/gse273975_preprocess.py
python scripts/data_processing/GSE174609/gse174609_preprocess.py \
  --raw-tar data/GSE174609/suppl/GSE174609_RAW.tar \
  --out-dir outputs/GSE174609/preprocessed

python scripts/data_processing/GSE226598/gse226598_preprocess.py \
  --h5-dir data/GSE226598/raw/extracted \
  --out-dir outputs/GSE226598/gse226598_preprocessed_output \
  --fig-dir outputs/GSE226598/figures_gse226598

python scripts/data_processing/E-GEAD-635/e-gead-635_preprocess.py \
  --h5-dir data/E-GEAD-635/raw/extracted \
  --out-dir outputs/E-GEAD-635/e-gead-635_preprocessed_output \
  --fig-dir outputs/E-GEAD-635/figures_e-gead-635

python scripts/data_processing/GSE168732/gse168732_preprocess.py \
  --raw-tar data/GSE168732/raw/GSE168732_RAW.tar \
  --extracted-dir outputs/GSE168732/extracted_10x \
  --out-dir outputs/GSE168732/gse168732_preprocessed_output \
  --fig-dir outputs/GSE168732/figures_gse168732
```

### 2. Prepare reference mapping inputs and run scANVI mapping

```bash
python scripts/data_processing/GSE158055/prepare_reference_mapping.py
python scripts/data_processing/GSE158055/run_reference_mapping.py

python scripts/data_processing/GSE265753/prepare_reference_mapping.py
python scripts/data_processing/GSE265753/run_reference_mapping.py

python scripts/data_processing/GSE273975/prepare_reference_mapping.py
python scripts/data_processing/GSE273975/run_reference_mapping.py

python scripts/data_processing/GSE174609/prepare_reference_mapping.py \
  --gse-path outputs/GSE174609/preprocessed/gse174609_preprocessed_annotated.h5ad \
  --out-dir outputs/GSE174609/mapping_input
python scripts/data_processing/GSE174609/run_reference_mapping.py \
  --ref-path outputs/GSE174609/mapping_input/cima_ref_sharedgenes_counts.h5ad \
  --query-path outputs/GSE174609/mapping_input/gse_query_sharedgenes_counts.h5ad \
  --out-dir outputs/GSE174609/reference_mapping_output

python scripts/data_processing/GSE226598/prepare_reference_mapping.py
python scripts/data_processing/GSE226598/run_reference_mapping.py

python scripts/data_processing/E-GEAD-635/prepare_reference_mapping.py
python scripts/data_processing/E-GEAD-635/run_reference_mapping.py

python scripts/data_processing/GSE168732/prepare_reference_mapping.py
python scripts/data_processing/GSE168732/run_reference_mapping.py
```

### 3. Build deviation-state matrices

```bash
python scripts/data_processing/GSE158055/compute_deviation_vectors.py \
  --map-in-dir outputs/GSE158055/mapping_input \
  --map-out-dir outputs/GSE158055/reference_mapping_output \
  --out-dir outputs/GSE158055/deviation_output

python scripts/data_processing/GSE265753/compute_deviation_vectors.py \
  --map-in-dir outputs/GSE265753/mapping_input \
  --map-out-dir outputs/GSE265753/reference_mapping_output \
  --out-dir outputs/GSE265753/deviation_output

python scripts/data_processing/GSE273975/compute_deviation_vectors.py \
  --ref-path outputs/GSE273975/reference_mapping_output/cima_reference_with_scanvi_latent.h5ad \
  --query-path outputs/GSE273975/reference_mapping_output/gse_query_mapped_scanvi.h5ad \
  --out-dir outputs/GSE273975/deviation_output

python scripts/data_processing/GSE174609/compute_deviation_vectors.py \
  --ref-path outputs/GSE174609/reference_mapping_output/cima_reference_with_scanvi_latent.h5ad \
  --query-path outputs/GSE174609/reference_mapping_output/gse_query_mapped_scanvi.h5ad \
  --query-counts-path outputs/GSE174609/mapping_input/gse_query_sharedgenes_counts.h5ad \
  --mapped-obs-path outputs/GSE174609/reference_mapping_output/gse_query_mapped_obs.parquet \
  --out-dir outputs/GSE174609/deviation_output

python scripts/data_processing/GSE226598/compute_deviation_vectors.py
python scripts/data_processing/E-GEAD-635/compute_deviation_vectors.py
python scripts/data_processing/GSE168732/compute_deviation_vectors.py
```

### 4. Build the ITCM ingredient bank and query spaces

```bash
python scripts/itcm/compute_itcm_state.py \
  --target-dir outputs/ITCM/itcm_preproc \
  --resources-dir data/resources

python scripts/training/prepare_query_space.py \
  --base-dir outputs \
  --out-dir outputs/runs/trainprep

python scripts/training/prepare_external_query_space.py \
  --dataset GSE273975 \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad \
  --external-disease outputs/GSE273975/deviation_output/gse273975_disease_state.h5ad \
  --external-ideal outputs/GSE273975/deviation_output/gse273975_ideal_state.h5ad \
  --external-observed outputs/GSE273975/deviation_output/gse273975_observed_state.h5ad \
  --out-dir outputs/runs/external_gse273975

python scripts/training/prepare_external_query_space.py \
  --dataset GSE174609 \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad \
  --external-disease outputs/GSE174609/deviation_output/gse174609_disease_state.h5ad \
  --external-ideal outputs/GSE174609/deviation_output/gse174609_ideal_state.h5ad \
  --external-observed outputs/GSE174609/deviation_output/gse174609_observed_state.h5ad \
  --out-dir outputs/runs/external_gse174609

python scripts/training/prepare_external_query_space.py \
  --dataset GSE226598 \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad \
  --external-disease outputs/GSE226598/deviation_output/gse226598_disease_state.h5ad \
  --external-ideal outputs/GSE226598/deviation_output/gse226598_ideal_state.h5ad \
  --external-observed outputs/GSE226598/deviation_output/gse226598_observed_state.h5ad \
  --out-dir outputs/runs/external_gse226598

python scripts/training/prepare_external_query_space.py \
  --dataset E-GEAD-635 \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad \
  --external-disease outputs/E-GEAD-635/deviation_output/e-gead-635_disease_state.h5ad \
  --external-ideal outputs/E-GEAD-635/deviation_output/e-gead-635_ideal_state.h5ad \
  --external-observed outputs/E-GEAD-635/deviation_output/e-gead-635_observed_state.h5ad \
  --out-dir outputs/runs/external_egead635

python scripts/training/prepare_external_query_space.py \
  --dataset GSE168732 \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --itcm-pair-state outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad \
  --external-disease outputs/GSE168732/deviation_output/gse168732_disease_state.h5ad \
  --external-ideal outputs/GSE168732/deviation_output/gse168732_ideal_state.h5ad \
  --external-observed outputs/GSE168732/deviation_output/gse168732_observed_state.h5ad \
  --out-dir outputs/runs/external_gse168732
```

### 5. Train ImmuneNavi and run external validation

```bash
python scripts/training/train_stage1_pretrain.py \
  --bundle outputs/runs/trainprep/space_bundle.npz \
  --query-meta outputs/runs/trainprep/query_meta.csv \
  --out-dir outputs/runs/stage1_pretrain

python scripts/training/train_stage2_matcher.py \
  --bundle outputs/runs/trainprep/space_bundle.npz \
  --query-meta outputs/runs/trainprep/query_meta.csv \
  --itcm-meta outputs/runs/trainprep/itcm_meta.csv \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --stage1-ckpt outputs/runs/stage1_pretrain/stage1_pretrain_best.pt \
  --out-dir outputs/runs/stage2_matcher

python scripts/evaluation/external_validate.py \
  --dataset GSE273975 \
  --train-bundle outputs/runs/trainprep/space_bundle.npz \
  --train-query-meta outputs/runs/trainprep/query_meta.csv \
  --itcm-meta outputs/runs/trainprep/itcm_meta.csv \
  --external-bundle outputs/runs/external_gse273975/external_bundle.npz \
  --external-query-meta outputs/runs/external_gse273975/external_query_meta.csv \
  --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json \
  --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt \
  --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --out-dir outputs/runs/external_gse273975

python scripts/evaluation/external_validate.py \
  --dataset GSE174609 \
  --train-bundle outputs/runs/trainprep/space_bundle.npz \
  --train-query-meta outputs/runs/trainprep/query_meta.csv \
  --itcm-meta outputs/runs/trainprep/itcm_meta.csv \
  --external-bundle outputs/runs/external_gse174609/external_bundle.npz \
  --external-query-meta outputs/runs/external_gse174609/external_query_meta.csv \
  --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json \
  --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt \
  --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --out-dir outputs/runs/external_gse174609

python scripts/evaluation/external_validate.py \
  --dataset GSE226598 \
  --train-bundle outputs/runs/trainprep/space_bundle.npz \
  --train-query-meta outputs/runs/trainprep/query_meta.csv \
  --itcm-meta outputs/runs/trainprep/itcm_meta.csv \
  --external-bundle outputs/runs/external_gse226598/external_bundle.npz \
  --external-query-meta outputs/runs/external_gse226598/external_query_meta.csv \
  --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json \
  --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt \
  --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --out-dir outputs/runs/external_gse226598

python scripts/evaluation/external_validate.py \
  --dataset E-GEAD-635 \
  --train-bundle outputs/runs/trainprep/space_bundle.npz \
  --train-query-meta outputs/runs/trainprep/query_meta.csv \
  --itcm-meta outputs/runs/trainprep/itcm_meta.csv \
  --external-bundle outputs/runs/external_egead635/external_bundle.npz \
  --external-query-meta outputs/runs/external_egead635/external_query_meta.csv \
  --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json \
  --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt \
  --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --out-dir outputs/runs/external_egead635

python scripts/evaluation/external_validate.py \
  --dataset GSE168732 \
  --train-bundle outputs/runs/trainprep/space_bundle.npz \
  --train-query-meta outputs/runs/trainprep/query_meta.csv \
  --itcm-meta outputs/runs/trainprep/itcm_meta.csv \
  --external-bundle outputs/runs/external_gse168732/external_bundle.npz \
  --external-query-meta outputs/runs/external_gse168732/external_query_meta.csv \
  --stage2-summary outputs/runs/stage2_matcher/stage2_summary.json \
  --stage2-scratch-ckpt outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt \
  --stage2-pretrained-ckpt outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt \
  --feature-panel outputs/runs/trainprep/feature_panel.json \
  --out-dir outputs/runs/external_gse168732
```

## Expected outputs

The pipeline writes intermediate and final artifacts under `outputs/`. The main files to check are:

- Preprocessed cohort objects: `outputs/<dataset>/...preprocessed.../*.h5ad` or the dataset-specific preprocessed output directory shown above.
- Reference-mapped query objects and metadata: `outputs/<dataset>/reference_mapping_output/`.
- Disease, reference-restoration and observed-recovery state matrices: `outputs/<dataset>/deviation_output/`.
- ITCM ingredient perturbation states: `outputs/ITCM/itcm_preproc/itcm_pair_state.h5ad`.
- Training bundle and metadata: `outputs/runs/trainprep/space_bundle.npz`, `query_meta.csv`, `itcm_meta.csv` and `feature_panel.json`.
- Stage-I and Stage-II checkpoints and summaries: `outputs/runs/stage1_pretrain/` and `outputs/runs/stage2_matcher/`.
- External validation metrics and ranked outputs: `outputs/runs/external_gse273975/`, `outputs/runs/external_gse174609/`, `outputs/runs/external_gse226598/`, `outputs/runs/external_egead635/` and `outputs/runs/external_gse168732/`.

## Scope of this release

This code release is meant to reproduce the manuscript's core computational workflow. It is not a full mirror of the working analysis directory. In particular, it excludes large raw or processed datasets, trained model checkpoints, manuscript plotting scripts, rendered figures and baseline implementations that are not required for the main ImmuneNavi execution path.

## Citation

If you use this code, please cite the manuscript:

Hu C, Xiao B, Chen CY. **Reference-guided immune recovery matching prioritizes traditional Chinese medicine ingredients.**

Full journal details will be added after publication.
