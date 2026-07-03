# GSE168732 External Validation Workflow

This directory contains the production entry points and full local implementation for the GSE168732 external validation dataset. Raw inputs are expected under `data/GSE168732` and generated artifacts are written under `outputs/GSE168732` by default.

Pipeline stages:

```bash
conda activate tcm-state-model
python scripts/data_processing/GSE168732/gse168732_preprocess.py
python scripts/data_processing/GSE168732/prepare_reference_mapping.py
python scripts/data_processing/GSE168732/run_reference_mapping.py
python scripts/data_processing/GSE168732/compute_deviation_vectors.py
python scripts/training/prepare_external_query_space.py --dataset GSE168732
python scripts/evaluation/external_validate.py --dataset GSE168732
```

Default outputs:

- Raw 10x files: `data/GSE168732/raw`
- Preprocessed cells: `outputs/GSE168732/gse168732_preprocessed_output`
- CIMA shared-gene mapping input: `outputs/GSE168732/mapping_input`
- SCANVI reference-mapped query: `outputs/GSE168732/reference_mapping_output`
- Disease/ideal/observed states: `outputs/GSE168732/deviation_output`
- Frozen query-space projection and external validation: `outputs/runs/external_gse168732`

The paired recovery rule uses Kawasaki disease before/after IVIG patients P1-P6. The state construction uses `SCANVI_pred_label` cell-type labels.

Implementation files in this folder:

- `preprocess_external.py`
- `prepare_cima_mapping_input.py`
- `run_scanvi_mapping_impl.py`
- `build_scanvi_deviation_states.py`
- `common.py`
