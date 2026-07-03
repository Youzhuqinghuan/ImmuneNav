# GSE226598 External Validation Workflow

This directory contains the production entry points and full local implementation for the GSE226598 external validation dataset. Raw inputs are expected under `data/GSE226598` and generated artifacts are written under `outputs/GSE226598` by default.

Pipeline stages:

```bash
conda activate tcm-state-model
python scripts/data_processing/GSE226598/gse226598_preprocess.py
python scripts/data_processing/GSE226598/prepare_reference_mapping.py
python scripts/data_processing/GSE226598/run_reference_mapping.py
python scripts/data_processing/GSE226598/compute_deviation_vectors.py
python scripts/training/prepare_external_query_space.py --dataset GSE226598
python scripts/evaluation/external_validate.py --dataset GSE226598
```

Default outputs:

- Raw 10x files: `data/GSE226598/raw`
- Preprocessed cells: `outputs/GSE226598/gse226598_preprocessed_output`
- CIMA shared-gene mapping input: `outputs/GSE226598/mapping_input`
- SCANVI reference-mapped query: `outputs/GSE226598/reference_mapping_output`
- Disease/ideal/observed states: `outputs/GSE226598/deviation_output`
- Frozen query-space projection and external validation: `outputs/runs/external_gse226598`

The pre/post pairing rule is strict SAVI pairing for P1, P2, P4, and P6, excluding the P1 T2 sample. The state construction uses `SCANVI_pred_label` cell-type labels.

Implementation files in this folder:

- `preprocess_external.py`
- `prepare_cima_mapping_input.py`
- `run_scanvi_mapping_impl.py`
- `build_scanvi_deviation_states.py`
- `common.py`
