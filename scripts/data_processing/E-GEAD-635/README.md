# E-GEAD-635 External Validation Workflow

This directory contains the production entry points and full local implementation for the E-GEAD-635 external validation dataset. Raw inputs are expected under `data/E-GEAD-635` and generated artifacts are written under `outputs/E-GEAD-635` by default.

Pipeline stages:

```bash
conda activate tcm-state-model
python scripts/data_processing/E-GEAD-635/e-gead-635_preprocess.py
python scripts/data_processing/E-GEAD-635/prepare_reference_mapping.py
python scripts/data_processing/E-GEAD-635/run_reference_mapping.py
python scripts/data_processing/E-GEAD-635/compute_deviation_vectors.py
python scripts/training/prepare_external_query_space.py --dataset E-GEAD-635
python scripts/evaluation/external_validate.py --dataset E-GEAD-635
```

Default outputs:

- Raw 10x files: `data/E-GEAD-635/raw`
- Preprocessed cells: `outputs/E-GEAD-635/e-gead-635_preprocessed_output`
- CIMA shared-gene mapping input: `outputs/E-GEAD-635/mapping_input`
- SCANVI reference-mapped query: `outputs/E-GEAD-635/reference_mapping_output`
- Disease/ideal/observed states: `outputs/E-GEAD-635/deviation_output`
- Frozen query-space projection and external validation: `outputs/runs/external_egead635`

The MPA `_2` samples are treated as post-treatment sensitivity pairs following the current metadata convention. The state construction uses `SCANVI_pred_label` cell-type labels.

Implementation files in this folder:

- `preprocess_external.py`
- `prepare_cima_mapping_input.py`
- `run_scanvi_mapping_impl.py`
- `build_scanvi_deviation_states.py`
- `common.py`
