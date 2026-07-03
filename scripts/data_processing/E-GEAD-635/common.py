#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("IMMUNENAVI_OUTPUT_ROOT", REPO_ROOT / "outputs"))
DATASETS = ("E-GEAD-635",)

CIMA_DIR = Path(os.environ.get("IMMUNENAVI_CIMA_ROOT", REPO_ROOT / "data" / "CIMA"))
CIMA_FILES = {
    "B": CIMA_DIR / "CIMA_RNA_B_566569cells_36326genes_compressed_20260105.h5ad",
    "CD4T": CIMA_DIR / "CIMA_RNA_CD4T_2320103cells_36326genes_compressed_20260105.h5ad",
    "CD8T": CIMA_DIR / "CIMA_RNA_CD8T_2340449cells_36326genes_compressed_20260105.h5ad",
    "Myeloid": CIMA_DIR / "CIMA_RNA_Myeloid_754770cells_36326genes_compressed_20260105.h5ad",
    "NK": CIMA_DIR / "CIMA_RNA_NK_503083cells_36326genes_compressed_20260105.h5ad",
}

FROZEN_TRAINPREP = DATA_ROOT / "runs" / "trainprep"
STAGE2_DIR = DATA_ROOT / "runs" / "stage2_matcher"
RESOURCES_DIR = Path(os.environ.get("IMMUNENAVI_RESOURCES_ROOT", REPO_ROOT / "data" / "resources"))
ITCM_PAIR_STATE = DATA_ROOT / "ITCM" / "itcm_preproc" / "itcm_pair_state.h5ad"

DATASET_RULES: dict[str, dict[str, Any]] = {
    "GSE226598": {
        "paired_patients": ["P1", "P2", "P4", "P6"],
        "metadata_confidence": "strict",
        "exclude_sample_regex": [r"_T2$"],
        "notes": "SAVI paired pre/JAK-inhibitor post; P1_T2 is excluded by strict old-flow pairing.",
    },
    "E-GEAD-635": {
        "paired_patients": ["P1", "P3", "P5"],
        "metadata_confidence": "sensitivity",
        "exclude_sample_regex": [],
        "notes": "MPA _2 samples are treated as post-treatment sensitivity pairs pending manual metadata confirmation.",
    },
    "GSE168732": {
        "paired_patients": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "metadata_confidence": "strict",
        "exclude_sample_regex": [],
        "notes": "Kawasaki disease before/after IVIG pairs with healthy controls retained only for QC.",
    },
}


def dataset_prefix(dataset: str) -> str:
    return str(dataset).lower()


def dataset_root(dataset: str) -> Path:
    return DATA_ROOT / dataset


def preprocessed_output_dir(dataset: str) -> Path:
    return dataset_root(dataset) / f"{dataset_prefix(dataset)}_preprocessed_output"


def processed_dir(dataset: str) -> Path:
    return dataset_root(dataset)


def preprocessed_h5ad(dataset: str) -> Path:
    return preprocessed_output_dir(dataset) / f"{dataset_prefix(dataset)}_preprocessed_annotated.h5ad"


def mapping_input_dir(dataset: str) -> Path:
    return dataset_root(dataset) / "mapping_input"


def reference_mapping_dir(dataset: str) -> Path:
    return dataset_root(dataset) / "reference_mapping_output"


def deviation_dir(dataset: str) -> Path:
    return dataset_root(dataset) / "deviation_output"


def external_bundle_dir(dataset: str) -> Path:
    if dataset == "E-GEAD-635":
        return DATA_ROOT / "runs" / "external_egead635"
    return DATA_ROOT / "runs" / f"external_{dataset_prefix(dataset)}"


def frozen_validation_dir(dataset: str) -> Path:
    return external_bundle_dir(dataset)


def log_dir(dataset: str) -> Path:
    return dataset_root(dataset) / "logs"


def agent_report_path(name: str) -> Path:
    return DATA_ROOT / "runs" / "external_expansion_reports" / name


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def setup_logging(dataset: str, script_name: str, log_path: Path | None = None) -> logging.Logger:
    log_path = log_path or (log_dir(dataset) / f"{script_name}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(script_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.info("log_path=%s", log_path)
    return logger


def temp_runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/tcm-mplconfig")
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/tcm-numba-cache")
    env.setdefault("XDG_CACHE_HOME", "/tmp/tcm-xdg-cache")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    env.setdefault("NUMEXPR_NUM_THREADS", "8")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "8")
    return env


def run_logged(cmd: list[str], log_path: Path, *, dry_run: bool = False, cwd: Path = REPO_ROOT) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = " ".join(cmd)
    if dry_run:
        return {"command": rendered, "log_path": str(log_path), "dry_run": True, "returncode": None}
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"$ {rendered}\n\n")
        proc = subprocess.run(cmd, cwd=cwd, env=temp_runtime_env(), stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}; see {log_path}: {rendered}")
    return {"command": rendered, "log_path": str(log_path), "dry_run": False, "returncode": int(proc.returncode)}


def apply_dataset_pair_filters(obs, dataset: str):
    rules = DATASET_RULES[dataset]
    keep = obs["timepoint"].astype(str).eq("control") | obs["patient_id"].astype(str).isin(rules["paired_patients"])
    sample_ids = obs["sample_id"].astype(str)
    for pattern in rules.get("exclude_sample_regex", []):
        keep &= ~sample_ids.map(lambda x, p=pattern: bool(re.search(p, x)))
    return keep.values


def assert_project_data_path(path: Path) -> None:
    resolved = path.resolve()
    data_resolved = DATA_ROOT.resolve()
    if data_resolved not in [resolved, *resolved.parents]:
        raise ValueError(f"Refusing output path outside IMMUNENAVI_OUTPUT_ROOT: {path}")


def assert_temp_path(path: Path) -> None:
    assert_project_data_path(path)
