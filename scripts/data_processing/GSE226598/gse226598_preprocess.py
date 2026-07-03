#!/usr/bin/env python3
from __future__ import annotations

import sys
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("IMMUNENAVI_DATA_ROOT", REPO_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("IMMUNENAVI_OUTPUT_ROOT", REPO_ROOT / "outputs"))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from preprocess_external import main


DEFAULT_ARGS = [
    "--dataset",
    "GSE226598",
    "--h5-dir",
    str(DATA_ROOT / "GSE226598" / "raw" / "extracted"),
    "--out-dir",
    str(OUTPUT_ROOT / "GSE226598" / "gse226598_preprocessed_output"),
    "--fig-dir",
    str(OUTPUT_ROOT / "GSE226598" / "figures_gse226598"),
    "--run-scrublet",
    "--strict-gse226598",
]


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *DEFAULT_ARGS, *sys.argv[1:]]
    main()
