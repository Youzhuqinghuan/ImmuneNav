from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models import TherapeuticMatcher, get_arch_config_from_ckpt
from tcm_common import (
    evaluate_external,
    load_json,
    precompute_external_targets,
    robust_z,
    set_seed,
)


DATASET_CONFIGS = {
    "GSE273975": {
        "external_bundle": "outputs/runs/external_gse273975/external_bundle.npz",
        "external_query_meta": "outputs/runs/external_gse273975/external_query_meta.csv",
        "out_dir": "outputs/runs/external_gse273975",
    },
    "GSE174609": {
        "external_bundle": "outputs/runs/external_gse174609/external_bundle.npz",
        "external_query_meta": "outputs/runs/external_gse174609/external_query_meta.csv",
        "out_dir": "outputs/runs/external_gse174609",
    },
    "GSE226598": {
        "external_bundle": "outputs/runs/external_gse226598/external_bundle.npz",
        "external_query_meta": "outputs/runs/external_gse226598/external_query_meta.csv",
        "out_dir": "outputs/runs/external_gse226598",
    },
    "E-GEAD-635": {
        "external_bundle": "outputs/runs/external_egead635/external_bundle.npz",
        "external_query_meta": "outputs/runs/external_egead635/external_query_meta.csv",
        "out_dir": "outputs/runs/external_egead635",
    },
    "GSE168732": {
        "external_bundle": "outputs/runs/external_gse168732/external_bundle.npz",
        "external_query_meta": "outputs/runs/external_gse168732/external_query_meta.csv",
        "out_dir": "outputs/runs/external_gse168732",
    },
}


def get_dataset_config(dataset: str) -> dict:
    key = str(dataset).upper()
    if key not in DATASET_CONFIGS:
        raise KeyError(f"Unsupported external dataset: {dataset}. Supported: {sorted(DATASET_CONFIGS)}")
    return DATASET_CONFIGS[key]


def resolve_path(path_value: str | Path, base_dirs: list[Path]) -> Path:
    path = Path(path_value)
    if path.exists():
        return path
    if path.is_absolute():
        return path
    for base_dir in base_dirs:
        candidate = base_dir / path
        if candidate.exists():
            return candidate
    return path


def build_external_score_fn(
    model: TherapeuticMatcher,
    train_bundle: dict,
    ext_bundle: dict,
    cell_type_map: dict[str, int],
    ext_meta: pd.DataFrame,
    device: torch.device,
):
    model.eval()
    with torch.no_grad():
        ing_g = torch.tensor(train_bundle["itcm_ing_gene"], dtype=torch.float32, device=device)
        ing_p = torch.tensor(train_bundle["itcm_ing_path"], dtype=torch.float32, device=device)
        ing_t = torch.tensor(train_bundle["itcm_ing_tf"], dtype=torch.float32, device=device)
        ingredient_state = model.encode_ingredient_bank_from_ingredients(ing_g, ing_p, ing_t)

    def _score(ext_qi: int) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            pg = torch.tensor(ext_bundle["ext_q_pre_gene"][ext_qi : ext_qi + 1], dtype=torch.float32, device=device)
            pp = torch.tensor(ext_bundle["ext_q_pre_path"][ext_qi : ext_qi + 1], dtype=torch.float32, device=device)
            pt = torch.tensor(ext_bundle["ext_q_pre_tf"][ext_qi : ext_qi + 1], dtype=torch.float32, device=device)
            cell_type = str(ext_meta.loc[ext_qi, "cell_type"])
            cell_idx = torch.tensor([cell_type_map[cell_type]], dtype=torch.long, device=device)
            state = model.encode_state(pg, pp, pt)
            target = model.predict_target(state, cell_idx)
            scores = model.score_all(target, ingredient_state)
            return scores.scores.squeeze(0).detach().cpu().numpy().astype(np.float32)

    return _score


def build_external_ensemble_score_fn(
    models: list[TherapeuticMatcher],
    train_bundle: dict,
    ext_bundle: dict,
    cell_type_map: dict[str, int],
    ext_meta: pd.DataFrame,
    device: torch.device,
    aggregation: str,
):
    ingredient_states = []
    for model in models:
        model.eval()
        with torch.no_grad():
            ing_g = torch.tensor(train_bundle["itcm_ing_gene"], dtype=torch.float32, device=device)
            ing_p = torch.tensor(train_bundle["itcm_ing_path"], dtype=torch.float32, device=device)
            ing_t = torch.tensor(train_bundle["itcm_ing_tf"], dtype=torch.float32, device=device)
            ingredient_states.append(model.encode_ingredient_bank_from_ingredients(ing_g, ing_p, ing_t))

    def _aggregate(score_list: list[np.ndarray]) -> np.ndarray:
        mats = []
        for s in score_list:
            if aggregation == "mean":
                mats.append(s.astype(np.float32))
            elif aggregation == "zscore_mean":
                mats.append(robust_z(s).astype(np.float32))
            else:
                raise ValueError(f"Unsupported ensemble aggregation: {aggregation}")
        return np.mean(np.stack(mats, axis=0), axis=0).astype(np.float32)

    def _score(ext_qi: int) -> np.ndarray:
        cell_type = str(ext_meta.loc[ext_qi, "cell_type"])
        cell_idx = torch.tensor([cell_type_map[cell_type]], dtype=torch.long, device=device)
        pg = torch.tensor(ext_bundle["ext_q_pre_gene"][ext_qi : ext_qi + 1], dtype=torch.float32, device=device)
        pp = torch.tensor(ext_bundle["ext_q_pre_path"][ext_qi : ext_qi + 1], dtype=torch.float32, device=device)
        pt = torch.tensor(ext_bundle["ext_q_pre_tf"][ext_qi : ext_qi + 1], dtype=torch.float32, device=device)
        out_scores = []
        for model, ing_state in zip(models, ingredient_states):
            model.eval()
            with torch.no_grad():
                state = model.encode_state(pg, pp, pt)
                target = model.predict_target(state, cell_idx)
                scores = model.score_all(target, ing_state)
                out_scores.append(scores.scores.squeeze(0).detach().cpu().numpy().astype(np.float32))
        return _aggregate(out_scores)

    return _score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="GSE273975", choices=sorted(DATASET_CONFIGS))
    ap.add_argument("--train-bundle", type=str, default="outputs/runs/trainprep/space_bundle.npz")
    ap.add_argument("--train-query-meta", type=str, default="outputs/runs/trainprep/query_meta.csv")
    ap.add_argument("--itcm-meta", type=str, default="outputs/runs/trainprep/itcm_meta.csv")
    ap.add_argument("--external-bundle", type=str, default=None)
    ap.add_argument("--external-query-meta", type=str, default=None)
    ap.add_argument("--stage2-summary", type=str, default="outputs/runs/stage2_matcher/stage2_summary.json")
    ap.add_argument("--stage2-scratch-ckpt", type=str, default="outputs/runs/stage2_matcher/stage2_ours_scratch_best.pt")
    ap.add_argument("--stage2-pretrained-ckpt", type=str, default="outputs/runs/stage2_matcher/stage2_ours_pretrained_best.pt")
    ap.add_argument("--feature-panel", type=str, default="outputs/runs/trainprep/feature_panel.json")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--fold-checkpoints-dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weight-source", type=str, choices=["fold_ensemble", "deployment_single"], default="fold_ensemble")
    ap.add_argument("--ensemble-aggregation", type=str, choices=["zscore_mean", "mean"], default="zscore_mean")
    ap.add_argument("--methods", type=str, default="ours_pretrained,ours_scratch")
    args = ap.parse_args()

    cfg = get_dataset_config(args.dataset)
    args.external_bundle = args.external_bundle or cfg["external_bundle"]
    args.external_query_meta = args.external_query_meta or cfg["external_query_meta"]
    args.out_dir = args.out_dir or cfg["out_dir"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    stage2_summary_path = Path(args.stage2_summary)
    if not stage2_summary_path.exists():
        raise FileNotFoundError(f"Stage-II summary not found: {stage2_summary_path}. Run train_stage2_matcher.py first.")
    path_bases = [Path.cwd(), Path(__file__).resolve().parent, stage2_summary_path.resolve().parent]

    train_bundle = np.load(args.train_bundle)
    train_meta = pd.read_csv(args.train_query_meta)
    train_meta = train_meta[train_meta["role"].astype(str) == "train"].copy().reset_index(drop=True)
    itcm_meta = pd.read_csv(args.itcm_meta)
    ext_bundle = np.load(args.external_bundle)
    ext_meta = pd.read_csv(args.external_query_meta).reset_index(drop=True)
    feature_panel = load_json(args.feature_panel)
    stage2_summary = load_json(stage2_summary_path)
    requested_methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    allowed_methods = {"ours_pretrained", "ours_scratch"}
    unsupported = sorted(set(requested_methods) - allowed_methods)
    if unsupported:
        raise ValueError(f"Unsupported methods in this release: {unsupported}")
    fold_dir_value = args.fold_checkpoints_dir
    if fold_dir_value is None:
        fold_dir_value = stage2_summary.get(
            "external_weight_recommendation",
            {},
        ).get("fold_checkpoints_dir", stage2_summary_path.parent / "fold_checkpoints")
    fold_ckpt_dir = resolve_path(fold_dir_value, path_bases)

    def _load_model(ckpt_path: str):
        ckpt = torch.load(str(resolve_path(ckpt_path, path_bases)), map_location="cpu")
        arch_cfg = get_arch_config_from_ckpt(ckpt)
        model = TherapeuticMatcher(
            gene_dim=int(ckpt["gene_dim"]),
            path_dim=int(ckpt["path_dim"]),
            tf_dim=int(ckpt["tf_dim"]),
            n_cell_types=int(ckpt["n_cell_types"]),
            token_dim=int(arch_cfg["token_dim"]),
            gene_chunk_size=int(arch_cfg["gene_chunk_size"]),
            path_chunk_size=int(arch_cfg["path_chunk_size"]),
            tf_chunk_size=int(arch_cfg["tf_chunk_size"]),
            view_depth=int(arch_cfg["view_depth"]),
            fusion_depth=int(arch_cfg["fusion_depth"]),
            dropout=float(arch_cfg["dropout"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return ckpt, model

    ext_targets = precompute_external_targets(train_bundle, ext_bundle)
    focus_ckpt_path = args.stage2_pretrained_ckpt if "ours_pretrained" in requested_methods else args.stage2_scratch_ckpt
    focus_ckpt_path = resolve_path(focus_ckpt_path, path_bases)
    focus_ckpt = torch.load(focus_ckpt_path, map_location="cpu")
    cell_type_map = focus_ckpt.get("cell_type_map")
    if not cell_type_map:
        raise ValueError("cell_type_map missing from Stage-II checkpoint; rerun train_stage2_matcher.py")
    print(f"External dataset queries: {len(ext_meta)} | patients={ext_meta['patient_id'].nunique()} | cell types={sorted(ext_meta['cell_type'].astype(str).unique().tolist())}")
    print("External evaluation uses frozen Stage-II checkpoint from the main GSE265753 study.")

    score_fns = {}
    focus_variant = "ours_pretrained" if "ours_pretrained" in requested_methods else "ours_scratch"
    for method, ckpt_path in {
        "ours_scratch": args.stage2_scratch_ckpt,
        "ours_pretrained": args.stage2_pretrained_ckpt,
    }.items():
        if method in requested_methods:
            if args.weight_source == "fold_ensemble":
                pattern = f"stage2_{method}_fold*.pt"
                fold_paths = sorted(fold_ckpt_dir.glob(pattern))
                if not fold_paths:
                    raise FileNotFoundError(f"No fold checkpoints found for {method} under {fold_ckpt_dir}. Run train_stage2_matcher.py with --save-fold-checkpoints.")
                models = []
                for fp in fold_paths:
                    _, model = _load_model(str(fp))
                    models.append(model)
                score_fns[method] = build_external_ensemble_score_fn(models, train_bundle, ext_bundle, cell_type_map, ext_meta, device, aggregation=args.ensemble_aggregation)
            else:
                _, model = _load_model(ckpt_path)
                score_fns[method] = build_external_score_fn(model, train_bundle, ext_bundle, cell_type_map, ext_meta, device)

    method_rows = []
    query_rows = []
    patient_rows = []
    score_mats = {}
    focus_score_mat = None
    for method in requested_methods:
        if method not in score_fns:
            continue
        fn = score_fns[method]
        metrics, q_df, p_df, score_mat = evaluate_external(ext_meta, ext_targets, lambda qi, fn=fn: fn(qi))
        q_df["method"] = method
        p_df["method"] = method
        method_rows.append({"method": method, **metrics, "metric_group": "primary_obs", "secondary_metric_group": "secondary_ideal"})
        query_rows.append(q_df)
        patient_rows.append(p_df)
        score_mats[method] = score_mat.astype(np.float32)
        if method == focus_variant:
            focus_score_mat = score_mat

    main_df = pd.DataFrame(method_rows).sort_values("patient_shifted_ndcg_obs_10", ascending=False).reset_index(drop=True)
    query_df = pd.concat(query_rows, axis=0, ignore_index=True)
    patient_df = pd.concat(patient_rows, axis=0, ignore_index=True)
    external_score_mats_path = out_dir / "external_score_mats.npz"
    external_target_mats_path = out_dir / "external_target_mats.npz"
    main_df.to_csv(out_dir / "external_main_results.csv", index=False)
    query_df.to_csv(out_dir / "external_query_metrics.csv", index=False)
    patient_df.to_csv(out_dir / "external_patient_results.csv", index=False)
    np.savez_compressed(external_score_mats_path, **score_mats)
    np.savez_compressed(
        external_target_mats_path,
        rel_obs=ext_targets["rel_obs"].astype(np.float32),
        rel_ideal=ext_targets["rel_ideal"].astype(np.float32),
    )

    summary = {
        "train_dataset": "GSE265753",
        "external_dataset": str(ext_meta["dataset"].iloc[0]) if "dataset" in ext_meta.columns else "GSE273975",
        "n_external_queries": int(len(ext_meta)),
        "n_external_patients": int(ext_meta["patient_id"].nunique()),
        "cell_types": sorted(ext_meta["cell_type"].astype(str).unique().tolist()),
        "loaded_checkpoints": {
            "ours_scratch": args.stage2_scratch_ckpt if "ours_scratch" in requested_methods else None,
            "ours_pretrained": args.stage2_pretrained_ckpt if "ours_pretrained" in requested_methods else None,
        },
        "weight_source": args.weight_source,
        "ensemble_aggregation": args.ensemble_aggregation,
        "fold_checkpoints_dir": str(fold_ckpt_dir),
        "methods": main_df.to_dict(orient="records"),
        "split_strategy": stage2_summary.get("split_strategy"),
        "frozen_components": [
            "shared gene/pathway/TF panel from trainprep",
            "ITCM ingredient bank",
            "pathway/TF z-score reference induced by ITCM pair state",
            "stage-II weights loaded directly from the main GSE265753 study",
        ],
        "primary_eval_target": "observed",
        "secondary_eval_target": "ideal_reference",
        "input_paths": {
            "train_bundle": args.train_bundle,
            "external_bundle": args.external_bundle,
            "external_query_meta": args.external_query_meta,
            "feature_panel": args.feature_panel,
        },
        "output_paths": {
            "external_score_mats": str(external_score_mats_path),
            "external_target_mats": str(external_target_mats_path),
        },
        "dataset_arg": args.dataset,
        "requested_methods": requested_methods,
        "focus_variant": focus_variant,
        "cima_role": "reference_atlas_and_healthy_anchor",
        "ideal_role": "secondary_reference_axis",
    }
    with open(out_dir / "external_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Done.")
    print(f"Saved external outputs to: {out_dir}")


if __name__ == "__main__":
    main()
