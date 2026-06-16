from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import (
    TherapeuticMatcher,
    add_arch_args,
    assert_stage1_arch_match,
    copy_backbone_as_teacher,
    get_arch_config_from_args,
    load_stage1_backbone,
)
from tcm_common import (
    bootstrap_block_ci,
    evaluate_ranking,
    load_json,
    make_inner_split,
    make_outer_folds,
    permutation_test_drug_labels,
    precompute_targets,
    set_seed,
    stable_name_seed,
    write_metric_catalog,
)


def build_ingredient_groups(itcm_meta: pd.DataFrame, n_pair_states: int, n_ing_states: int) -> tuple[List[np.ndarray], pd.DataFrame, pd.DataFrame]:
    if "state_level" in itcm_meta.columns:
        pair_meta = itcm_meta[itcm_meta["state_level"].astype(str) == "pair"].copy().reset_index(drop=True)
        ing_meta = itcm_meta[itcm_meta["state_level"].astype(str) == "ingredient"].copy().reset_index(drop=True)
    elif "bank_type" in itcm_meta.columns:
        pair_meta = itcm_meta[itcm_meta["bank_type"].astype(str) == "pair"].copy().reset_index(drop=True)
        ing_meta = itcm_meta[itcm_meta["bank_type"].astype(str) == "ingredient"].copy().reset_index(drop=True)
    else:
        pair_meta = itcm_meta.copy().reset_index(drop=True)
        ing_meta = pd.DataFrame()
    if len(pair_meta) != n_pair_states:
        raise ValueError(
            "ITCM pair metadata shape mismatch with bundle. "
            f"pair_meta={len(pair_meta)} n_pair_states={n_pair_states}"
        )
    if len(ing_meta) == 0:
        first_rows = pair_meta.groupby("ingredient_id", sort=False).head(1).copy().reset_index(drop=True)
        pair_counts = pair_meta.groupby("ingredient_id", sort=False).size().reset_index(name="n_pairs")
        ing_meta = first_rows.merge(pair_counts, on="ingredient_id", how="left", suffixes=("", "_count"))
        if "bank_type" in ing_meta.columns:
            ing_meta["bank_type"] = "ingredient"
        elif "state_level" in ing_meta.columns:
            ing_meta["state_level"] = "ingredient"
    if len(ing_meta) != n_ing_states:
        raise ValueError(
            "ITCM ingredient metadata shape mismatch with bundle. "
            f"ing_meta={len(ing_meta)} n_ing_states={n_ing_states}"
        )
    ing_to_rows = pair_meta.groupby("ingredient_id", sort=False).indices
    groups = []
    for ing_id in ing_meta["ingredient_id"].astype(str).tolist():
        groups.append(np.asarray(ing_to_rows[str(ing_id)], dtype=np.int64))
    return groups, pair_meta, ing_meta


def build_cell_type_index(train_meta: pd.DataFrame) -> dict[str, int]:
    cell_types = sorted(train_meta["cell_type"].astype(str).unique().tolist())
    return {ct: i for i, ct in enumerate(cell_types)}


def mechanism_analysis(bundle: dict, query_payloads: list[pd.DataFrame], score_payloads: list[np.ndarray], pathway_names: list[str], tf_names: list[str], topk: int = 10, topn: int = 12):
    rows = []
    for q_sub, score_mat in zip(query_payloads, score_payloads):
        for i in range(len(q_sub)):
            cell_type = str(q_sub.loc[i, "cell_type"])
            obs_path = bundle["train_q_obs_path"][int(q_sub.loc[i, "bundle_idx"])]
            obs_tf = bundle["train_q_obs_tf"][int(q_sub.loc[i, "bundle_idx"])]
            top_idx = np.argsort(-score_mat[i])[:topk]
            cand_path = bundle["itcm_ing_path"][top_idx].mean(axis=0)
            cand_tf = bundle["itcm_ing_tf"][top_idx].mean(axis=0)
            path_corr = cand_path * obs_path
            tf_corr = cand_tf * obs_tf
            path_order = np.argsort(-np.abs(obs_path))[:topn]
            tf_order = np.argsort(-np.abs(obs_tf))[:topn]
            for j in path_order:
                rows.append({"cell_type": cell_type, "feature_type": "hallmark", "feature_name": pathway_names[j], "obs_mean": float(obs_path[j]), "cand_mean": float(cand_path[j]), "concordance_mean": float(path_corr[j]), "abs_obs_mean": float(abs(obs_path[j]))})
            for j in tf_order:
                rows.append({"cell_type": cell_type, "feature_type": "tf", "feature_name": tf_names[j], "obs_mean": float(obs_tf[j]), "cand_mean": float(cand_tf[j]), "concordance_mean": float(tf_corr[j]), "abs_obs_mean": float(abs(obs_tf[j]))})
    if not rows:
        return pd.DataFrame(), {"selected_hallmarks": [], "selected_tfs": []}
    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["cell_type", "feature_type", "feature_name"], as_index=False)
        .agg(obs_mean=("obs_mean", "mean"), cand_mean=("cand_mean", "mean"), concordance_mean=("concordance_mean", "mean"), abs_obs_mean=("abs_obs_mean", "mean"))
    )
    selected_h = agg[agg["feature_type"] == "hallmark"].groupby("feature_name", as_index=False)["abs_obs_mean"].mean().sort_values("abs_obs_mean", ascending=False)["feature_name"].head(topn).tolist()
    selected_t = agg[agg["feature_type"] == "tf"].groupby("feature_name", as_index=False)["abs_obs_mean"].mean().sort_values("abs_obs_mean", ascending=False)["feature_name"].head(topn).tolist()
    agg = agg[((agg["feature_type"] == "hallmark") & agg["feature_name"].isin(selected_h)) | ((agg["feature_type"] == "tf") & agg["feature_name"].isin(selected_t))].copy()
    return agg, {"selected_hallmarks": selected_h, "selected_tfs": selected_t}


def _parse_anchor_targets(spec: str) -> Set[str]:
    out = {x.strip() for x in str(spec).split(",") if x.strip()}
    valid = {"pre", "ingredient", "obs"}
    bad = out - valid
    if bad:
        raise ValueError(f"Unsupported anchor targets: {sorted(bad)}")
    return out


def _chunked_anchor_mse(
    model: TherapeuticMatcher,
    teacher,
    g: torch.Tensor,
    p: torch.Tensor,
    t: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    if g.shape[0] == 0:
        return torch.tensor(0.0, device=g.device)
    losses = []
    for start in range(0, int(g.shape[0]), int(chunk_size)):
        end = min(int(g.shape[0]), start + int(chunk_size))
        cur = model.encode_state(g[start:end], p[start:end], t[start:end])
        with torch.no_grad():
            ref = teacher.encode(g[start:end], p[start:end], t[start:end])
        losses.append(F.mse_loss(cur["z_shared"], ref["z_shared"]))
    return torch.stack(losses).mean()


def build_score_fn(
    model: TherapeuticMatcher,
    bundle: dict,
    cell_type_map: dict[str, int],
    train_meta: pd.DataFrame,
    device: torch.device,
):
    model.eval()
    with torch.no_grad():
        ing_g = torch.tensor(bundle["itcm_ing_gene"], dtype=torch.float32, device=device)
        ing_p = torch.tensor(bundle["itcm_ing_path"], dtype=torch.float32, device=device)
        ing_t = torch.tensor(bundle["itcm_ing_tf"], dtype=torch.float32, device=device)
        ingredient_state = model.encode_ingredient_bank_from_ingredients(ing_g, ing_p, ing_t)

    def _score(qi: int) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            pg = torch.tensor(bundle["train_q_pre_gene"][qi : qi + 1], dtype=torch.float32, device=device)
            pp = torch.tensor(bundle["train_q_pre_path"][qi : qi + 1], dtype=torch.float32, device=device)
            pt = torch.tensor(bundle["train_q_pre_tf"][qi : qi + 1], dtype=torch.float32, device=device)
            cell_idx = torch.tensor([cell_type_map[str(train_meta.loc[qi, "cell_type"])]], dtype=torch.long, device=device)
            state = model.encode_state(pg, pp, pt)
            target = model.predict_target(state, cell_idx)
            scores = model.score_all(target, ingredient_state)
            return scores.scores.squeeze(0).detach().cpu().numpy().astype(np.float32)

    return _score


def train_matcher(
    variant: str,
    bundle: dict,
    train_meta: pd.DataFrame,
    train_idx: list[int],
    val_idx: list[int],
    cell_type_map: dict[str, int],
    args,
    targets: dict,
    device: torch.device,
    run_seed: int,
) -> tuple[TherapeuticMatcher, dict]:
    set_seed(run_seed)
    model = TherapeuticMatcher(
        gene_dim=bundle["train_q_pre_gene"].shape[1],
        path_dim=bundle["train_q_pre_path"].shape[1],
        tf_dim=bundle["train_q_pre_tf"].shape[1],
        n_cell_types=len(cell_type_map),
        token_dim=args.token_dim,
        gene_chunk_size=args.gene_chunk_size,
        path_chunk_size=args.path_chunk_size,
        tf_chunk_size=args.tf_chunk_size,
        view_depth=args.view_depth,
        fusion_depth=args.fusion_depth,
        dropout=args.dropout,
    ).to(device)
    use_stage1 = variant == "ours_pretrained"
    teacher = None
    if use_stage1 and args.stage1_ckpt:
        load_stage1_backbone(model, args.stage1_ckpt)
        teacher = copy_backbone_as_teacher(model).to(device)
        print(f"[stage1-init] loaded from {args.stage1_ckpt}")
    else:
        print(f"[{variant}] scratch initialization")

    lr_encoder = args.lr_encoder_pretrained if use_stage1 else args.lr_encoder_scratch
    warmup_freeze_epochs = args.warmup_freeze_epochs_pretrained if use_stage1 else args.warmup_freeze_epochs_scratch
    anchor_targets = _parse_anchor_targets(args.anchor_targets)

    encoder_params = list(model.backbone.parameters())
    head_params = list(model.generator.parameters()) + list(model.matcher.parameters())
    opt = torch.optim.AdamW(
        [{"params": encoder_params, "lr": lr_encoder}, {"params": head_params, "lr": args.lr_head}],
        weight_decay=args.wd,
    )

    Xg = torch.tensor(bundle["train_q_pre_gene"][train_idx], dtype=torch.float32)
    Xp = torch.tensor(bundle["train_q_pre_path"][train_idx], dtype=torch.float32)
    Xt = torch.tensor(bundle["train_q_pre_tf"][train_idx], dtype=torch.float32)
    Qobs = torch.tensor(bundle["train_q_obs_gene"][train_idx], dtype=torch.float32)
    Qobs_p = torch.tensor(bundle["train_q_obs_path"][train_idx], dtype=torch.float32)
    Qobs_t = torch.tensor(bundle["train_q_obs_tf"][train_idx], dtype=torch.float32)
    Qideal = torch.tensor(bundle["train_q_ideal_gene"][train_idx], dtype=torch.float32)
    Qideal_p = torch.tensor(bundle["train_q_ideal_path"][train_idx], dtype=torch.float32)
    Qideal_t = torch.tensor(bundle["train_q_ideal_tf"][train_idx], dtype=torch.float32)
    cell_ids = torch.tensor([cell_type_map[str(train_meta.loc[i, "cell_type"])] for i in train_idx], dtype=torch.long)
    ds = TensorDataset(
        Xg,
        Xp,
        Xt,
        Qobs,
        Qobs_p,
        Qobs_t,
        Qideal,
        Qideal_p,
        Qideal_t,
        cell_ids,
        torch.tensor(np.array(train_idx), dtype=torch.long),
    )
    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(run_seed))
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, generator=loader_gen)

    ing_g = torch.tensor(bundle["itcm_ing_gene"], dtype=torch.float32, device=device)
    ing_p = torch.tensor(bundle["itcm_ing_path"], dtype=torch.float32, device=device)
    ing_t = torch.tensor(bundle["itcm_ing_tf"], dtype=torch.float32, device=device)

    best_state, best_metric, bad = None, -1e18, 0
    history = []

    def _encode_backbone_eval(g: torch.Tensor, p: torch.Tensor, t: torch.Tensor):
        was_training = model.backbone.training
        model.backbone.eval()
        try:
            with torch.no_grad():
                return model.encode_state(g, p, t)
        finally:
            if was_training:
                model.backbone.train()

    def _encode_teacher(g: torch.Tensor, p: torch.Tensor, t: torch.Tensor):
        if teacher is None:
            raise RuntimeError("Teacher requested for scratch variant.")
        with torch.no_grad():
            return teacher.encode(g, p, t)

    for epoch in range(1, args.epochs + 1):
        model.train()
        requires = not (use_stage1 and epoch <= warmup_freeze_epochs)
        for p in model.backbone.parameters():
            p.requires_grad = requires
        tr_total = tr_rank = tr_target = tr_ideal = tr_anchor = 0.0
        n_steps = 0
        for pg, pp, pt, og, op, ot, ig, ip, it, ct, qi in loader:
            pg = pg.to(device)
            pp = pp.to(device)
            pt = pt.to(device)
            og = og.to(device)
            op = op.to(device)
            ot = ot.to(device)
            ig = ig.to(device)
            ip = ip.to(device)
            it = it.to(device)
            ct = ct.to(device)
            qi_np = qi.numpy()

            ingredient_state = _encode_backbone_eval(ing_g, ing_p, ing_t)
            pre_state = model.encode_state(pg, pp, pt)
            obs_state = _encode_backbone_eval(og, op, ot)
            ideal_state = _encode_backbone_eval(ig, ip, it)
            target_state = model.predict_target(pre_state, ct)
            match_out = model.score_all(target_state, ingredient_state)
            scores = match_out.scores

            soft_obs = torch.tensor(targets["soft_obs"][qi_np], dtype=torch.float32, device=device)
            logp = F.log_softmax(scores, dim=1)
            loss_rank = -(soft_obs * logp).sum(dim=1).mean()
            loss_target = (
                (1 - F.cosine_similarity(target_state["z_shared"], obs_state["z_shared"], dim=1)).mean()
                + (1 - F.cosine_similarity(target_state["z_path"], obs_state["z_path"], dim=1)).mean()
                + (1 - F.cosine_similarity(target_state["z_tf"], obs_state["z_tf"], dim=1)).mean()
            ) / 3.0
            if args.lambda_ideal_aux > 0:
                w = torch.tensor(targets["ideal_w"][qi_np], dtype=torch.float32, device=device)
                loss_ideal = ((1 - F.cosine_similarity(target_state["z_shared"], ideal_state["z_shared"], dim=1)) * w).mean()
            else:
                loss_ideal = torch.tensor(0.0, device=device)

            if use_stage1 and teacher is not None and args.lambda_anchor > 0:
                anchor_terms = []
                if "pre" in anchor_targets:
                    teacher_pre = _encode_teacher(pg, pp, pt)
                    anchor_terms.append(F.mse_loss(pre_state["z_shared"], teacher_pre["z_shared"]))
                if "ingredient" in anchor_targets:
                    if args.anchor_ingredient_sample_size > 0 and args.anchor_ingredient_sample_size < int(ing_g.shape[0]):
                        perm = torch.randperm(int(ing_g.shape[0]), device=ing_g.device)[: int(args.anchor_ingredient_sample_size)]
                        anchor_terms.append(
                            _chunked_anchor_mse(
                                model,
                                teacher,
                                ing_g[perm],
                                ing_p[perm],
                                ing_t[perm],
                                chunk_size=args.anchor_batch_size,
                            )
                        )
                    else:
                        anchor_terms.append(
                            _chunked_anchor_mse(
                                model,
                                teacher,
                                ing_g,
                                ing_p,
                                ing_t,
                                chunk_size=args.anchor_batch_size,
                            )
                        )
                if "obs" in anchor_targets:
                    anchor_terms.append(_chunked_anchor_mse(model, teacher, og, op, ot, chunk_size=args.anchor_batch_size))
                loss_anchor = torch.stack(anchor_terms).mean() if anchor_terms else torch.tensor(0.0, device=device)
            else:
                loss_anchor = torch.tensor(0.0, device=device)

            loss = loss_rank + args.lambda_target * loss_target + args.lambda_ideal_aux * loss_ideal + args.lambda_anchor * loss_anchor
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            tr_total += float(loss.item())
            tr_rank += float(loss_rank.item())
            tr_target += float(loss_target.item())
            tr_ideal += float(loss_ideal.item())
            tr_anchor += float(loss_anchor.item())
            n_steps += 1

        tr_total /= max(n_steps, 1)
        tr_rank /= max(n_steps, 1)
        tr_target /= max(n_steps, 1)
        tr_ideal /= max(n_steps, 1)
        tr_anchor /= max(n_steps, 1)

        score_fn = build_score_fn(model, bundle, cell_type_map, train_meta, device)
        val_metrics, _, _, _, _, _ = evaluate_ranking(train_meta, val_idx, score_fn, targets)
        score = 0.5 * val_metrics["patient_shifted_ndcg_obs_10"] + 0.5 * val_metrics["patient_top10_obs_alignment"]
        history.append(
            {
                "epoch": int(epoch),
                "train_total": float(tr_total),
                "train_obs_rank": float(tr_rank),
                "train_target": float(tr_target),
                "train_ideal_aux": float(tr_ideal),
                "train_anchor": float(tr_anchor),
                "val_patient_shifted_ndcg_obs_10": float(val_metrics["patient_shifted_ndcg_obs_10"]),
                "val_patient_top10_obs_alignment": float(val_metrics["patient_top10_obs_alignment"]),
                "selection_score": float(score),
            }
        )
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"[{variant}] epoch={epoch:03d} train_total={tr_total:.4f} train_anchor={tr_anchor:.4f} "
                f"val_sndcg10={val_metrics['patient_shifted_ndcg_obs_10']:.4f} "
                f"val_align={val_metrics['patient_top10_obs_alignment']:.4f}"
            )
        if score > best_metric + 1e-6:
            best_metric = score
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{variant}] early stop at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("No best state captured for TherapeuticMatcher.")
    model.load_state_dict(best_state)
    return model, {
        "best_selection_score": float(best_metric),
        "history": history,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "run_seed": int(run_seed),
        "lr_encoder": float(lr_encoder),
        "warmup_freeze_epochs": int(warmup_freeze_epochs),
        "lambda_anchor": float(args.lambda_anchor if use_stage1 else 0.0),
        "anchor_targets": sorted(anchor_targets) if use_stage1 else [],
        "used_stage1": bool(use_stage1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=str, default="data/runs/trainprep/space_bundle.npz")
    ap.add_argument("--query-meta", type=str, default="data/runs/trainprep/query_meta.csv")
    ap.add_argument("--itcm-meta", type=str, default="data/runs/trainprep/itcm_meta.csv")
    ap.add_argument("--feature-panel", type=str, default="data/runs/trainprep/feature_panel.json")
    ap.add_argument("--stage1-ckpt", type=str, default="data/runs/stage1_pretrain/stage1_pretrain_best.pt")
    ap.add_argument("--out-dir", type=str, default="data/runs/stage2_matcher")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-encoder-scratch", type=float, default=2e-4)
    ap.add_argument("--lr-encoder-pretrained", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--warmup-freeze-epochs-scratch", type=int, default=5)
    ap.add_argument("--warmup-freeze-epochs-pretrained", type=int, default=10)
    ap.add_argument("--lambda-target", type=float, default=1.0)
    ap.add_argument("--lambda-ideal-aux", type=float, default=0.0)
    ap.add_argument("--lambda-anchor", type=float, default=0.05)
    ap.add_argument("--anchor-targets", type=str, default="pre")
    ap.add_argument("--anchor-batch-size", type=int, default=64)
    ap.add_argument("--anchor-ingredient-sample-size", type=int, default=128)
    ap.add_argument("--bootstrap-iters", type=int, default=1000)
    ap.add_argument("--permutation-iters", type=int, default=200)
    ap.add_argument("--mechanism-topk", type=int, default=10)
    ap.add_argument("--mechanism-topn", type=int, default=12)
    ap.add_argument("--save-fold-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fold-train-seed-offset", type=int, default=100)
    ap.add_argument("--deployment-split-seed", type=int, default=1042)
    ap.add_argument("--deployment-train-seed", type=int, default=2042)
    ap.add_argument("--methods", type=str, default="ours_pretrained,ours_scratch")
    ap.add_argument("--save-query-metrics", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save-fold-metrics", action=argparse.BooleanOptionalAction, default=True)
    add_arch_args(ap)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    bundle = np.load(args.bundle)
    query_meta = pd.read_csv(args.query_meta)
    itcm_meta = pd.read_csv(args.itcm_meta)
    feature_panel = load_json(args.feature_panel)
    pathway_names = list(feature_panel["shared_pathways"])
    tf_names = list(feature_panel["shared_tfs"])

    train_meta = query_meta[query_meta["role"].astype(str) == "train"].copy().reset_index(drop=True)
    if int(bundle["train_q_pre_gene"].shape[0]) != len(train_meta):
        raise ValueError("train rows mismatch between bundle and query_meta")
    _, _, ing_meta = build_ingredient_groups(itcm_meta, int(bundle["itcm_pair_gene"].shape[0]), int(bundle["itcm_ing_gene"].shape[0]))
    cell_type_map = build_cell_type_index(train_meta)
    targets = precompute_targets(bundle, train_meta)

    print(f"Stage-II train queries: {len(train_meta)} | patients={train_meta['patient_id'].nunique()} | cell types={sorted(train_meta['cell_type'].astype(str).unique().tolist())}")
    print(f"ITCM pair bank: {bundle['itcm_pair_gene'].shape[0]} | ingredient bank: {bundle['itcm_ing_gene'].shape[0]}")
    print("Patient-level aggregation: fixed equal weights")

    folds, split_strategy = make_outer_folds(train_meta, args.seed)
    print(f"Outer split strategy: {split_strategy} | folds={len(folds)}")
    requested_methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    allowed_methods = {"ours_pretrained", "ours_scratch"}
    unsupported = sorted(set(requested_methods) - allowed_methods)
    if unsupported:
        raise ValueError(f"Unsupported methods in this release: {unsupported}")
    if "ours_pretrained" in requested_methods:
        assert_stage1_arch_match(args.stage1_ckpt, get_arch_config_from_args(args))
    print(f"Requested methods: {requested_methods}")
    focus_variant = "ours_pretrained" if "ours_pretrained" in requested_methods else "ours_scratch"

    fold_rows, query_rows_all, patient_rows_all = [], [], []
    payload_query, payload_scores, payload_obs, payload_ideal = [], [], [], []

    for fold_id, (outer_train_idx, outer_test_idx) in enumerate(folds, start=1):
        print(f"\n=== Outer fold {fold_id}/{len(folds)} ===")
        inner_train_idx, inner_val_idx = make_inner_split(train_meta, outer_train_idx, args.seed + fold_id)
        print(f"train={len(inner_train_idx)} | inner_val={len(inner_val_idx)} | outer_test={len(outer_test_idx)}")
        for variant in ["ours_scratch", "ours_pretrained"]:
            if variant not in requested_methods:
                continue
            variant_seed_offset = 0 if variant == "ours_scratch" else 1
            run_seed = int(args.seed + args.fold_train_seed_offset * fold_id + variant_seed_offset)
            model, train_info = train_matcher(variant, bundle, train_meta, inner_train_idx, inner_val_idx, cell_type_map, args, targets, device, run_seed=run_seed)
            score_fn = build_score_fn(model, bundle, cell_type_map, train_meta, device)
            final_metrics, q_df, p_df, score_mat, rel_obs_mat, rel_ideal_mat = evaluate_ranking(train_meta, outer_test_idx, score_fn, targets)
            fold_rows.append({"method": variant, "fold": fold_id, **final_metrics})
            q_df["method"] = variant
            q_df["fold"] = fold_id
            query_rows_all.append(q_df)
            p_df["method"] = variant
            p_df["fold"] = fold_id
            patient_rows_all.append(p_df)
            if variant == focus_variant:
                payload_query.append(train_meta.iloc[outer_test_idx].copy().reset_index(drop=True))
                payload_scores.append(score_mat)
                payload_obs.append(rel_obs_mat)
                payload_ideal.append(rel_ideal_mat)
            if args.save_fold_checkpoints:
                fold_ckpt = {
                    "variant": variant,
                    "fold": int(fold_id),
                    "model_state_dict": model.state_dict(),
                    "gene_dim": int(bundle["train_q_pre_gene"].shape[1]),
                    "path_dim": int(bundle["train_q_pre_path"].shape[1]),
                    "tf_dim": int(bundle["train_q_pre_tf"].shape[1]),
                    "n_cell_types": int(len(cell_type_map)),
                    "cell_type_map": cell_type_map,
                    "ingredient_ids": ing_meta["ingredient_id"].astype(str).tolist(),
                    "outer_train_idx": [int(x) for x in outer_train_idx],
                    "outer_test_idx": [int(x) for x in outer_test_idx],
                    "inner_train_idx": [int(x) for x in inner_train_idx],
                    "inner_val_idx": [int(x) for x in inner_val_idx],
                    "training_summary": train_info,
                    "fold_metrics": final_metrics,
                    "config": {**vars(args), **get_arch_config_from_args(args)},
                    "model_name": "TherapeuticMatcher",
                    "stage1_ckpt_path": args.stage1_ckpt if variant == "ours_pretrained" else None,
                    "primary_supervision": "observed_recovery_relevance",
                    "ideal_role": "secondary_reference_axis",
                    "cima_role": "reference_atlas_and_healthy_anchor",
                }
                fold_dir = out_dir / "fold_checkpoints"
                fold_dir.mkdir(parents=True, exist_ok=True)
                torch.save(fold_ckpt, fold_dir / f"stage2_{variant}_fold{fold_id}.pt")
            if train_info["history"]:
                last = train_info["history"][-1]
                print(f"[{variant}_fold{fold_id}] best_score={train_info['best_selection_score']:.4f} last_epoch={last['epoch']:03d}")


    fold_df = pd.DataFrame(fold_rows)
    summary_df = fold_df.groupby("method", as_index=False).mean(numeric_only=True)
    query_df = pd.concat(query_rows_all, axis=0, ignore_index=True)
    patient_df = pd.concat(patient_rows_all, axis=0, ignore_index=True)
    boot_rows = []
    for method, q_sub in query_df.groupby("method", observed=True):
        p_sub = patient_df[patient_df["method"] == method].copy().reset_index(drop=True)
        boot_rows.append({"method": method, **bootstrap_block_ci(q_sub.reset_index(drop=True), p_sub, n_boot=args.bootstrap_iters, seed=args.seed + stable_name_seed(method))})
    boot_df = pd.DataFrame(boot_rows)
    perm_rows = []
    if payload_query and focus_variant in requested_methods:
        perm_rows.append(
            {
                "method": focus_variant,
                **permutation_test_drug_labels(
                    pd.concat(payload_query, axis=0, ignore_index=True),
                    np.vstack(payload_scores).astype(np.float32),
                    np.vstack(payload_obs).astype(np.float32),
                    np.vstack(payload_ideal).astype(np.float32),
                    n_perm=args.permutation_iters,
                    seed=args.seed + stable_name_seed(focus_variant),
                ),
            }
        )
    perm_df = pd.DataFrame(perm_rows)
    main_df = summary_df.merge(boot_df, on="method", how="left")
    if len(perm_df) > 0:
        main_df = main_df.merge(perm_df, on="method", how="left")
    focus_mech_df, mech_summary = mechanism_analysis(bundle, payload_query, payload_scores, pathway_names, tf_names, topk=args.mechanism_topk, topn=args.mechanism_topn)
    if focus_variant in requested_methods:
        for k, v in mech_summary.items():
            if not isinstance(v, list):
                main_df.loc[main_df["method"] == focus_variant, k] = v
    main_df["metric_group"] = "primary_obs"
    main_df["secondary_metric_group"] = "secondary_ideal"
    main_df = main_df.sort_values("patient_shifted_ndcg_obs_10", ascending=False).reset_index(drop=True)

    main_df.to_csv(out_dir / "stage2_main_results.csv", index=False)
    patient_df.to_csv(out_dir / "stage2_patient_results.csv", index=False)
    if args.save_query_metrics:
        query_df.to_csv(out_dir / "stage2_query_metrics.csv", index=False)
    if args.save_fold_metrics:
        fold_df.to_csv(out_dir / "stage2_fold_metrics.csv", index=False)
    if len(focus_mech_df) > 0:
        focus_mech_df.to_csv(out_dir / "stage2_focus_mechanism_features.csv", index=False)

    write_metric_catalog(out_dir / "stage2_metric_catalog.csv")

    deployment_checkpoints = {}
    final_train_idx, final_val_idx = make_inner_split(train_meta, list(range(len(train_meta))), int(args.deployment_split_seed))
    for variant in ["ours_scratch", "ours_pretrained"]:
        if variant not in requested_methods:
            continue
        print(f"\n=== Final refit for deployment: {variant} ===")
        variant_seed_offset = 0 if variant == "ours_scratch" else 1
        run_seed = int(args.deployment_train_seed + variant_seed_offset)
        model, train_info = train_matcher(variant, bundle, train_meta, final_train_idx, final_val_idx, cell_type_map, args, targets, device, run_seed=run_seed)
        ckpt = {
            "variant": variant,
            "model_state_dict": model.state_dict(),
            "gene_dim": int(bundle["train_q_pre_gene"].shape[1]),
            "path_dim": int(bundle["train_q_pre_path"].shape[1]),
            "tf_dim": int(bundle["train_q_pre_tf"].shape[1]),
            "n_cell_types": int(len(cell_type_map)),
            "cell_type_map": cell_type_map,
            "ingredient_ids": ing_meta["ingredient_id"].astype(str).tolist(),
            "refit_train_idx": [int(x) for x in final_train_idx],
            "refit_val_idx": [int(x) for x in final_val_idx],
            "training_summary": train_info,
            "config": {**vars(args), **get_arch_config_from_args(args)},
            "model_name": "TherapeuticMatcher",
            "stage1_ckpt_path": args.stage1_ckpt if variant == "ours_pretrained" else None,
            "primary_supervision": "observed_recovery_relevance",
            "ideal_role": "secondary_reference_axis",
            "cima_role": "reference_atlas_and_healthy_anchor",
        }
        ckpt_path = out_dir / f"stage2_{variant}_best.pt"
        torch.save(ckpt, ckpt_path)
        deployment_checkpoints[variant] = str(ckpt_path)
    with open(out_dir / "stage2_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "split_strategy": split_strategy,
                "n_queries": int(len(train_meta)),
                "n_patients": int(train_meta["patient_id"].nunique()),
                "patient_weight_mode": "equal",
                "bootstrap_iters": int(args.bootstrap_iters),
                "permutation_iters": int(args.permutation_iters),
                "deployment_checkpoints": deployment_checkpoints,
                "methods": main_df.to_dict(orient="records"),
                "selected_hallmarks": mech_summary.get("selected_hallmarks", []),
                "selected_tfs": mech_summary.get("selected_tfs", []),
                "inherited_settings": {
                    "seed": args.seed,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr_head": args.lr_head,
                    "lr_encoder_scratch": args.lr_encoder_scratch,
                    "lr_encoder_pretrained": args.lr_encoder_pretrained,
                    "wd": args.wd,
                    "patience": args.patience,
                    "warmup_freeze_epochs_scratch": args.warmup_freeze_epochs_scratch,
                    "warmup_freeze_epochs_pretrained": args.warmup_freeze_epochs_pretrained,
                    "lambda_target": args.lambda_target,
                    "lambda_ideal_aux": args.lambda_ideal_aux,
                    "lambda_anchor": args.lambda_anchor,
                    "anchor_targets": sorted(_parse_anchor_targets(args.anchor_targets)),
                    "bootstrap_iters": args.bootstrap_iters,
                    "permutation_iters": args.permutation_iters,
                    "fold_train_seed_offset": args.fold_train_seed_offset,
                    "deployment_split_seed": args.deployment_split_seed,
                    "deployment_train_seed": args.deployment_train_seed,
                },
                "model_settings": {
                    "token_dim": args.token_dim,
                    "gene_chunk_size": args.gene_chunk_size,
                    "path_chunk_size": args.path_chunk_size,
                    "tf_chunk_size": args.tf_chunk_size,
                    "view_depth": args.view_depth,
                    "fusion_depth": args.fusion_depth,
                },
                "input_paths": {
                    "bundle": args.bundle,
                    "query_meta": args.query_meta,
                    "itcm_meta": args.itcm_meta,
                    "feature_panel": args.feature_panel,
                    "stage1_ckpt": args.stage1_ckpt,
                },
                "requested_methods": requested_methods,
                "focus_variant": focus_variant,
                "reproducibility_rules": {
                    "fold_inner_split_seed_rule": "seed + fold_id",
                    "fold_training_seed_rule": "seed + fold_train_seed_offset * fold_id + variant_offset",
                    "variant_offset": {"ours_scratch": 0, "ours_pretrained": 1},
                    "deployment_split_seed": int(args.deployment_split_seed),
                    "deployment_training_seed_rule": "deployment_train_seed + variant_offset",
                    "deployment_train_idx": [int(x) for x in final_train_idx],
                    "deployment_val_idx": [int(x) for x in final_val_idx],
                },
                "external_weight_recommendation": {
                    "default": "fold_ensemble",
                    "score_aggregation": "zscore_mean",
                    "fold_checkpoints_dir": str(out_dir / "fold_checkpoints"),
                },
                "primary_supervision": "observed_recovery_relevance",
                "ideal_role": "secondary_reference_axis",
                "cima_role": "reference_atlas_and_healthy_anchor",
            },
            f,
            indent=2,
        )
    print("Done.")
    print(f"Saved Stage-II outputs to: {out_dir}")


if __name__ == "__main__":
    main()
