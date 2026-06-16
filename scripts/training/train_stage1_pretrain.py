from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import Stage1StateModel, add_arch_args, alignment_loss, contrastive_loss, get_arch_config_from_args, reconstruction_loss
from tcm_common import grouped_patient_split, set_seed, write_metric_catalog


def mask_noise(x: torch.Tensor, p: float = 0.15) -> torch.Tensor:
    if p <= 0:
        return x
    mask = torch.rand_like(x) < p
    out = x.clone()
    out[mask] = 0.0
    return out


def _make_batches(n_items: int, batch_size: int, shuffle_seed: int) -> list[np.ndarray]:
    idx = np.arange(n_items)
    rng = np.random.default_rng(shuffle_seed)
    rng.shuffle(idx)
    return [idx[i : i + batch_size] for i in range(0, len(idx), batch_size)]


def _sample_mixed_batches(
    disease_arrays: dict,
    itcm_arrays: dict,
    disease_batch: int,
    itcm_batch: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    disease_batches = _make_batches(disease_arrays["gene"].shape[0], disease_batch, seed)
    itcm_batches = _make_batches(itcm_arrays["gene"].shape[0], itcm_batch, seed + 1)
    n_steps = max(len(disease_batches), len(itcm_batches))
    out = []
    for i in range(n_steps):
        db = disease_batches[i % len(disease_batches)]
        ib = itcm_batches[i % len(itcm_batches)]
        g = np.vstack([disease_arrays["gene"][db], itcm_arrays["gene"][ib]]).astype(np.float32)
        p = np.vstack([disease_arrays["path"][db], itcm_arrays["path"][ib]]).astype(np.float32)
        t = np.vstack([disease_arrays["tf"][db], itcm_arrays["tf"][ib]]).astype(np.float32)
        out.append((g, p, t))
    return out


@torch.no_grad()
def evaluate_model(model: Stage1StateModel, val_arrays: dict, device: torch.device, args) -> dict:
    model.eval()
    xg = torch.tensor(val_arrays["gene"], dtype=torch.float32, device=device)
    xp = torch.tensor(val_arrays["path"], dtype=torch.float32, device=device)
    xt = torch.tensor(val_arrays["tf"], dtype=torch.float32, device=device)
    out1 = model(xg, xp, xt)
    out2 = model(mask_noise(xg, args.mask_prob), mask_noise(xp, args.mask_prob), mask_noise(xt, args.mask_prob))
    rec, parts = reconstruction_loss(out1["rg"], out1["rp"], out1["rt"], xg, xp, xt)
    ali = alignment_loss(out1["z_gene"], out1["z_path"], out1["z_tf"])
    ctr = contrastive_loss(out1["z_proj"], out2["z_proj"])
    val = rec + args.lambda_align * ali + args.lambda_contrast * ctr
    if val_arrays["pair_gene"].shape[0] > 0:
        dg = torch.tensor(val_arrays["pair_gene"], dtype=torch.float32, device=device)
        dp = torch.tensor(val_arrays["pair_path"], dtype=torch.float32, device=device)
        dt = torch.tensor(val_arrays["pair_tf"], dtype=torch.float32, device=device)
        ig = torch.tensor(val_arrays["ideal_gene"], dtype=torch.float32, device=device)
        ip = torch.tensor(val_arrays["ideal_path"], dtype=torch.float32, device=device)
        it = torch.tensor(val_arrays["ideal_tf"], dtype=torch.float32, device=device)
        disease_state = model.encode(dg, dp, dt)
        ideal_state = model.encode(ig, ip, it)
        pred_shared = model.predict_ideal_shared(disease_state["z_shared"])
        ideal_pair = 1 - F.cosine_similarity(pred_shared, ideal_state["z_shared"], dim=1).mean()
    else:
        ideal_pair = torch.tensor(0.0, device=device)
    val = val + args.lambda_ideal_pair * ideal_pair
    return {
        "val_recon_total": float(rec.item()),
        "val_recon_gene": parts["gene"],
        "val_recon_path": parts["path"],
        "val_recon_tf": parts["tf"],
        "val_align": float(ali.item()),
        "val_contrast": float(ctr.item()),
        "val_ideal_pair": float(ideal_pair.item()),
        "val_score": -float(val.item()),
    }


@torch.no_grad()
def export_latent(model: Stage1StateModel, arrays: dict, device: torch.device) -> dict:
    xg = torch.tensor(arrays["gene"], dtype=torch.float32, device=device)
    xp = torch.tensor(arrays["path"], dtype=torch.float32, device=device)
    xt = torch.tensor(arrays["tf"], dtype=torch.float32, device=device)
    out = model.encode(xg, xp, xt)
    return {
        "z_shared": out["z_shared"].cpu().numpy().astype(np.float32),
        "z_gene": out["z_gene"].cpu().numpy().astype(np.float32),
        "z_path": out["z_path"].cpu().numpy().astype(np.float32),
        "z_tf": out["z_tf"].cpu().numpy().astype(np.float32),
    }

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=str, default="data/runs/trainprep/space_bundle.npz")
    ap.add_argument("--query-meta", type=str, default="data/runs/trainprep/query_meta.csv")
    ap.add_argument("--out-dir", type=str, default="data/runs/stage1_pretrain")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--mask-prob", type=float, default=0.15)
    ap.add_argument("--lambda-recon", type=float, default=1.0)
    ap.add_argument("--lambda-align", type=float, default=0.1)
    ap.add_argument("--lambda-contrast", type=float, default=0.1)
    ap.add_argument("--lambda-ideal-pair", type=float, default=0.1)
    ap.add_argument("--batch-mix-disease", type=float, default=0.5)
    ap.add_argument("--batch-mix-itcm", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--stage1-extra-source", type=str, choices=["none", "gse265753_obs"], default="none")
    add_arch_args(ap)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    bundle = np.load(args.bundle)
    meta = pd.read_csv(args.query_meta)
    meta_pre = meta[meta["role"].astype(str) == "pretrain"].copy().reset_index(drop=True)
    meta_train = meta[meta["role"].astype(str) == "train"].copy().reset_index(drop=True)
    n_pre = int(bundle["pretrain_q_pre_gene"].shape[0])
    if len(meta_pre) != n_pre:
        raise ValueError("pretrain meta rows do not match bundle count")
    train_idx, val_idx = grouped_patient_split(meta_pre, args.val_frac, args.seed)
    print(f"Pretrain disease states: {len(meta_pre)} | train={len(train_idx)} | val={len(val_idx)} | patients={meta_pre['patient_id'].nunique()}")

    it_all = np.arange(bundle["itcm_pair_gene"].shape[0])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(it_all)
    n_val_it = max(1, int(round(len(it_all) * args.val_frac)))
    it_val_idx = np.sort(it_all[:n_val_it])
    it_train_idx = np.sort(it_all[n_val_it:])

    disease_train = {
        "gene": bundle["pretrain_q_pre_gene"][train_idx].astype(np.float32),
        "path": bundle["pretrain_q_pre_path"][train_idx].astype(np.float32),
        "tf": bundle["pretrain_q_pre_tf"][train_idx].astype(np.float32),
    }
    disease_val = {
        "gene": bundle["pretrain_q_pre_gene"][val_idx].astype(np.float32),
        "path": bundle["pretrain_q_pre_path"][val_idx].astype(np.float32),
        "tf": bundle["pretrain_q_pre_tf"][val_idx].astype(np.float32),
    }
    extra_train_n = 0
    extra_val_n = 0
    if args.stage1_extra_source == "gse265753_obs":
        if int(bundle["train_q_obs_gene"].shape[0]) != len(meta_train):
            raise ValueError("train rows mismatch between bundle and query_meta for --stage1-extra-source gse265753_obs")
        extra_train_idx, extra_val_idx = grouped_patient_split(meta_train, args.val_frac, args.seed + 77)
        disease_train = {
            "gene": np.vstack([disease_train["gene"], bundle["train_q_obs_gene"][extra_train_idx].astype(np.float32)]).astype(np.float32),
            "path": np.vstack([disease_train["path"], bundle["train_q_obs_path"][extra_train_idx].astype(np.float32)]).astype(np.float32),
            "tf": np.vstack([disease_train["tf"], bundle["train_q_obs_tf"][extra_train_idx].astype(np.float32)]).astype(np.float32),
        }
        disease_val = {
            "gene": np.vstack([disease_val["gene"], bundle["train_q_obs_gene"][extra_val_idx].astype(np.float32)]).astype(np.float32),
            "path": np.vstack([disease_val["path"], bundle["train_q_obs_path"][extra_val_idx].astype(np.float32)]).astype(np.float32),
            "tf": np.vstack([disease_val["tf"], bundle["train_q_obs_tf"][extra_val_idx].astype(np.float32)]).astype(np.float32),
        }
        extra_train_n = int(len(extra_train_idx))
        extra_val_n = int(len(extra_val_idx))
        print(f"Added optional Stage-I extra source GSE265753 observed states: train={extra_train_n} | val={extra_val_n}")
    itcm_train = {
        "gene": bundle["itcm_pair_gene"][it_train_idx].astype(np.float32),
        "path": bundle["itcm_pair_path"][it_train_idx].astype(np.float32),
        "tf": bundle["itcm_pair_tf"][it_train_idx].astype(np.float32),
    }
    itcm_val = {
        "gene": bundle["itcm_pair_gene"][it_val_idx].astype(np.float32),
        "path": bundle["itcm_pair_path"][it_val_idx].astype(np.float32),
        "tf": bundle["itcm_pair_tf"][it_val_idx].astype(np.float32),
    }

    aux_train = {
        "pair_gene": bundle["pretrain_q_pre_gene"][train_idx].astype(np.float32),
        "pair_path": bundle["pretrain_q_pre_path"][train_idx].astype(np.float32),
        "pair_tf": bundle["pretrain_q_pre_tf"][train_idx].astype(np.float32),
        "ideal_gene": bundle["pretrain_q_ideal_gene"][train_idx].astype(np.float32),
        "ideal_path": bundle["pretrain_q_ideal_path"][train_idx].astype(np.float32),
        "ideal_tf": bundle["pretrain_q_ideal_tf"][train_idx].astype(np.float32),
    }
    aux_val = {
        "pair_gene": bundle["pretrain_q_pre_gene"][val_idx].astype(np.float32),
        "pair_path": bundle["pretrain_q_pre_path"][val_idx].astype(np.float32),
        "pair_tf": bundle["pretrain_q_pre_tf"][val_idx].astype(np.float32),
        "ideal_gene": bundle["pretrain_q_ideal_gene"][val_idx].astype(np.float32),
        "ideal_path": bundle["pretrain_q_ideal_path"][val_idx].astype(np.float32),
        "ideal_tf": bundle["pretrain_q_ideal_tf"][val_idx].astype(np.float32),
    }

    disease_batch = max(1, int(round(args.batch_size * args.batch_mix_disease)))
    itcm_batch = max(1, args.batch_size - disease_batch)
    if disease_batch + itcm_batch != args.batch_size:
        itcm_batch = max(1, args.batch_size - disease_batch)

    model = Stage1StateModel(
        gene_dim=disease_train["gene"].shape[1],
        path_dim=disease_train["path"].shape[1],
        tf_dim=disease_train["tf"].shape[1],
        token_dim=args.token_dim,
        gene_chunk_size=args.gene_chunk_size,
        path_chunk_size=args.path_chunk_size,
        tf_chunk_size=args.tf_chunk_size,
        view_depth=args.view_depth,
        fusion_depth=args.fusion_depth,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    best_score = -1e18
    best_state = None
    best_metrics = None
    bad = 0
    hist = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = _sample_mixed_batches(disease_train, itcm_train, disease_batch, itcm_batch, args.seed + epoch)
        tr_total = tr_recon = tr_align = tr_contrast = tr_ideal_pair = 0.0
        n_steps = 0
        for step, (g_np, p_np, t_np) in enumerate(batches):
            xg = torch.tensor(g_np, dtype=torch.float32, device=device)
            xp = torch.tensor(p_np, dtype=torch.float32, device=device)
            xt = torch.tensor(t_np, dtype=torch.float32, device=device)
            out1 = model(mask_noise(xg, args.mask_prob), mask_noise(xp, args.mask_prob), mask_noise(xt, args.mask_prob))
            out2 = model(mask_noise(xg, args.mask_prob), mask_noise(xp, args.mask_prob), mask_noise(xt, args.mask_prob))
            loss_rec, _ = reconstruction_loss(out1["rg"], out1["rp"], out1["rt"], xg, xp, xt)
            loss_aln = alignment_loss(out1["z_gene"], out1["z_path"], out1["z_tf"])
            loss_ctr = contrastive_loss(out1["z_proj"], out2["z_proj"])

            aux_batch_size = min(max(1, args.batch_size // 2), aux_train["pair_gene"].shape[0])
            aux_idx = np.random.default_rng(args.seed + epoch * 1000 + step).choice(aux_train["pair_gene"].shape[0], size=aux_batch_size, replace=False)
            dg = torch.tensor(aux_train["pair_gene"][aux_idx], dtype=torch.float32, device=device)
            dp = torch.tensor(aux_train["pair_path"][aux_idx], dtype=torch.float32, device=device)
            dt = torch.tensor(aux_train["pair_tf"][aux_idx], dtype=torch.float32, device=device)
            ig = torch.tensor(aux_train["ideal_gene"][aux_idx], dtype=torch.float32, device=device)
            ip = torch.tensor(aux_train["ideal_path"][aux_idx], dtype=torch.float32, device=device)
            it = torch.tensor(aux_train["ideal_tf"][aux_idx], dtype=torch.float32, device=device)
            disease_state = model.encode(dg, dp, dt)
            ideal_state = model.encode(ig, ip, it)
            pred_shared = model.predict_ideal_shared(disease_state["z_shared"])
            loss_ideal_pair = 1 - F.cosine_similarity(pred_shared, ideal_state["z_shared"], dim=1).mean()

            loss = (
                args.lambda_recon * loss_rec
                + args.lambda_align * loss_aln
                + args.lambda_contrast * loss_ctr
                + args.lambda_ideal_pair * loss_ideal_pair
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            tr_total += float(loss.item())
            tr_recon += float(loss_rec.item())
            tr_align += float(loss_aln.item())
            tr_contrast += float(loss_ctr.item())
            tr_ideal_pair += float(loss_ideal_pair.item())
            n_steps += 1

        tr_total /= max(n_steps, 1)
        tr_recon /= max(n_steps, 1)
        tr_align /= max(n_steps, 1)
        tr_contrast /= max(n_steps, 1)
        tr_ideal_pair /= max(n_steps, 1)

        val_arrays = {**{k: np.vstack([disease_val[k], itcm_val[k]]).astype(np.float32) for k in ["gene", "path", "tf"]}, **aux_val}
        val = evaluate_model(model, val_arrays, device, args)
        row = {
            "epoch": epoch,
            "train_total": tr_total,
            "train_recon": tr_recon,
            "train_align": tr_align,
            "train_contrast": tr_contrast,
            "train_ideal_pair": tr_ideal_pair,
            **val,
        }
        hist.append(row)
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch:03d} train_total={tr_total:.4f} train_recon={tr_recon:.4f} "
                f"train_align={tr_align:.4f} train_contrast={tr_contrast:.4f} "
                f"train_ideal_pair={tr_ideal_pair:.4f} val_score={val['val_score']:.4f}"
            )
        if val["val_score"] > best_score + 1e-6:
            best_score = val["val_score"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = dict(val)
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("No best state captured during Stage-I training.")
    model.load_state_dict(best_state)
    hist_df = pd.DataFrame(hist)
    hist_df.to_csv(out_dir / "stage1_history.csv", index=False)

    export_meta = pd.concat(
        [
            meta_pre.assign(source="gse158055_disease"),
            meta_train.assign(source="gse265753_obs") if args.stage1_extra_source == "gse265753_obs" else pd.DataFrame(),
            pd.DataFrame({"patient_id": ["ITCM"] * bundle["itcm_pair_gene"].shape[0], "cell_type": ["ITCM"] * bundle["itcm_pair_gene"].shape[0], "stage5": ["ITCM_pair"] * bundle["itcm_pair_gene"].shape[0], "source": ["itcm_pair"] * bundle["itcm_pair_gene"].shape[0]}),
        ],
        ignore_index=True,
    )
    export_gene_parts = [bundle["pretrain_q_pre_gene"]]
    export_path_parts = [bundle["pretrain_q_pre_path"]]
    export_tf_parts = [bundle["pretrain_q_pre_tf"]]
    if args.stage1_extra_source == "gse265753_obs":
        export_gene_parts.append(bundle["train_q_obs_gene"])
        export_path_parts.append(bundle["train_q_obs_path"])
        export_tf_parts.append(bundle["train_q_obs_tf"])
    export_gene_parts.append(bundle["itcm_pair_gene"])
    export_path_parts.append(bundle["itcm_pair_path"])
    export_tf_parts.append(bundle["itcm_pair_tf"])
    export_arrays = {
        "gene": np.vstack(export_gene_parts).astype(np.float32),
        "path": np.vstack(export_path_parts).astype(np.float32),
        "tf": np.vstack(export_tf_parts).astype(np.float32),
    }
    export = export_latent(model, export_arrays, device)
    np.savez_compressed(out_dir / "stage1_latent_exports.npz", **export)

    ckpt = {
        "model_state_dict": model.state_dict(),
        "config": {**vars(args), **get_arch_config_from_args(args)},
        "gene_dim": int(disease_train["gene"].shape[1]),
        "path_dim": int(disease_train["path"].shape[1]),
        "tf_dim": int(disease_train["tf"].shape[1]),
        "best_metrics": best_metrics,
        "model_name": "Stage1StateModel",
    }
    torch.save(ckpt, out_dir / "stage1_pretrain_best.pt")
    summary = {
        "n_pretrain_states_primary_pool": int(disease_train["gene"].shape[0] + itcm_train["gene"].shape[0]),
        "n_disease_states_total": int(bundle["pretrain_q_pre_gene"].shape[0]),
        "n_itcm_pair_total": int(bundle["itcm_pair_gene"].shape[0]),
        "n_optional_gse265753_obs_train": int(extra_train_n),
        "n_optional_gse265753_obs_val": int(extra_val_n),
        "n_train_patients": int(meta_pre.iloc[train_idx]["patient_id"].nunique()),
        "n_val_patients": int(meta_pre.iloc[val_idx]["patient_id"].nunique()),
        "primary_sources": ["GSE158055_disease", "ITCM_pair"] + (["GSE265753_observed"] if args.stage1_extra_source == "gse265753_obs" else []),
        "auxiliary_source": "GSE158055_ideal_paired",
        "batch_mix_ratio": {"disease": float(args.batch_mix_disease), "itcm_pair": float(args.batch_mix_itcm)},
        "best_metrics": best_metrics,
        "inherited_settings": {
            "seed": args.seed,
            "val_frac": args.val_frac,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "wd": args.wd,
            "dropout": args.dropout,
            "mask_prob": args.mask_prob,
            "lambda_recon": args.lambda_recon,
            "lambda_align": args.lambda_align,
            "patience": args.patience,
        },
        "model_settings": {
            "lambda_contrast": args.lambda_contrast,
            "lambda_ideal_pair": args.lambda_ideal_pair,
            "token_dim": args.token_dim,
            "gene_chunk_size": args.gene_chunk_size,
            "path_chunk_size": args.path_chunk_size,
            "tf_chunk_size": args.tf_chunk_size,
            "view_depth": args.view_depth,
            "fusion_depth": args.fusion_depth,
            "stage1_extra_source": args.stage1_extra_source,
        },
    }
    with open(out_dir / "stage1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Done.")
    print(f"Saved Stage-I outputs to: {out_dir}")


if __name__ == "__main__":
    main()
