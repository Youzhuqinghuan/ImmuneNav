from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


ARCH_DEFAULTS = {
    "token_dim": 128,
    "gene_chunk_size": 32,
    "path_chunk_size": 8,
    "tf_chunk_size": 8,
    "view_depth": 2,
    "fusion_depth": 2,
    "dropout": 0.1,
}


def add_arch_args(ap) -> None:
    ap.add_argument("--token-dim", type=int, default=ARCH_DEFAULTS["token_dim"])
    ap.add_argument("--gene-chunk-size", type=int, default=ARCH_DEFAULTS["gene_chunk_size"])
    ap.add_argument("--path-chunk-size", type=int, default=ARCH_DEFAULTS["path_chunk_size"])
    ap.add_argument("--tf-chunk-size", type=int, default=ARCH_DEFAULTS["tf_chunk_size"])
    ap.add_argument("--view-depth", type=int, default=ARCH_DEFAULTS["view_depth"])
    ap.add_argument("--fusion-depth", type=int, default=ARCH_DEFAULTS["fusion_depth"])
    ap.add_argument("--dropout", type=float, default=ARCH_DEFAULTS["dropout"])


def get_arch_config_from_args(args) -> dict:
    return {k: getattr(args, k) for k in ARCH_DEFAULTS}


def get_arch_config_from_ckpt(ckpt: dict) -> dict:
    cfg = ckpt.get("config", {})
    return {k: cfg.get(k, v) for k, v in ARCH_DEFAULTS.items()}


def assert_stage1_arch_match(stage1_ckpt_path: str, arch_cfg: dict) -> None:
    ckpt = torch.load(stage1_ckpt_path, map_location="cpu")
    ckpt_cfg = get_arch_config_from_ckpt(ckpt)
    mismatches = {}
    for key, value in arch_cfg.items():
        if ckpt_cfg.get(key) != value:
            mismatches[key] = {"stage1": ckpt_cfg.get(key), "stage2": value}
    if mismatches:
        raise ValueError(
            "Stage-I and Stage-II architecture configs do not match. "
            f"Rerun Stage-I with the same architecture settings. mismatches={mismatches}"
        )


def _pad_to_chunk(x: torch.Tensor, chunk_size: int) -> torch.Tensor:
    bsz, dim = x.shape
    rem = dim % chunk_size
    if rem == 0:
        return x
    pad = chunk_size - rem
    return F.pad(x, (0, pad))


class VectorChunkTokenizer(nn.Module):
    def __init__(self, input_dim: int, token_dim: int, chunk_size: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.chunk_size = int(chunk_size)
        self.n_chunks = int((self.input_dim + self.chunk_size - 1) // self.chunk_size)
        self.proj = nn.Sequential(
            nn.Linear(self.chunk_size, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _pad_to_chunk(x, self.chunk_size)
        bsz = x.shape[0]
        x = x.view(bsz, self.n_chunks, self.chunk_size)
        return self.proj(x)


class ViewTokenEncoder(nn.Module):
    def __init__(self, input_dim: int, token_dim: int, chunk_size: int, depth: int, dropout: float):
        super().__init__()
        self.tokenizer = VectorChunkTokenizer(input_dim, token_dim, chunk_size)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=max(1, min(4, token_dim // 16)),
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.attn_pool = nn.Linear(token_dim, 1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.encoder(self.tokenizer(x))
        weights = torch.softmax(self.attn_pool(tokens).squeeze(-1), dim=1)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return self.out_proj(pooled), tokens


class CrossViewFusion(nn.Module):
    def __init__(self, token_dim: int, depth: int, dropout: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=max(1, min(4, token_dim // 16)),
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.pool = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim))

    def forward(self, gene_latent: torch.Tensor, path_latent: torch.Tensor, tf_latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.stack([gene_latent, path_latent, tf_latent], dim=1)
        fused = self.encoder(tokens)
        shared = self.pool(fused.mean(dim=1))
        return shared, fused


class Stage1Backbone(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        path_dim: int,
        tf_dim: int,
        token_dim: int = 128,
        gene_chunk_size: int = 32,
        path_chunk_size: int = 8,
        tf_chunk_size: int = 8,
        view_depth: int = 2,
        fusion_depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gene_encoder = ViewTokenEncoder(gene_dim, token_dim, gene_chunk_size, view_depth, dropout)
        self.path_encoder = ViewTokenEncoder(path_dim, token_dim, path_chunk_size, view_depth, dropout)
        self.tf_encoder = ViewTokenEncoder(tf_dim, token_dim, tf_chunk_size, view_depth, dropout)
        self.fusion = CrossViewFusion(token_dim, fusion_depth, dropout)

    def encode(self, xg: torch.Tensor, xp: torch.Tensor, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        zg, tg = self.gene_encoder(xg)
        zp, tp = self.path_encoder(xp)
        zt, tt = self.tf_encoder(xt)
        z_shared, fused_tokens = self.fusion(zg, zp, zt)
        tokens = torch.stack([z_shared, zg, zp, zt], dim=1)
        return {
            "z_shared": z_shared,
            "z_gene": zg,
            "z_path": zp,
            "z_tf": zt,
            "view_tokens": tokens,
            "gene_tokens": tg,
            "path_tokens": tp,
            "tf_tokens": tt,
            "fused_tokens": fused_tokens,
        }


class Stage1StateModel(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        path_dim: int,
        tf_dim: int,
        token_dim: int = 128,
        gene_chunk_size: int = 32,
        path_chunk_size: int = 8,
        tf_chunk_size: int = 8,
        view_depth: int = 2,
        fusion_depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = Stage1Backbone(
            gene_dim=gene_dim,
            path_dim=path_dim,
            tf_dim=tf_dim,
            token_dim=token_dim,
            gene_chunk_size=gene_chunk_size,
            path_chunk_size=path_chunk_size,
            tf_chunk_size=tf_chunk_size,
            view_depth=view_depth,
            fusion_depth=fusion_depth,
            dropout=dropout,
        )
        self.gene_dec = nn.Sequential(nn.Linear(token_dim, 512), nn.GELU(), nn.Linear(512, gene_dim))
        self.path_dec = nn.Sequential(nn.Linear(token_dim, 128), nn.GELU(), nn.Linear(128, path_dim))
        self.tf_dec = nn.Sequential(nn.Linear(token_dim, 128), nn.GELU(), nn.Linear(128, tf_dim))
        self.contrast_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.ideal_pair_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )

    def encode(self, xg: torch.Tensor, xp: torch.Tensor, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.backbone.encode(xg, xp, xt)

    def decode(self, z_shared: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.gene_dec(z_shared), self.path_dec(z_shared), self.tf_dec(z_shared)

    def predict_ideal_shared(self, z_shared: torch.Tensor) -> torch.Tensor:
        return self.ideal_pair_head(z_shared)

    def forward(self, xg: torch.Tensor, xp: torch.Tensor, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.encode(xg, xp, xt)
        rg, rp, rt = self.decode(out["z_shared"])
        out["rg"] = rg
        out["rp"] = rp
        out["rt"] = rt
        out["z_proj"] = self.contrast_proj(out["z_shared"])
        return out


class ResidualRecoveryGenerator(nn.Module):
    def __init__(self, latent_dim: int, n_cell_types: int, dropout: float = 0.1):
        super().__init__()
        self.cell_embed = nn.Embedding(max(1, n_cell_types), latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.view_net = nn.Sequential(
            nn.Linear(latent_dim * 4, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim * 3),
        )

    def forward(self, state: Dict[str, torch.Tensor], cell_type_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = state["z_shared"]
        cell = self.cell_embed(cell_type_idx)
        delta_shared = self.net(torch.cat([z, cell], dim=-1))
        stacked = torch.cat([state["z_gene"], state["z_path"], state["z_tf"], z], dim=-1)
        delta_views = self.view_net(stacked)
        dg, dp, dt = torch.chunk(delta_views, chunks=3, dim=-1)
        z_shared = z + delta_shared
        z_gene = state["z_gene"] + dg
        z_path = state["z_path"] + dp
        z_tf = state["z_tf"] + dt
        return {
            "z_shared": z_shared,
            "z_gene": z_gene,
            "z_path": z_path,
            "z_tf": z_tf,
            "view_tokens": torch.stack([z_shared, z_gene, z_path, z_tf], dim=1),
        }


class CrossAttentionMatcher(nn.Module):
    def __init__(self, latent_dim: int, dropout: float = 0.1):
        super().__init__()
        self.q_to_d = nn.MultiheadAttention(latent_dim, num_heads=max(1, min(4, latent_dim // 16)), dropout=dropout, batch_first=True)
        self.d_to_q = nn.MultiheadAttention(latent_dim, num_heads=max(1, min(4, latent_dim // 16)), dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 4, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, query_tokens: torch.Tensor, drug_tokens: torch.Tensor) -> torch.Tensor:
        q2d, _ = self.q_to_d(query_tokens, drug_tokens, drug_tokens, need_weights=False)
        d2q, _ = self.d_to_q(drug_tokens, query_tokens, query_tokens, need_weights=False)
        q_pool = q2d.mean(dim=1)
        d_pool = d2q.mean(dim=1)
        feat = torch.cat([q_pool, d_pool, q_pool * d_pool, torch.abs(q_pool - d_pool)], dim=-1)
        fine = self.mlp(feat).squeeze(-1)
        coarse = F.cosine_similarity(query_tokens[:, 0, :], drug_tokens[:, 0, :], dim=-1)
        return fine + self.alpha * coarse


@dataclass
class MatcherOutputs:
    scores: torch.Tensor


class TherapeuticMatcher(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        path_dim: int,
        tf_dim: int,
        n_cell_types: int,
        token_dim: int = 128,
        gene_chunk_size: int = 32,
        path_chunk_size: int = 8,
        tf_chunk_size: int = 8,
        view_depth: int = 2,
        fusion_depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = Stage1Backbone(
            gene_dim=gene_dim,
            path_dim=path_dim,
            tf_dim=tf_dim,
            token_dim=token_dim,
            gene_chunk_size=gene_chunk_size,
            path_chunk_size=path_chunk_size,
            tf_chunk_size=tf_chunk_size,
            view_depth=view_depth,
            fusion_depth=fusion_depth,
            dropout=dropout,
        )
        self.generator = ResidualRecoveryGenerator(token_dim, n_cell_types=n_cell_types, dropout=dropout)
        self.matcher = CrossAttentionMatcher(token_dim, dropout=dropout)

    def encode_state(self, g: torch.Tensor, p: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.backbone.encode(g, p, t)

    def predict_target(self, state: Dict[str, torch.Tensor], cell_type_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.generator(state, cell_type_idx)

    def encode_ingredient_bank_from_ingredients(self, ing_gene: torch.Tensor, ing_path: torch.Tensor, ing_tf: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.encode_state(ing_gene, ing_path, ing_tf)

    def score_all(self, target_state: Dict[str, torch.Tensor], ingredient_state: Dict[str, torch.Tensor]) -> MatcherOutputs:
        scores = []
        for i in range(target_state["view_tokens"].shape[0]):
            q_tokens = target_state["view_tokens"][i : i + 1].expand(ingredient_state["view_tokens"].shape[0], -1, -1)
            d_tokens = ingredient_state["view_tokens"]
            scores.append(self.matcher(q_tokens, d_tokens))
        return MatcherOutputs(scores=torch.stack(scores, dim=0))


def reconstruction_loss(rg: torch.Tensor, rp: torch.Tensor, rt: torch.Tensor, xg: torch.Tensor, xp: torch.Tensor, xt: torch.Tensor) -> tuple[torch.Tensor, Dict[str, float]]:
    lg = F.smooth_l1_loss(rg, xg)
    lp = F.smooth_l1_loss(rp, xp)
    lt = F.smooth_l1_loss(rt, xt)
    return (lg + lp + lt) / 3.0, {"gene": float(lg.item()), "path": float(lp.item()), "tf": float(lt.item())}


def alignment_loss(zg: torch.Tensor, zp: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    return (
        (1 - F.cosine_similarity(zg, zp, dim=1).mean())
        + (1 - F.cosine_similarity(zg, zt, dim=1).mean())
        + (1 - F.cosine_similarity(zp, zt, dim=1).mean())
    ) / 3.0


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = torch.matmul(z1, z2.T) / temp
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def load_stage1_backbone(model: TherapeuticMatcher, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    src = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    keep = {k[len("backbone.") :]: v for k, v in src.items() if k.startswith("backbone.")}
    missing, unexpected = model.backbone.load_state_dict(keep, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"stage1 load mismatch: missing={missing}, unexpected={unexpected}")


def copy_backbone_as_teacher(model: TherapeuticMatcher) -> Stage1Backbone:
    teacher = Stage1Backbone(
        gene_dim=model.backbone.gene_encoder.tokenizer.input_dim,
        path_dim=model.backbone.path_encoder.tokenizer.input_dim,
        tf_dim=model.backbone.tf_encoder.tokenizer.input_dim,
        token_dim=model.backbone.gene_encoder.out_proj[1].out_features,
        gene_chunk_size=model.backbone.gene_encoder.tokenizer.chunk_size,
        path_chunk_size=model.backbone.path_encoder.tokenizer.chunk_size,
        tf_chunk_size=model.backbone.tf_encoder.tokenizer.chunk_size,
        view_depth=len(model.backbone.gene_encoder.encoder.layers),
        fusion_depth=len(model.backbone.fusion.encoder.layers),
        dropout=model.backbone.gene_encoder.encoder.layers[0].dropout1.p if len(model.backbone.gene_encoder.encoder.layers) > 0 else 0.1,
    )
    teacher.load_state_dict(model.backbone.state_dict(), strict=True)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    return teacher
