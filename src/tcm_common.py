from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def robust_z(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + eps)


def softmax_np(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / max(temp, 1e-8)
    z = z - z.max()
    ez = np.exp(z)
    return ez / (ez.sum() + 1e-12)


def cosine_many_to_one(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    mat_n = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    vec_n = vec / (np.linalg.norm(vec) + 1e-8)
    return np.dot(mat_n, vec_n)


def cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = pd.Series(x).rank(method="average").values
    ry = pd.Series(y).rank(method="average").values
    rx = (rx - rx.mean()) / (rx.std() + 1e-8)
    ry = (ry - ry.mean()) / (ry.std() + 1e-8)
    return float(np.mean(rx * ry))


def shifted_ndcg_at_k(scores: np.ndarray, relevance: np.ndarray, k: int) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    rel = np.asarray(relevance, dtype=np.float64)
    if rel.size == 0 or np.allclose(rel, rel[0]):
        return 0.0
    rel_shift = rel - rel.min()
    if rel_shift.max() > 1e-12:
        rel_shift = rel_shift / rel_shift.max()
    order = np.argsort(-scores)[:k]
    rel_sorted = rel_shift[order]
    discounts = 1.0 / np.log2(np.arange(2, len(rel_sorted) + 2))
    dcg = np.sum((2.0 ** rel_sorted - 1.0) * discounts)
    ideal = np.argsort(-rel_shift)[:k]
    rel_ideal = rel_shift[ideal]
    idcg = np.sum((2.0 ** rel_ideal - 1.0) * discounts[: len(rel_ideal)])
    if idcg <= 1e-12:
        return 0.0
    return float(dcg / idcg)


def normalize_nonnegative_weights(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, 0.0, None)
    s = x.sum()
    if s <= 1e-12:
        return np.ones(len(x), dtype=np.float64) / max(len(x), 1)
    return x / s


def canonical_method_name(name: str) -> str:
    alias = {"ours": "ours_scratch", "stage1_init": "ours_pretrained"}
    return alias.get(str(name), str(name))


def stable_name_seed(name: str) -> int:
    s = str(name)
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(s)) % 10000)


def grouped_patient_split(meta: pd.DataFrame, val_frac: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    patients = sorted(meta["patient_id"].astype(str).unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(patients)
    n_val = max(1, int(round(len(patients) * val_frac)))
    val_patients = set(patients[:n_val])
    is_val = meta["patient_id"].astype(str).isin(val_patients).values
    return np.where(~is_val)[0], np.where(is_val)[0]


def make_outer_folds(query_meta: pd.DataFrame, seed: int = 42) -> tuple[list[tuple[list[int], list[int]]], str]:
    pids = query_meta["patient_id"].astype(str).values
    uniq = sorted(pd.unique(pids).tolist())
    rng = random.Random(seed)
    if len(uniq) >= 8:
        rng.shuffle(uniq)
        n_splits = 4
        fold_pids = [uniq[i::n_splits] for i in range(n_splits)]
        folds = []
        for vp in fold_pids:
            val_set = set(vp)
            val_idx = query_meta.index[query_meta["patient_id"].astype(str).isin(val_set)].tolist()
            train_idx = query_meta.index[~query_meta["patient_id"].astype(str).isin(val_set)].tolist()
            if len(train_idx) and len(val_idx):
                folds.append((train_idx, val_idx))
        return folds, "group_kfold"
    folds = []
    for p in uniq:
        val_idx = query_meta.index[query_meta["patient_id"].astype(str) == p].tolist()
        train_idx = query_meta.index[query_meta["patient_id"].astype(str) != p].tolist()
        if len(train_idx) and len(val_idx):
            folds.append((train_idx, val_idx))
    return folds, "leave_one_patient_out"


def make_inner_split(query_meta: pd.DataFrame, train_idx: list[int], seed: int = 42) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    sub = query_meta.iloc[train_idx].copy().reset_index(drop=False)
    uniq = sorted(pd.unique(sub["patient_id"].astype(str)).tolist())
    rng.shuffle(uniq)
    n_val_p = max(3, int(round(0.25 * len(uniq)))) if len(uniq) >= 6 else max(1, int(round(0.25 * len(uniq))))
    val_p = set(uniq[:n_val_p])
    inner_val = sub.loc[sub["patient_id"].astype(str).isin(val_p), "index"].tolist()
    inner_train = sub.loc[~sub["patient_id"].astype(str).isin(val_p), "index"].tolist()
    return inner_train, inner_val


def build_relevance(
    q_gene: np.ndarray,
    q_path: np.ndarray,
    q_tf: np.ndarray,
    cand_gene: np.ndarray,
    cand_path: np.ndarray,
    cand_tf: np.ndarray,
    reverse: bool,
    w_gene: float = 0.2,
    w_path: float = 0.4,
    w_tf: float = 0.4,
) -> np.ndarray:
    qg = -q_gene if reverse else q_gene
    qp = -q_path if reverse else q_path
    qt = -q_tf if reverse else q_tf
    s_gene = robust_z(cosine_many_to_one(cand_gene, qg))
    s_path = robust_z(cosine_many_to_one(cand_path, qp))
    s_tf = robust_z(cosine_many_to_one(cand_tf, qt))
    return (w_gene * s_gene + w_path * s_path + w_tf * s_tf).astype(np.float32)


def precompute_targets(bundle: dict, train_meta: pd.DataFrame, w_gene=0.2, w_path=0.4, w_tf=0.4, target_temp: float = 0.7) -> dict:
    n_q = bundle["train_q_pre_gene"].shape[0]
    n_c = bundle["itcm_ing_gene"].shape[0]
    rel_obs = np.zeros((n_q, n_c), dtype=np.float32)
    rel_ideal = np.zeros((n_q, n_c), dtype=np.float32)
    soft_obs = np.zeros((n_q, n_c), dtype=np.float32)
    ideal_w = np.zeros(n_q, dtype=np.float32)
    for i in range(n_q):
        rel_obs[i] = build_relevance(
            bundle["train_q_obs_gene"][i],
            bundle["train_q_obs_path"][i],
            bundle["train_q_obs_tf"][i],
            bundle["itcm_ing_gene"],
            bundle["itcm_ing_path"],
            bundle["itcm_ing_tf"],
            False,
            w_gene,
            w_path,
            w_tf,
        )
        rel_ideal[i] = build_relevance(
            bundle["train_q_ideal_gene"][i],
            bundle["train_q_ideal_path"][i],
            bundle["train_q_ideal_tf"][i],
            bundle["itcm_ing_gene"],
            bundle["itcm_ing_path"],
            bundle["itcm_ing_tf"],
            False,
            w_gene,
            w_path,
            w_tf,
        )
        soft_obs[i] = softmax_np(rel_obs[i], temp=target_temp)
        cos = float(train_meta.loc[i, "obs_ideal_cosine"]) if "obs_ideal_cosine" in train_meta.columns else np.nan
        ideal_w[i] = 0.0 if np.isnan(cos) else max(0.0, min(1.0, cos))
    return {"rel_obs": rel_obs, "rel_ideal": rel_ideal, "soft_obs": soft_obs, "ideal_w": ideal_w}


def precompute_external_targets(train_bundle: dict, ext_bundle: dict, w_gene=0.2, w_path=0.4, w_tf=0.4) -> dict:
    n_q = ext_bundle["ext_q_pre_gene"].shape[0]
    n_c = train_bundle["itcm_ing_gene"].shape[0]
    rel_obs = np.zeros((n_q, n_c), dtype=np.float32)
    rel_ideal = np.zeros((n_q, n_c), dtype=np.float32)
    for i in range(n_q):
        rel_obs[i] = build_relevance(
            ext_bundle["ext_q_obs_gene"][i],
            ext_bundle["ext_q_obs_path"][i],
            ext_bundle["ext_q_obs_tf"][i],
            train_bundle["itcm_ing_gene"],
            train_bundle["itcm_ing_path"],
            train_bundle["itcm_ing_tf"],
            False,
            w_gene,
            w_path,
            w_tf,
        )
        rel_ideal[i] = build_relevance(
            ext_bundle["ext_q_ideal_gene"][i],
            ext_bundle["ext_q_ideal_path"][i],
            ext_bundle["ext_q_ideal_tf"][i],
            train_bundle["itcm_ing_gene"],
            train_bundle["itcm_ing_path"],
            train_bundle["itcm_ing_tf"],
            False,
            w_gene,
            w_path,
            w_tf,
        )
    return {"rel_obs": rel_obs, "rel_ideal": rel_ideal}


def aggregate_metrics_from_arrays(
    q_sub: pd.DataFrame,
    score_mat: np.ndarray,
    rel_obs_mat: np.ndarray,
    rel_ideal_mat: np.ndarray,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    q_sub = q_sub.copy().reset_index(drop=True)
    rows_q = []
    for i in range(len(q_sub)):
        scores = score_mat[i]
        rel_obs = rel_obs_mat[i]
        rel_ideal = rel_ideal_mat[i]
        rows_q.append(
            {
                "query_id": int(q_sub.loc[i, "bundle_idx"]),
                "patient_id": str(q_sub.loc[i, "patient_id"]),
                "cell_type": str(q_sub.loc[i, "cell_type"]),
                "query_shifted_ndcg_obs_10": shifted_ndcg_at_k(scores, rel_obs, 10),
                "query_shifted_ndcg_obs_20": shifted_ndcg_at_k(scores, rel_obs, 20),
                "query_top10_obs_alignment": float(np.mean(rel_obs[np.argsort(-scores)[:10]])),
                "query_spearman_obs": spearman_np(scores, rel_obs),
                "query_shifted_ndcg_ideal_10": shifted_ndcg_at_k(scores, rel_ideal, 10),
            }
        )
    q_df = pd.DataFrame(rows_q)

    rows_p = []
    for pid, sub in q_df.groupby("patient_id", observed=True):
        w = normalize_nonnegative_weights(np.ones(len(sub), dtype=np.float64))
        rows_p.append(
            {
                "patient_id": str(pid),
                "patient_n_queries": int(len(sub)),
                "patient_weight_mode": "equal",
                "patient_shifted_ndcg_obs_10": float(np.sum(w * sub["query_shifted_ndcg_obs_10"].values)),
                "patient_shifted_ndcg_obs_20": float(np.sum(w * sub["query_shifted_ndcg_obs_20"].values)),
                "patient_top10_obs_alignment": float(np.sum(w * sub["query_top10_obs_alignment"].values)),
                "patient_spearman_obs": float(np.sum(w * sub["query_spearman_obs"].values)),
                "patient_shifted_ndcg_ideal_10": float(np.sum(w * sub["query_shifted_ndcg_ideal_10"].values)),
            }
        )
    p_df = pd.DataFrame(rows_p)

    out = {
        "query_shifted_ndcg_obs_10": float(q_df["query_shifted_ndcg_obs_10"].mean()),
        "query_shifted_ndcg_obs_20": float(q_df["query_shifted_ndcg_obs_20"].mean()),
        "query_top10_obs_alignment": float(q_df["query_top10_obs_alignment"].mean()),
        "query_spearman_obs": float(q_df["query_spearman_obs"].mean()),
        "patient_shifted_ndcg_obs_10": float(p_df["patient_shifted_ndcg_obs_10"].mean()),
        "patient_shifted_ndcg_obs_20": float(p_df["patient_shifted_ndcg_obs_20"].mean()),
        "patient_top10_obs_alignment": float(p_df["patient_top10_obs_alignment"].mean()),
        "patient_spearman_obs": float(p_df["patient_spearman_obs"].mean()),
        "patient_shifted_ndcg_ideal_10": float(p_df["patient_shifted_ndcg_ideal_10"].mean()),
    }
    return out, q_df, p_df


def evaluate_ranking(query_meta: pd.DataFrame, q_idx: List[int], score_fn: Callable[[int], np.ndarray], targets: dict):
    q_sub = query_meta.iloc[q_idx].copy().reset_index(drop=True)
    score_rows = []
    rel_obs_rows = []
    rel_ideal_rows = []
    for i in range(len(q_sub)):
        qi = int(q_sub.loc[i, "bundle_idx"])
        score_rows.append(score_fn(qi).astype(np.float32))
        rel_obs_rows.append(targets["rel_obs"][qi].astype(np.float32))
        rel_ideal_rows.append(targets["rel_ideal"][qi].astype(np.float32))
    score_mat = np.vstack(score_rows).astype(np.float32)
    rel_obs_mat = np.vstack(rel_obs_rows).astype(np.float32)
    rel_ideal_mat = np.vstack(rel_ideal_rows).astype(np.float32)
    metrics, q_df, p_df = aggregate_metrics_from_arrays(q_sub, score_mat, rel_obs_mat, rel_ideal_mat)
    return metrics, q_df, p_df, score_mat, rel_obs_mat, rel_ideal_mat


def evaluate_external(ext_meta: pd.DataFrame, ext_targets: dict, score_fn: Callable[[int], np.ndarray]):
    score_rows = []
    for i in range(len(ext_meta)):
        score_rows.append(score_fn(i).astype(np.float32))
    score_mat = np.vstack(score_rows).astype(np.float32)
    metrics, q_df, p_df = aggregate_metrics_from_arrays(ext_meta, score_mat, ext_targets["rel_obs"], ext_targets["rel_ideal"])
    return metrics, q_df, p_df, score_mat


def bootstrap_block_ci(q_df: pd.DataFrame, p_df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    metrics = [
        "query_shifted_ndcg_obs_10",
        "query_shifted_ndcg_obs_20",
        "patient_shifted_ndcg_obs_10",
        "patient_shifted_ndcg_obs_20",
        "patient_top10_obs_alignment",
    ]
    rng = np.random.default_rng(seed)
    uniq_p = sorted(p_df["patient_id"].astype(str).unique().tolist())
    q_map = {pid: np.where(q_df["patient_id"].astype(str).values == pid)[0] for pid in uniq_p}
    p_map = {pid: np.where(p_df["patient_id"].astype(str).values == pid)[0] for pid in uniq_p}
    boots = {m: [] for m in metrics}
    for _ in range(n_boot):
        sampled = rng.choice(uniq_p, size=len(uniq_p), replace=True)
        q_idx = np.concatenate([q_map[pid] for pid in sampled])
        p_idx = np.concatenate([p_map[pid] for pid in sampled])
        q_bs = q_df.iloc[q_idx]
        p_bs = p_df.iloc[p_idx]
        for m in metrics:
            boots[m].append(float(q_bs[m].mean()) if m.startswith("query_") else float(p_bs[m].mean()))
    out = {}
    for m, vals in boots.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[f"{m}_ci_low"] = float(np.quantile(arr, 0.025))
        out[f"{m}_ci_high"] = float(np.quantile(arr, 0.975))
        out[f"{m}_boot_mean"] = float(np.mean(arr))
    return out


def permutation_test_drug_labels(q_sub: pd.DataFrame, score_mat: np.ndarray, rel_obs_mat: np.ndarray, rel_ideal_mat: np.ndarray, n_perm: int = 200, seed: int = 42) -> Dict[str, float]:
    obs_metrics, _, _ = aggregate_metrics_from_arrays(q_sub, score_mat, rel_obs_mat, rel_ideal_mat)
    metric_names = ["patient_shifted_ndcg_obs_10", "patient_top10_obs_alignment"]
    null = {m: [] for m in metric_names}
    rng = np.random.default_rng(seed)
    n_c = rel_obs_mat.shape[1]
    for _ in range(n_perm):
        perm = rng.permutation(n_c)
        perm_metrics, _, _ = aggregate_metrics_from_arrays(q_sub, score_mat, rel_obs_mat[:, perm], rel_ideal_mat[:, perm])
        for m in metric_names:
            null[m].append(float(perm_metrics[m]))
    out = {}
    for m in metric_names:
        arr = np.asarray(null[m], dtype=np.float64)
        obs = float(obs_metrics[m])
        out[f"{m}_perm_mean"] = float(np.mean(arr))
        out[f"{m}_perm_std"] = float(np.std(arr))
        out[f"{m}_perm_pvalue_ge"] = float((1.0 + np.sum(arr >= obs)) / (len(arr) + 1.0))
    return out


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_metric_catalog(path: str | Path) -> None:
    rows = [
        {"metric_group": "primary_obs", "metric_name": "query_shifted_ndcg_obs_10"},
        {"metric_group": "primary_obs", "metric_name": "query_shifted_ndcg_obs_20"},
        {"metric_group": "primary_obs", "metric_name": "query_top10_obs_alignment"},
        {"metric_group": "primary_obs", "metric_name": "query_spearman_obs"},
        {"metric_group": "primary_obs", "metric_name": "patient_shifted_ndcg_obs_10"},
        {"metric_group": "primary_obs", "metric_name": "patient_shifted_ndcg_obs_20"},
        {"metric_group": "primary_obs", "metric_name": "patient_top10_obs_alignment"},
        {"metric_group": "primary_obs", "metric_name": "patient_spearman_obs"},
        {"metric_group": "secondary_ideal", "metric_name": "patient_shifted_ndcg_ideal_10"},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
