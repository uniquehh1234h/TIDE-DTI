from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATASETS = ("BindingDB_AIBind", "BioSNAP", "BindingDB")
EVAL_RATIOS = (1, 2, 5, 10, 20, 50, 100)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def atomic_torch_save(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json_dump(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True)
    os.replace(temporary, path)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_strings(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def read_entity_file(path: Path) -> tuple[list[str], dict[str, str]]:
    ids: list[str] = []
    values: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            pieces = line.split(maxsplit=1)
            if len(pieces) != 2:
                raise ValueError(f"Invalid line {line_number} in {path}: {line!r}")
            entity_id, value = pieces
            if entity_id in values:
                raise ValueError(f"Duplicate entity ID {entity_id!r} in {path}")
            ids.append(entity_id)
            values[entity_id] = value
    if not ids:
        raise ValueError(f"No entities found in {path}")
    return ids, values


def read_pair_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = ["head", "tail", "label"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame[required].copy()
    frame["head"] = frame["head"].astype(str)
    frame["tail"] = frame["tail"].astype(str)
    frame["label"] = frame["label"].astype(int)
    invalid_labels = sorted(set(frame["label"]) - {0, 1})
    if invalid_labels:
        raise ValueError(f"{path} has non-binary labels: {invalid_labels}")
    duplicate_labels = frame.groupby(["head", "tail"])["label"].nunique()
    conflicts = duplicate_labels[duplicate_labels > 1]
    if not conflicts.empty:
        raise ValueError(f"{path} has conflicting labels for {len(conflicts)} pairs")
    return frame.drop_duplicates(["head", "tail"], keep="first").reset_index(drop=True)


def edge_tensor(pairs: Iterable[tuple[int, int]]) -> torch.Tensor:
    pair_list = list(pairs)
    if not pair_list:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pair_list, dtype=torch.long).t().contiguous()


def edge_set(edges: torch.Tensor) -> set[tuple[int, int]]:
    if edges.numel() == 0:
        return set()
    return set(map(tuple, edges.detach().cpu().long().t().tolist()))


def sample_unlabeled_pairs(
    drug_ids: Iterable[int],
    protein_ids: Iterable[int],
    forbidden: set[tuple[int, int]],
    count: int,
    seed: int,
    additionally_used: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    drugs = np.asarray(sorted(set(map(int, drug_ids))), dtype=np.int64)
    proteins = np.asarray(sorted(set(map(int, protein_ids))), dtype=np.int64)
    if count < 0:
        raise ValueError("Negative sample count cannot be negative")
    if count == 0:
        return []
    if drugs.size == 0 or proteins.size == 0:
        raise ValueError("Cannot sample pairs from an empty drug or protein set")

    used = set() if additionally_used is None else set(additionally_used)
    available = int(drugs.size * proteins.size)
    drug_domain = set(drugs.tolist())
    protein_domain = set(proteins.tolist())
    unavailable = sum(
        1
        for drug, protein in forbidden | used
        if drug in drug_domain and protein in protein_domain
    )
    if count > available - unavailable:
        raise ValueError(
            f"Need {count} unlabeled pairs, but only {available - unavailable} are available "
            f"for {drugs.size} drugs x {proteins.size} proteins"
        )

    rng = np.random.default_rng(seed)
    selected: set[tuple[int, int]] = set()
    batch_size = min(max(4096, count * 2), 1_000_000)
    attempts_without_progress = 0
    while len(selected) < count:
        needed = count - len(selected)
        draws = min(max(batch_size, needed * 2), 1_000_000)
        drug_draws = rng.choice(drugs, size=draws, replace=True)
        protein_draws = rng.choice(proteins, size=draws, replace=True)
        before = len(selected)
        for drug, protein in zip(drug_draws.tolist(), protein_draws.tolist()):
            pair = (int(drug), int(protein))
            if pair in forbidden or pair in used or pair in selected:
                continue
            selected.add(pair)
            if len(selected) == count:
                break
        attempts_without_progress = attempts_without_progress + 1 if len(selected) == before else 0
        if attempts_without_progress >= 20:
            raise RuntimeError("Negative rejection sampling stopped making progress")
    result = list(selected)
    rng.shuffle(result)
    return result


class FeatureStore:
    def __init__(self, bundle: dict) -> None:
        required = [
            "drug_ids",
            "protein_ids",
            "drug_global",
            "drug_local",
            "drug_padding_mask",
            "protein_global",
            "protein_local",
            "protein_padding_mask",
            "ecfp",
            "descriptors",
            "functional_group_ids",
            "metadata",
        ]
        missing = [key for key in required if key not in bundle]
        if missing:
            raise KeyError(f"V1 feature bundle is missing keys: {missing}")
        if bundle["metadata"].get("uses_dti_labels") is not False:
            raise ValueError("Feature metadata must explicitly state uses_dti_labels=False")

        self.drug_ids = [str(value) for value in bundle["drug_ids"]]
        self.protein_ids = [str(value) for value in bundle["protein_ids"]]
        self.drug_global = bundle["drug_global"].float().contiguous()
        self.drug_local = bundle["drug_local"].contiguous()
        self.drug_mask = bundle["drug_padding_mask"].bool().contiguous()
        self.protein_global = bundle["protein_global"].float().contiguous()
        self.protein_local = bundle["protein_local"].contiguous()
        self.protein_mask = bundle["protein_padding_mask"].bool().contiguous()
        self.ecfp = bundle["ecfp"].float().contiguous()
        self.descriptors_raw = bundle["descriptors"].float().contiguous()
        self.functional_group_ids = bundle["functional_group_ids"].long().contiguous()
        self.descriptor_mean = torch.zeros(self.descriptors_raw.size(1), dtype=torch.float32)
        self.descriptor_std = torch.ones(self.descriptors_raw.size(1), dtype=torch.float32)
        self.validate_shapes()

    def validate_shapes(self) -> None:
        drug_count = len(self.drug_ids)
        protein_count = len(self.protein_ids)
        drug_tensors = [
            self.drug_global,
            self.drug_local,
            self.drug_mask,
            self.ecfp,
            self.descriptors_raw,
            self.functional_group_ids,
        ]
        protein_tensors = [self.protein_global, self.protein_local, self.protein_mask]
        if any(tensor.size(0) != drug_count for tensor in drug_tensors):
            raise ValueError("At least one drug feature tensor has the wrong row count")
        if any(tensor.size(0) != protein_count for tensor in protein_tensors):
            raise ValueError("At least one protein feature tensor has the wrong row count")
        if self.ecfp.shape != (drug_count, 2048):
            raise ValueError(f"Expected ECFP [N, 2048], got {tuple(self.ecfp.shape)}")

    def fit_descriptor_scaler(self, train_drugs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = self.descriptors_raw[train_drugs.detach().cpu().long()]
        self.descriptor_mean = values.mean(dim=0)
        self.descriptor_std = values.std(dim=0, unbiased=False).clamp_min(1e-6)
        return self.descriptor_mean.clone(), self.descriptor_std.clone()

    def set_descriptor_scaler(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.descriptor_mean = mean.detach().cpu().float().clone()
        self.descriptor_std = std.detach().cpu().float().clamp_min(1e-6).clone()

    def pair_batch(self, edges: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, ...]:
        cpu_edges = edges.detach().cpu().long()
        drug_index, protein_index = cpu_edges[0], cpu_edges[1]
        descriptors = (self.descriptors_raw[drug_index] - self.descriptor_mean) / self.descriptor_std
        group_ids = self.functional_group_ids[drug_index]
        return (
            self.drug_global[drug_index].to(device, non_blocking=True),
            self.drug_local[drug_index].to(device, dtype=torch.float32, non_blocking=True),
            self.drug_mask[drug_index].to(device, non_blocking=True),
            self.ecfp[drug_index].to(device, non_blocking=True),
            descriptors.to(device, non_blocking=True),
            group_ids.to(device, non_blocking=True),
            group_ids.eq(0).to(device, non_blocking=True),
            self.protein_global[protein_index].to(device, non_blocking=True),
            self.protein_local[protein_index].to(device, dtype=torch.float32, non_blocking=True),
            self.protein_mask[protein_index].to(device, non_blocking=True),
        )


class FeatureAdapter(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class DeepGatedInteraction(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.expand = nn.Linear(hidden_dim, hidden_dim * 2)
        self.contract = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, drug: torch.Tensor, protein: torch.Tensor) -> torch.Tensor:
        base = drug * protein
        gated = base * self.gate(torch.cat([drug, protein], dim=-1))
        residual = self.contract(self.dropout(F.gelu(self.expand(gated))))
        return self.norm(gated + residual)


class V1Model(nn.Module):
    def __init__(
        self,
        drug_dim: int,
        protein_dim: int,
        descriptor_dim: int,
        functional_group_vocab: int,
        drug_tokens: int,
        functional_group_tokens: int,
        protein_tokens: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.drug_tokens = int(drug_tokens)
        self.functional_group_tokens = int(functional_group_tokens)
        self.protein_tokens = int(protein_tokens)
        self.drug_global_adapter = FeatureAdapter(drug_dim, hidden_dim, dropout)
        self.drug_local_adapter = FeatureAdapter(drug_dim, hidden_dim, dropout)
        self.protein_global_adapter = FeatureAdapter(protein_dim, hidden_dim, dropout)
        self.protein_local_adapter = FeatureAdapter(protein_dim, hidden_dim, dropout)
        self.ecfp_adapter = nn.Sequential(
            nn.Linear(2048, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.descriptor_adapter = FeatureAdapter(descriptor_dim, hidden_dim, dropout)
        self.functional_group_embedding = nn.Embedding(
            functional_group_vocab, hidden_dim, padding_idx=0
        )
        self.functional_group_norm = nn.LayerNorm(hidden_dim)
        self.drug_feature_gate = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim * 3), nn.Sigmoid())
        self.drug_feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.type_embedding = nn.Embedding(5, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.joint_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.interaction = DeepGatedInteraction(hidden_dim)
        pair_dim = hidden_dim * 3
        self.decoder = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )
        self.evidence_generator = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2), nn.Softplus()
        )
        type_ids = torch.cat(
            [
                torch.zeros(1, dtype=torch.long),
                torch.ones(self.drug_tokens, dtype=torch.long),
                torch.full((self.functional_group_tokens,), 2, dtype=torch.long),
                torch.full((1,), 3, dtype=torch.long),
                torch.full((self.protein_tokens,), 4, dtype=torch.long),
            ]
        )
        self.register_buffer("type_ids", type_ids, persistent=False)

    def forward(
        self,
        drug_global: torch.Tensor,
        drug_local: torch.Tensor,
        drug_mask: torch.Tensor,
        ecfp: torch.Tensor,
        descriptors: torch.Tensor,
        functional_group_ids: torch.Tensor,
        functional_group_mask: torch.Tensor,
        protein_global: torch.Tensor,
        protein_local: torch.Tensor,
        protein_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        group_tokens = self.functional_group_norm(
            self.functional_group_embedding(functional_group_ids)
        )
        drug_sources = torch.cat(
            [
                self.drug_global_adapter(drug_global),
                self.ecfp_adapter(ecfp),
                self.descriptor_adapter(descriptors),
            ],
            dim=-1,
        )
        drug_global_token = self.drug_feature_fusion(
            drug_sources * self.drug_feature_gate(drug_sources)
        ).unsqueeze(1)
        tokens = torch.cat(
            [
                drug_global_token,
                self.drug_local_adapter(drug_local),
                group_tokens,
                self.protein_global_adapter(protein_global).unsqueeze(1),
                self.protein_local_adapter(protein_local),
            ],
            dim=1,
        )
        tokens = tokens + self.type_embedding(self.type_ids).unsqueeze(0)
        global_mask = torch.zeros((tokens.size(0), 1), dtype=torch.bool, device=tokens.device)
        padding_mask = torch.cat(
            [global_mask, drug_mask, functional_group_mask, global_mask, protein_mask], dim=1
        )
        encoded = self.final_norm(
            self.joint_encoder(tokens, src_key_padding_mask=padding_mask)
        )
        drug_pair = encoded[:, 0]
        protein_offset = 1 + self.drug_tokens + self.functional_group_tokens
        protein_pair = encoded[:, protein_offset]
        interaction = self.interaction(drug_pair, protein_pair)
        pair = torch.cat([drug_pair, protein_pair, interaction], dim=-1)
        return self.decoder(pair).squeeze(-1), self.evidence_generator(pair) + 1.0


def evidential_loss(
    logits: torch.Tensor,
    alpha: torch.Tensor,
    labels: torch.Tensor,
    epoch: int,
    total_epochs: int,
    pos_weight: float,
    kl_lambda: float,
    pos_conf_lambda: float,
) -> torch.Tensor:
    eps = 1e-7
    positive_weight = torch.tensor(float(pos_weight), device=logits.device)
    bce = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=positive_weight
    )
    detached_strength = alpha.sum(dim=1).detach()
    bce_loss = (bce * detached_strength / (detached_strength.mean() + eps)).mean()
    warmup = min(1.0, epoch / max(total_epochs * 0.4, 1.0))
    alpha_sum = alpha.sum(dim=1, keepdim=True)
    kl = (torch.lgamma(alpha_sum + eps) - torch.lgamma(alpha + eps).sum(dim=1, keepdim=True)).squeeze()
    kl_loss = (kl * labels.eq(0).float()).mean()
    positive_mask = labels.eq(1).float()
    strength = alpha.sum(dim=1)
    positive_edl = torch.digamma(strength + eps) - torch.digamma(alpha[:, 1] + eps)
    positive_confidence = (positive_edl * positive_mask).sum() / (positive_mask.sum() + eps)
    return bce_loss + warmup * kl_lambda * kl_loss + warmup * pos_conf_lambda * positive_confidence


def score_edges_batched(
    model: V1Model,
    features: FeatureStore,
    edges: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, edges.size(1), batch_size):
            batch_edges = edges[:, start : start + batch_size]
            logits, _ = model(*features.pair_batch(batch_edges, device))
            outputs.append(torch.sigmoid(logits).detach().cpu())
    return torch.cat(outputs) if outputs else torch.empty(0)


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(np.int64)
    return {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(precision_score(labels, predictions, zero_division=0)),
        "Recall": float(recall_score(labels, predictions, zero_division=0)),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
        "MCC": float(matthews_corrcoef(labels, predictions)),
        "AUC": float(roc_auc_score(labels, probabilities)),
        "AUPR": float(average_precision_score(labels, probabilities)),
    }


def best_fbeta_threshold(labels: np.ndarray, probabilities: np.ndarray, beta: float = 0.5) -> float:
    best_threshold, best_score = 0.5, -1.0
    for threshold in np.arange(0.01, 1.0, 0.01):
        score = fbeta_score(
            labels, probabilities >= threshold, beta=beta, zero_division=0
        )
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return best_threshold


def bedroc_score(labels: np.ndarray, scores: np.ndarray, alpha: float) -> float:
    try:
        from rdkit.ML.Scoring.Scoring import CalcBEDROC
    except ImportError as exc:
        raise ImportError("BEDROC requires RDKit") from exc
    order = np.argsort(-scores, kind="mergesort")
    ranked = [[float(scores[index]), int(labels[index])] for index in order]
    return float(CalcBEDROC(ranked, 1, alpha))


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float) -> tuple[float, int, int]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("EF fraction must be in (0, 1]")
    total = int(labels.size)
    positives = int(labels.sum())
    top_n = max(1, int(math.ceil(total * fraction)))
    hits = int(labels[np.argsort(-scores, kind="mergesort")[:top_n]].sum())
    return float((hits / top_n) / (positives / total)), hits, top_n


def evaluate_ratios(
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    validation_positive: torch.Tensor,
    validation_negative_pool: torch.Tensor,
    test_positive: torch.Tensor,
    test_negative_pool: torch.Tensor,
    ratios: Iterable[int],
    bedroc_alpha: float,
    ef_fractions: Iterable[float],
) -> pd.DataFrame:
    validation_positive_scores = score_fn(validation_positive).numpy()
    test_positive_scores = score_fn(test_positive).numpy()
    ratio_values = list(ratios)
    if not ratio_values:
        raise ValueError("At least one evaluation ratio is required")
    max_ratio = max(ratio_values)
    maximum_validation_negatives = int(validation_positive.size(1) * max_ratio)
    maximum_test_negatives = int(test_positive.size(1) * max_ratio)
    if maximum_validation_negatives > validation_negative_pool.size(1):
        raise ValueError(f"Validation pool is too small for 1:{max_ratio}")
    if maximum_test_negatives > test_negative_pool.size(1):
        raise ValueError(f"Test pool is too small for 1:{max_ratio}")
    validation_negative_scores_all = score_fn(
        validation_negative_pool[:, :maximum_validation_negatives]
    ).numpy()
    test_negative_scores_all = score_fn(
        test_negative_pool[:, :maximum_test_negatives]
    ).numpy()
    rows: list[dict] = []
    for ratio in ratio_values:
        validation_negative_count = int(validation_positive.size(1) * ratio)
        test_negative_count = int(test_positive.size(1) * ratio)
        if validation_negative_count > validation_negative_pool.size(1):
            raise ValueError(f"Validation pool is too small for 1:{ratio}")
        if test_negative_count > test_negative_pool.size(1):
            raise ValueError(f"Test pool is too small for 1:{ratio}")
        validation_negative_scores = validation_negative_scores_all[:validation_negative_count]
        test_negative_scores = test_negative_scores_all[:test_negative_count]
        validation_labels = np.concatenate(
            [np.ones(validation_positive_scores.size), np.zeros(validation_negative_scores.size)]
        )
        validation_scores = np.concatenate(
            [validation_positive_scores, validation_negative_scores]
        )
        test_labels = np.concatenate(
            [np.ones(test_positive_scores.size), np.zeros(test_negative_scores.size)]
        )
        test_scores = np.concatenate([test_positive_scores, test_negative_scores])
        threshold = best_fbeta_threshold(validation_labels, validation_scores, beta=0.5)
        row = compute_metrics(test_labels, test_scores, threshold)
        row.update(
            {
                "Ratio": f"1:{ratio}",
                "Opt_Thresh": threshold,
                f"BEDROC_alpha_{bedroc_alpha:g}": bedroc_score(
                    test_labels.astype(np.int64), test_scores, bedroc_alpha
                ),
            }
        )
        for fraction in ef_fractions:
            value, hits, top_n = enrichment_factor(
                test_labels.astype(np.int64), test_scores, fraction
            )
            label = f"{fraction * 100:g}pct"
            row[f"EF_{label}"] = value
            row[f"EF_hits_{label}"] = hits
            row[f"EF_topN_{label}"] = top_n
        rows.append(row)
        print(
            f"  Ratio 1:{ratio:<4} | threshold={threshold:.2f} | "
            f"AUPR={row['AUPR']:.4f} | BEDROC={row[f'BEDROC_alpha_{bedroc_alpha:g}']:.4f}"
        )
    return pd.DataFrame(rows)


def build_dynamic_training_set(
    positive_edges: torch.Tensor,
    train_drugs: torch.Tensor,
    train_proteins: torch.Tensor,
    forbidden_positive_pairs: set[tuple[int, int]],
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    negative_ratio: int,
    hard_fraction: float,
    pool_multiplier: float,
    pool_cap: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    target_negatives = int(positive_edges.size(1) * negative_ratio)
    hard_count = int(round(target_negatives * hard_fraction))
    random_count = target_negatives - hard_count
    if pool_cap < hard_count:
        raise ValueError(
            f"hard_pool_cap={pool_cap} is smaller than the requested {hard_count} hard negatives"
        )
    pool_count = max(hard_count, int(math.ceil(target_negatives * pool_multiplier)))
    pool_count = min(pool_count, int(pool_cap))
    candidate_pairs = sample_unlabeled_pairs(
        train_drugs.tolist(),
        train_proteins.tolist(),
        forbidden_positive_pairs,
        pool_count + random_count,
        seed,
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(candidate_pairs)
    random_pairs = candidate_pairs[:random_count]
    hard_candidates = candidate_pairs[random_count:]
    hard_candidate_edges = edge_tensor(hard_candidates)
    if hard_count:
        scores = score_fn(hard_candidate_edges)
        selected = torch.topk(scores, k=min(hard_count, scores.numel())).indices
        hard_edges = hard_candidate_edges[:, selected]
    else:
        hard_edges = torch.empty((2, 0), dtype=torch.long)
    negative_edges = torch.cat([edge_tensor(random_pairs), hard_edges], dim=1)
    edges = torch.cat([positive_edges.cpu(), negative_edges.cpu()], dim=1)
    labels = torch.cat(
        [torch.ones(positive_edges.size(1)), torch.zeros(negative_edges.size(1))]
    )
    return edges, labels, {
        "target_negatives": target_negatives,
        "random_negatives": len(random_pairs),
        "hard_negatives": int(hard_edges.size(1)),
        "hard_candidate_pool": len(hard_candidates),
    }


def summarize_ratio_tables(frames: list[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(frames, ignore_index=True)
    numeric_columns = [
        column for column in combined.select_dtypes(include=[np.number]).columns if column != "Fold"
    ]
    rows: list[dict] = []
    for ratio, group in combined.groupby("Ratio", sort=False):
        row: dict[str, float | str] = {"Ratio": ratio}
        for column in numeric_columns:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
