from __future__ import annotations

import hashlib
import math
import random
from argparse import Namespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from camelyon_models import GatedAttentionMIL, SlideBag, set_seed


def stable_seed(seed: int, text: str) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def compute_mil_embeddings(
    model: GatedAttentionMIL,
    bags: list[SlideBag],
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    embeddings: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for bag in bags:
            instances = torch.from_numpy(bag.features).to(device)
            pooled, _ = model.pool(instances)
            embeddings[bag.slide_filename] = (
                pooled.detach().cpu().numpy().astype(np.float32, copy=False)
            )
    return embeddings


def new_source_head(
    source_model: GatedAttentionMIL, device: torch.device
) -> nn.Linear:
    head = nn.Linear(source_model.classifier.in_features, 1).to(device)
    head.load_state_dict(source_model.classifier.state_dict())
    return head


def predict_head_probabilities(
    head: nn.Linear,
    bags: list[SlideBag],
    embeddings: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    matrix = np.stack([embeddings[bag.slide_filename] for bag in bags])
    head.eval()
    with torch.inference_mode():
        logits = head(torch.from_numpy(matrix).to(device)).squeeze(1)
        return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


def adapt_classifier_head(
    source_model: GatedAttentionMIL,
    source_bags: list[SlideBag],
    target_bags: list[SlideBag],
    embeddings: dict[str, np.ndarray],
    args: Namespace,
    device: torch.device,
    seed: int,
) -> tuple[nn.Linear, float]:
    if not target_bags:
        raise ValueError("Target adaptation requires at least one acquired patient")
    set_seed(seed)
    head = new_source_head(source_model, device)
    source_weight = source_model.classifier.weight.detach().to(device).clone()
    source_bias = source_model.classifier.bias.detach().to(device).clone()
    combined = list(source_bags) + list(target_bags)
    matrix = np.stack([embeddings[bag.slide_filename] for bag in combined])
    labels = np.asarray([bag.binary_label for bag in combined], dtype=np.float32)
    sample_weights = np.ones(len(combined), dtype=np.float32)
    target_per_slide_weight = (
        len(source_bags) / len(target_bags) * args.target_total_weight
    )
    sample_weights[len(source_bags) :] = target_per_slide_weight
    positives = float(sum(bag.binary_label == 1 for bag in source_bags))
    negatives = float(len(source_bags) - positives)
    pos_weight = torch.tensor([negatives / positives], device=device)
    inputs = torch.from_numpy(matrix).to(device)
    targets = torch.from_numpy(labels).to(device)
    weights = torch.from_numpy(sample_weights).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.adaptation_learning_rate,
        weight_decay=args.weight_decay,
    )
    final_loss = math.nan
    for _ in range(args.adaptation_epochs):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        logits = head(inputs).squeeze(1)
        individual = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction="none"
        )
        prediction_loss = torch.sum(individual * weights) / torch.sum(weights)
        anchor_loss = (
            torch.mean((head.weight - source_weight) ** 2)
            + torch.mean((head.bias - source_bias) ** 2)
        )
        loss = prediction_loss + args.source_anchor_strength * anchor_loss
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    return head, final_loss


def binary_entropy(probability: float) -> float:
    clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
    return -(
        clipped * math.log(clipped)
        + (1.0 - clipped) * math.log(1.0 - clipped)
    )


def normalized_patient_embeddings(
    patient_ids: list[str],
    patient_groups: dict[str, list[SlideBag]],
    embeddings: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for patient_id in patient_ids:
        vector = np.mean(
            [embeddings[bag.slide_filename] for bag in patient_groups[patient_id]],
            axis=0,
        )
        norm = float(np.linalg.norm(vector))
        result[patient_id] = vector / norm if norm > 0 else vector
    return result


def minmax(values: dict[str, float]) -> dict[str, float]:
    low = min(values.values())
    high = max(values.values())
    if high - low < 1e-12:
        return {key: 0.5 for key in values}
    return {key: (value - low) / (high - low) for key, value in values.items()}


def acquisition_components(
    candidates: list[str],
    selected: list[str],
    target_pool: list[str],
    patient_groups: dict[str, list[SlideBag]],
    patient_embeddings: dict[str, np.ndarray],
    head: nn.Linear,
    slide_embeddings: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    uncertainty: dict[str, float] = {}
    representativeness: dict[str, float] = {}
    nonredundancy: dict[str, float] = {}
    mean_probability: dict[str, float] = {}
    for patient_id in candidates:
        probabilities = predict_head_probabilities(
            head, patient_groups[patient_id], slide_embeddings, device
        )
        mean_probability[patient_id] = float(np.mean(probabilities))
        uncertainty[patient_id] = float(
            np.mean([binary_entropy(float(value)) for value in probabilities])
        )
        other_patients = [other for other in target_pool if other != patient_id]
        similarities = [
            float(np.dot(patient_embeddings[patient_id], patient_embeddings[other]))
            for other in other_patients
        ]
        representativeness[patient_id] = (
            float(np.mean([(value + 1.0) / 2.0 for value in similarities]))
            if similarities
            else 1.0
        )
        if selected:
            closest_similarity = max(
                float(
                    np.dot(
                        patient_embeddings[patient_id], patient_embeddings[other]
                    )
                )
                for other in selected
            )
            nonredundancy[patient_id] = (1.0 - closest_similarity) / 2.0
        else:
            nonredundancy[patient_id] = 1.0
    normalized_uncertainty = minmax(uncertainty)
    normalized_representativeness = minmax(representativeness)
    normalized_nonredundancy = minmax(nonredundancy)
    return {
        patient_id: {
            "mean_probability": mean_probability[patient_id],
            "uncertainty": uncertainty[patient_id],
            "representativeness": representativeness[patient_id],
            "nonredundancy": nonredundancy[patient_id],
            "uncertainty_normalized": normalized_uncertainty[patient_id],
            "representativeness_normalized": (
                normalized_representativeness[patient_id]
            ),
            "nonredundancy_normalized": normalized_nonredundancy[patient_id],
            "hybrid_score": (
                normalized_uncertainty[patient_id]
                + normalized_representativeness[patient_id]
                + normalized_nonredundancy[patient_id]
            )
            / 3.0,
        }
        for patient_id in candidates
    }


def choose_patient_queries(
    strategy: str,
    unlabeled: list[str],
    selected: list[str],
    query_count: int,
    target_pool: list[str],
    patient_groups: dict[str, list[SlideBag]],
    patient_embeddings: dict[str, np.ndarray],
    head: nn.Linear,
    slide_embeddings: dict[str, np.ndarray],
    device: torch.device,
    rng: random.Random,
) -> list[tuple[str, dict[str, float]]]:
    remaining = sorted(unlabeled)
    chosen: list[tuple[str, dict[str, float]]] = []
    if strategy == "random":
        selected_ids = rng.sample(remaining, query_count)
        components = acquisition_components(
            remaining,
            selected,
            target_pool,
            patient_groups,
            patient_embeddings,
            head,
            slide_embeddings,
            device,
        )
        return [(patient_id, components[patient_id]) for patient_id in selected_ids]

    while remaining and len(chosen) < query_count:
        context = selected + [patient_id for patient_id, _ in chosen]
        components = acquisition_components(
            remaining,
            context,
            target_pool,
            patient_groups,
            patient_embeddings,
            head,
            slide_embeddings,
            device,
        )
        score_name = "uncertainty" if strategy == "entropy" else "hybrid_score"
        best = sorted(
            remaining,
            key=lambda patient_id: (-components[patient_id][score_name], patient_id),
        )[0]
        chosen.append((best, components[best]))
        remaining.remove(best)
    return chosen
