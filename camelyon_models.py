from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class SlideBag:
    slide_filename: str
    center: int
    patient_id: str
    node_id: str
    slide_label: str
    binary_label: int
    features: np.ndarray


class GatedAttentionMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        attention_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_tanh = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim), nn.Tanh()
        )
        self.attention_sigmoid = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim), nn.Sigmoid()
        )
        self.attention_score = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1)

    def pool(self, instances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.project(instances)
        scores = self.attention_score(
            self.attention_tanh(hidden) * self.attention_sigmoid(hidden)
        ).squeeze(1)
        attention = torch.softmax(scores, dim=0)
        return torch.sum(attention.unsqueeze(1) * hidden, dim=0), attention

    def forward(self, instances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bag, attention = self.pool(instances)
        return self.classifier(bag).squeeze(0), attention


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 5
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(labels)
    value = 0.0
    for index in range(bins):
        if index == bins - 1:
            selected = (probabilities >= edges[index]) & (
                probabilities <= edges[index + 1]
            )
        else:
            selected = (probabilities >= edges[index]) & (
                probabilities < edges[index + 1]
            )
        if not np.any(selected):
            continue
        confidence = float(np.mean(probabilities[selected]))
        accuracy = float(np.mean(labels[selected]))
        value += float(np.sum(selected)) / total * abs(accuracy - confidence)
    return value


def classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, float | int | None]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    auc = (
        float(roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2
        else None
    )
    average_precision = (
        float(average_precision_score(labels, probabilities))
        if np.any(labels == 1)
        else None
    )
    return {
        "n": int(len(labels)),
        "positives": int(np.sum(labels == 1)),
        "negatives": int(np.sum(labels == 0)),
        "auroc": auc,
        "average_precision": average_precision,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "brier": float(brier_score_loss(labels, probabilities)),
        "ece_5bin": expected_calibration_error(labels, probabilities, bins=5),
    }


def train_mean_pool(
    train_bags: list[SlideBag], test_bags: list[SlideBag], seed: int
) -> tuple[dict[str, object], np.ndarray]:
    training_features = np.stack(
        [np.mean(bag.features, axis=0) for bag in train_bags]
    )
    training_labels = np.asarray(
        [bag.binary_label for bag in train_bags], dtype=np.int64
    )
    test_features = np.stack(
        [np.mean(bag.features, axis=0) for bag in test_bags]
    )
    test_labels = np.asarray(
        [bag.binary_label for bag in test_bags], dtype=np.int64
    )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        ),
    )
    model.fit(training_features, training_labels)
    probabilities = model.predict_proba(test_features)[:, 1]
    return classification_metrics(test_labels, probabilities), probabilities
