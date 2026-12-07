from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn

ARMS = ("head_only", "feature_adapter")
ADAPTER_WIDTH = 32


def make_adapter(source, arm, input_dim):
    if arm not in ARMS:
        raise ValueError("Unknown adaptation arm")

    class TargetAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = arm
            self.head = copy.deepcopy(source)
            self.head.requires_grad_(False)
            self.head.classifier.requires_grad_(True)
            self.adapter = nn.Identity() if arm == "head_only" else nn.Sequential(
                nn.LayerNorm(input_dim), nn.Linear(input_dim, ADAPTER_WIDTH), nn.GELU(),
                nn.Linear(ADAPTER_WIDTH, input_dim))
            if arm == "feature_adapter":
                nn.init.zeros_(self.adapter[-1].weight)
                nn.init.zeros_(self.adapter[-1].bias)

        def forward(self, x):
            return self.head(x if self.arm == "head_only" else x + self.adapter(x))

    return TargetAdapter()


def validate_partitions(training, validation, adapt, assess, held):
    sets = []
    for name, rows in (("source_train", training), ("source_validation", validation),
                       ("target_development_excluded", adapt), ("target_development_excluded", assess)):
        if not rows or any(r["split"] != name for r in rows):
            raise ValueError("Wrong or empty adaptation-development partition")
        target = name.startswith("target_")
        if any((r["center"] == held) != target for r in rows):
            raise ValueError("Hospital membership differs from adaptation partition")
        if len({r["slide_filename"] for r in rows}) != len(rows):
            raise ValueError("Duplicate slides in partition")
        if {r["binary_label"] for r in rows} != {0, 1}:
            raise ValueError("Development partitions require both slide classes")
        sets.append({r["patient_id"] for r in rows})
    if any(sets[i] & sets[j] for i in range(4) for j in range(i)):
        raise ValueError("Case overlap across development partitions")


def adapt(source, arm, training, target, arrays, device, *, input_dim,
          learning_rate, epochs, steps_per_epoch, seed, anchor_strength=0.01):
    if (arm not in ARMS or min(epochs, steps_per_epoch) < 1 or learning_rate <= 0
            or anchor_strength < 0 or not training or not target):
        raise ValueError("Invalid adaptation settings")
    if any(r["split"] != "source_train" for r in training) or any(
            r["split"] != "target_development_excluded" for r in target):
        raise ValueError("Training accepts source_train and reserved target development only")
    if ({r["center"] for r in training} & {r["center"] for r in target}
            or {r["patient_id"] for r in training} & {r["patient_id"] for r in target}):
        raise ValueError("Source/target training overlap")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = make_adapter(source, arm, input_dim).to(device)
    anchor = {k: v.detach().clone() for k, v in source.classifier.named_parameters()}
    positives = sum(r["binary_label"] for r in training)
    if not 0 < positives < len(training):
        raise ValueError("Both source training classes required")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        (len(training)-positives)/positives, device=device))
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],
                                  lr=learning_rate, weight_decay=1e-5)
    rng = random.Random(seed)
    history, snapshots = [], {}
    for epoch in range(1, epochs+1):
        model.train()
        objective = 0.
        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            terms = []
            for rows in (training, target):
                record = rows[rng.randrange(len(rows))]
                x = torch.from_numpy(arrays[record["slide_filename"]]).to(device)
                z, _ = model(x)
                terms.append(criterion(z, torch.tensor(float(record["binary_label"]), device=device)))
            penalty = sum((v-anchor[k]).square().mean()
                          for k, v in model.head.classifier.named_parameters())
            loss = (terms[0]+terms[1])/2 + anchor_strength*penalty
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite adaptation objective")
            loss.backward()
            optimizer.step()
            objective += float(loss.detach())
        history.append({"epoch": epoch, "objective": objective/steps_per_epoch,
                        "optimizer_steps": epoch*steps_per_epoch})
        if epoch in (10, 30, epochs):
            snapshots[epoch] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model, history, snapshots
