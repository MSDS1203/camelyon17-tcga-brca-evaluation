import json
import math

import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn


SEED = 20261026
ARMS = ("training_median", "ridge", "rbf_kernel_ridge")
GRIDS = {"ridge": [dict(alpha=value) for value in (.1, 1., 10., 100., 1000.)],
    "rbf_kernel_ridge": [dict(alpha=alpha, gamma=width / 1536) for alpha in (.1, 1., 10.) for width in (.5, 1., 2.)]}


def make_splits(risk):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    result = []
    for fold, (train, test) in enumerate(outer.split(np.zeros(len(risk)), risk)):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold + 1)
        splits = [[train[a].tolist(), train[b].tolist()] for a, b in inner.split(np.zeros(len(train)), risk[train])]
        result.append(dict(outer_fold=fold, train=train.tolist(), test=test.tolist(), inner=splits))
    return result


def fit_predict(features, target, train, assess, arm, parameters):
    train, assess = np.asarray(train), np.asarray(assess)
    scaler = StandardScaler().fit(features[train])
    center = float(np.mean(target[train]))
    model = Ridge(solver="cholesky", **parameters) if arm == "ridge" else KernelRidge(kernel="rbf", **parameters)
    model.fit(scaler.transform(features[train]), target[train] - center)
    prediction = np.asarray(model.predict(scaler.transform(features[assess])) + center, dtype=np.float64)
    if prediction.shape != (len(assess),) or not np.isfinite(prediction).all():
        raise ValueError("Invalid score predictions")
    return prediction


def choose_threshold(score, risk):
    candidates = np.r_[np.unique(score), np.nextafter(np.max(score), np.inf)]
    values = []
    for threshold in candidates:
        alarm = score >= threshold
        sensitivity = float(alarm[risk == 1].mean())
        specificity = float((~alarm[risk == 0]).mean())
        values.append((-(sensitivity + specificity) / 2, -sensitivity, float(threshold)))
    return min(values)[2]


def fit_fold(features, target, risk, split):
    train, test = np.asarray(split["train"]), np.asarray(split["test"])
    if set(train) & set(test):
        raise ValueError("Outer patient overlap")
    predictions = {"training_median": np.full(len(test), float(np.median(target[train])))}
    alarms = {"training_median": np.full(len(test), int(np.mean(risk[train]) >= .5))}
    selected, search = {}, []
    for arm in ARMS[1:]:
        best, best_oof = None, None
        for parameters in GRIDS[arm]:
            inner_prediction = np.full(len(target), np.nan)
            seen = []
            for inner_train, inner_validation in split["inner"]:
                if set(inner_train) & set(inner_validation) or not (set(inner_train) | set(inner_validation)).issubset(set(train)):
                    raise ValueError("Inner CV includes outer test patients")
                inner_prediction[inner_validation] = fit_predict(features, target, inner_train, inner_validation, arm, parameters)
                seen.extend(inner_validation)
            if sorted(seen) != sorted(train.tolist()) or not np.isfinite(inner_prediction[train]).all():
                raise ValueError("Incomplete inner out-of-fold predictions")
            loss = float(mean_absolute_error(target[train], inner_prediction[train]))
            key = (loss, -parameters["alpha"], parameters.get("gamma", 0.))
            search.append(dict(arm=arm, parameters_json=json.dumps(parameters, sort_keys=True), inner_oof_mae=loss))
            if best is None or key < best[0]:
                best, best_oof = (key, parameters), inner_prediction[train].copy()
        threshold = choose_threshold(best_oof, risk[train])
        predictions[arm] = fit_predict(features, target, train, test, arm, best[1])
        alarms[arm] = (predictions[arm] >= threshold).astype(int)
        selected[arm] = dict(parameters=best[1], inner_oof_mae=best[0][0], risk_threshold=threshold,
            threshold_source="Inner OOF balanced accuracy; ties favor high-risk sensitivity",
            train_patients=len(train), test_patients=len(test))
    return predictions, alarms, selected, search


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ScoreMIL(nn.Module):
    def __init__(self, attention=True, input_dim=1536, hidden=128, attention_hidden=64, dropout=.25):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(input_dim, elementwise_affine=False),
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, 1)
        self.attention = attention
        if attention:
            self.gate_tanh = nn.Linear(hidden, attention_hidden)
            self.gate_sigmoid = nn.Linear(hidden, attention_hidden)
            self.attention_score = nn.Linear(attention_hidden, 1)

    def encode(self, x):
        hidden = self.projection(x)
        if self.attention:
            logits = self.attention_score(torch.tanh(self.gate_tanh(hidden)) * torch.sigmoid(self.gate_sigmoid(hidden))).squeeze(-1)
        else:
            logits = torch.zeros(hidden.shape[0], device=hidden.device, dtype=hidden.dtype)
        return hidden, logits

    def forward(self, x):
        hidden, logits = self.encode(x)
        pooled = (torch.softmax(logits, dim=0).unsqueeze(1) * hidden).sum(dim=0)
        return self.head(pooled).squeeze()


@torch.inference_mode()
def predict_stream(model, array, device, chunk_size=2048):
    model.eval()
    total, weighted, weighted_score, maximum = None, None, None, None
    for start in range(0, len(array), chunk_size):
        batch = torch.from_numpy(np.array(array[start:start + chunk_size], dtype=np.float32, copy=True)).to(device)
        hidden, scores = model.encode(batch)
        require(torch.isfinite(scores).all().item() and torch.isfinite(hidden).all().item(), "Nonfinite inference")
        hidden, scores = hidden.double(), scores.double()
        block_maximum = scores.max()
        if maximum is None:
            maximum = block_maximum
            total = torch.zeros((), dtype=torch.float64, device=device)
            weighted = torch.zeros(hidden.shape[1], dtype=torch.float64, device=device)
            weighted_score = torch.zeros((), dtype=torch.float64, device=device)
        next_maximum = torch.maximum(maximum, block_maximum)
        scale = torch.exp(maximum - next_maximum)
        weights = torch.exp(scores - next_maximum)
        total = total * scale + weights.sum()
        weighted = weighted * scale + (weights.unsqueeze(1) * hidden).sum(dim=0)
        weighted_score = weighted_score * scale + (weights * scores).sum()
        maximum = next_maximum
    require(total is not None and total.item() > 0, "Empty feature bag")
    prediction = model.head((weighted / total).float()).squeeze().item()
    entropy = (torch.log(total) + maximum - weighted_score / total).item()
    require(math.isfinite(prediction) and math.isfinite(entropy), "Invalid streaming prediction")
    return prediction, dict(patches=len(array), normalized_attention_entropy=entropy / math.log(len(array)) if len(array) > 1 else 1.)


def fit_score_model(
    paths, targets, train, arm, learning_rate, epochs, seed, device,
    *, input_dim=1536, hidden=128, attention_hidden=64, dropout=.25, patch_cap=1024,
):
    train = list(train)
    if not train or len(set(train)) != len(train) or epochs < 1 or patch_cap < 1:
        raise ValueError("Use unique training cases, positive epochs and a positive patch cap")
    if arm not in ("uniform_mil", "gated_attention_mil"):
        raise ValueError(f"Unknown attention arm: {arm}")
    center = float(np.mean([targets[patient] for patient in train]))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ScoreMIL(arm == "gated_attention_mil", input_dim, hidden, attention_hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.0001)
    torch.manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 2)
    for _ in range(epochs):
        model.train()
        for position in rng.permutation(len(train)):
            patient = train[position]
            array = np.load(paths[patient], mmap_mode="r", allow_pickle=False)
            index = rng.choice(len(array), size=min(len(array), patch_cap), replace=False)
            tensor = torch.from_numpy(np.array(array[index], dtype=np.float32, copy=True)).to(device)
            truth = torch.tensor(targets[patient] - center, device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.abs(model(tensor) - truth)
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=5., error_if_nonfinite=True)
            require(torch.isfinite(norm).item(), "Invalid training gradient")
            optimizer.step()
    return model.eval(), center
