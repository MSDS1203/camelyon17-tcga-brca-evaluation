import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)


ASSESSMENT = ["held_center", "seed", "slide_filename"]
LESIONS = {"negative": 0, "itc": 1, "micro": 1, "macro": 1}
SOURCE = ("source_only", 0)
HEAD = ("head_only", 4)
AUROC_ADAPTER = ("feature_adapter", 4)
ACCURACY_ADAPTER = ("feature_adapter_accuracy", 4)


def identity(frame):
    return frame[["slide_label", "binary_label"]]


def load_camelyon_predictions(path):
    fields = ASSESSMENT + [
        "arm", "budget", "split", "slide_label", "binary_label", "logit", "probability", "alarm"
    ]
    frame = pd.read_csv(path, usecols=fields, float_precision="round_trip")
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{path.name}: empty file or missing values")
    if not frame.split.eq("target_test").all() or frame.duplicated(["arm", "budget", *ASSESSMENT]).any():
        raise ValueError(f"{path.name}: expected unique target-test predictions")
    if not frame.slide_label.map(LESIONS).eq(frame.binary_label).all():
        raise ValueError(f"{path.name}: unexpected tumor labels")
    if not np.isfinite(frame[["logit", "probability"]]).all().all() or not frame.probability.between(0, 1).all():
        raise ValueError(f"{path.name}: invalid scores")
    if not frame.alarm.eq(frame.logit.ge(0).astype(int)).all():
        raise ValueError(f"{path.name}: decisions disagree with the 0.50 cutoff")

    groups = {
        key: rows.set_index(ASSESSMENT).sort_index()
        for key, rows in frame.groupby(["arm", "budget"])
    }
    if SOURCE not in groups or any(not identity(rows).equals(identity(groups[SOURCE])) for rows in groups.values()):
        raise ValueError(f"{path.name}: arms have unmatched test slides or labels")
    return groups


def score_task(rows):
    positive = rows.binary_label.eq(1)
    if positive.nunique() != 2:
        raise ValueError("Each center and seed must contain both slide classes")
    sensitivity = rows.alarm[positive].mean()
    specificity = rows.alarm[~positive].eq(0).mean()
    return {
        "auroc": roc_auc_score(positive, rows.logit),
        "average_precision": average_precision_score(positive, rows.logit),
        "accuracy": rows.alarm.eq(rows.binary_label).mean(),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": (rows.probability - rows.binary_label).pow(2).mean(),
        **{
            f"{subtype}_sensitivity": rows.alarm[rows.slide_label.eq(subtype)].mean()
            for subtype in ("itc", "micro", "macro")
        },
    }


def summarize(groups):
    results = {}
    for key, rows in groups.items():
        tasks = pd.DataFrame(
            [{"center": center, **score_task(task)}
             for (center, _), task in rows.groupby(level=["held_center", "seed"])]
        )
        center_means = tasks.groupby("center").mean()
        results[key] = {metric: float(value) if pd.notna(value) else None
                        for metric, value in center_means.mean().items()}
    return results


def decision_changes(old, new):
    was_correct = old.alarm.eq(old.binary_label)
    now_correct = new.alarm.eq(new.binary_label)
    changes = {}
    for label in LESIONS:
        subset = old.slide_label.eq(label)
        gained = subset & ~was_correct & now_correct
        lost = subset & was_correct & ~now_correct
        changes[label] = {
            "corrected_assessments": int(gained.sum()),
            "new_errors": int(lost.sum()),
            "distinct_slides_with_new_errors": int(lost[lost].index.get_level_values("slide_filename").nunique()),
        }
    return changes


def evaluate_camelyon(lunit_path, uni2h_path):
    lunit, uni = load_camelyon_predictions(lunit_path), load_camelyon_predictions(uni2h_path)
    if not identity(lunit[SOURCE]).equals(identity(uni[SOURCE])):
        raise ValueError("The encoder exports do not contain the same test slides and labels")
    if not {HEAD, AUROC_ADAPTER, ACCURACY_ADAPTER}.issubset(uni):
        raise ValueError("Missing four-bundle UNI2-h adapter comparison")

    lunit_metrics, uni_metrics = summarize(lunit), summarize(uni)
    report = {
        "metrics": [
            {"encoder": encoder, "arm": arm, "labeled_bundles": int(budget), **metrics}
            for encoder, summary in (("Lunit", lunit_metrics), ("UNI2-h", uni_metrics))
            for (arm, budget), metrics in summary.items()
        ],
        "source_only_auroc_difference_uni2h_minus_lunit": uni_metrics[SOURCE]["auroc"] - lunit_metrics[SOURCE]["auroc"],
        "four_bundle_auroc_difference_adapter_minus_head": uni_metrics[AUROC_ADAPTER]["auroc"] - uni_metrics[HEAD]["auroc"],
        "four_bundle_accuracy_difference_percentage_points": 100 * (
            uni_metrics[ACCURACY_ADAPTER]["accuracy"] - uni_metrics[HEAD]["accuracy"]
        ),
        "four_bundle_accuracy_adapter_decision_changes": decision_changes(uni[HEAD], uni[ACCURACY_ADAPTER]),
    }
    return report


OBSERVED = "observed_research_score"
PREDICTED = "predicted_research_score"
RISK = "observed_research_high_risk"
PREDICTED_RISK = "predicted_research_high_risk"
GATED = "gated_attention_mil"
UNIFORM = "uniform_mil"


def load_tcga_predictions(path, expected_arms, source=False):
    fields = ["arm", "patient_id", "outer_fold", OBSERVED, PREDICTED, RISK, PREDICTED_RISK]
    if source:
        fields.append("source_group")
    rows = pd.read_csv(path, usecols=fields, float_precision="round_trip")
    if rows.empty or rows.isna().any().any() or rows.duplicated(["arm", "patient_id"]).any():
        raise ValueError(f"{path.name}: expected one complete prediction per patient and model")
    if set(rows.arm) != expected_arms:
        raise ValueError(f"{path.name}: unexpected model names")
    if not np.isfinite(rows[[OBSERVED, PREDICTED]]).all().all():
        raise ValueError(f"{path.name}: nonfinite research scores")
    if not rows[[RISK, PREDICTED_RISK]].isin([0, 1]).all().all():
        raise ValueError(f"{path.name}: invalid research-risk labels")
    if source and rows.groupby("source_group").outer_fold.nunique().gt(1).any():
        raise ValueError(f"{path.name}: a tissue source appears in multiple test folds")
    arms = {name: group.set_index("patient_id").sort_index() for name, group in rows.groupby("arm")}
    matched = ["outer_fold", OBSERVED, RISK] + (["source_group"] if source else [])
    reference = next(iter(arms.values()))[matched]
    if any(not arm[matched].equals(reference) for arm in arms.values()):
        raise ValueError(f"{path.name}: patients, folds, or reference outcomes differ between models")
    return arms


def score_tcga_model(rows):
    errors = rows[PREDICTED] - rows[OBSERVED]
    absolute_errors = errors.abs()
    result = {
        "patients": len(rows),
        "patient_mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(errors.pow(2).mean())),
        "spearman": float(spearmanr(rows[OBSERVED], rows[PREDICTED]).statistic),
        "risk_auroc": float(roc_auc_score(rows[RISK], rows[PREDICTED])),
        "risk_balanced_accuracy": float(balanced_accuracy_score(rows[RISK], rows[PREDICTED_RISK])),
        "risk_accuracy": float(accuracy_score(rows[RISK], rows[PREDICTED_RISK])),
    }
    if "source_group" in rows:
        result["tissue_sources"] = int(rows.source_group.nunique())
        result["equal_source_mae"] = float(absolute_errors.groupby(rows.source_group).mean().mean())
    return {key: value if pd.notna(value) else None for key, value in result.items()}


def differences(summary, endpoint):
    ridge = summary["ridge"][endpoint]
    gated = summary[GATED][endpoint]
    return {"gated_minus_ridge": gated - ridge, "gated_minus_uniform": gated - summary[UNIFORM][endpoint]}


def evaluate_tcga(baseline_path, patient_path, source_path):
    baselines = load_tcga_predictions(baseline_path, {"training_median", "ridge", "rbf_kernel_ridge"})
    patient = load_tcga_predictions(patient_path, {"original_ridge", UNIFORM, GATED})
    source = load_tcga_predictions(source_path, {"ridge", UNIFORM, GATED}, source=True)
    ridge_fields = ["outer_fold", OBSERVED, PREDICTED, RISK, PREDICTED_RISK]
    if not baselines["ridge"][ridge_fields].equals(patient["original_ridge"][ridge_fields]):
        raise ValueError("The patient-fold files disagree on their shared ridge predictions")
    if not patient[GATED][[OBSERVED, RISK]].equals(source[GATED][[OBSERVED, RISK]]):
        raise ValueError("The patient- and source-fold files disagree on the matched outcomes")

    patient_metrics = {name: score_tcga_model(rows) for name, rows in
                       {**baselines, UNIFORM: patient[UNIFORM], GATED: patient[GATED]}.items()}
    source_metrics = {name: score_tcga_model(rows) for name, rows in source.items()}
    report = {
        "patient_held_out": patient_metrics,
        "source_held_out": source_metrics,
        "patient_held_out_mae_differences": differences(patient_metrics, "patient_mae"),
        "source_held_out_equal_source_mae_differences": differences(source_metrics, "equal_source_mae"),
        "source_held_out_patient_mae_differences": differences(source_metrics, "patient_mae"),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Recalculate selected thesis metrics from held-out predictions.")
    subcommands = parser.add_subparsers(dest="study", required=True)

    camelyon = subcommands.add_parser("camelyon17", help="Matched encoder and adaptation results")
    camelyon.add_argument("lunit", type=Path, help="Lunit cached-feature test predictions.csv")
    camelyon.add_argument("uni2h", type=Path, help="UNI2-h cached-feature test predictions.csv")

    tcga = subcommands.add_parser("tcga-brca", help="Patient-held-out and tissue-source-held-out results")
    tcga.add_argument("baselines", type=Path, help="Patient-fold median and ridge predictions.csv")
    tcga.add_argument("patient", type=Path, help="Patient-fold neural and ridge predictions.csv")
    tcga.add_argument("source", type=Path, help="Source-fold neural and ridge predictions.csv")

    args = parser.parse_args()
    if args.study == "camelyon17":
        report = evaluate_camelyon(args.lunit, args.uni2h)
    else:
        report = evaluate_tcga(args.baselines, args.patient, args.source)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
