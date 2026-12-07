# Breast Cancer Histopathology

The CAMELYON17 experiments detect metastases in lymph-node slides. The TCGA-BRCA experiments estimate a published gene-expression target from breast tumor slides.

| File | Contents |
| --- | --- |
| `camelyon_models.py` | Gated attention and mean-pooled logistic regression |
| `fewshot_feature_adapters.py` | Classifier updates and feature adaptation using local labels |
| `active_learning.py` | Random, entropy-based, and hybrid label selection |
| `tcga_models.py` | Regression baselines, uniform pooling, and gated attention |
| `evaluate_saved_predictions.py` | Evaluation metrics for both datasets |

## Evaluate saved predictions

The commands below require prediction CSVs supplied separately. The model and training functions use cached patch features and require PyTorch.

```bash
python -m pip install numpy pandas scipy scikit-learn
python evaluate_saved_predictions.py camelyon17 LUNIT.csv UNI2H.csv
python evaluate_saved_predictions.py tcga-brca BASELINES.csv PATIENT_FOLDS.csv SOURCE_FOLDS.csv
```

[CAMELYON17 data](https://camelyon17.grand-challenge.org/Data/) · [UNI2-h features](https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/tree/1fdc2c03702f410cb635de68f1f842873e9eec6f) · [Published gene-expression targets](https://doi.org/10.1038/s41523-023-00530-5)