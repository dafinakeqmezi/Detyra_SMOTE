# Statistikat e metrikave: pa SMOTE vs me SMOTE

Modeli: Logistic Regression | target: `host_is_superhost` | features: 94 | rreshta: 265
Train/test: 212/53 (stratify, random_state=42) | superhost ne test: 15 nga 53

## 1. Test set

| Metrika | Pa SMOTE | Me SMOTE | Ndryshimi |
|---|---|---|---|
| Accuracy | 0.774 | 0.717 | -0.057 |
| Balanced accuracy | 0.741 | 0.702 | -0.039 |
| Precision (superhost) | 0.588 | 0.500 | -0.088 |
| Recall / Sensitivity (superhost) | 0.667 | 0.667 | +0.000 |
| Specificity (jo superhost) | 0.816 | 0.737 | -0.079 |
| F1 (superhost) | 0.625 | 0.571 | -0.054 |
| Precision (jo superhost) | 0.861 | 0.848 | -0.013 |
| Recall (jo superhost) | 0.816 | 0.737 | -0.079 |
| F1 (jo superhost) | 0.838 | 0.789 | -0.049 |
| F1 macro | 0.731 | 0.680 | -0.051 |
| F1 weighted | 0.778 | 0.727 | -0.050 |
| ROC-AUC | 0.784 | 0.758 | -0.026 |
| PR-AUC (average precision) | 0.573 | 0.512 | -0.061 |
| TN | 31 | 28 |  |
| FP | 7 | 10 |  |
| FN | 5 | 5 |  |
| TP | 10 | 10 |  |

## 2. 5-fold Cross-Validation (scaler + SMOTE brenda cdo fold-i)

| Metrika | Pa SMOTE (mesatarja ± std) | Me SMOTE (mesatarja ± std) | Ndryshimi |
|---|---|---|---|
| Accuracy | 0.789 ± 0.051 | 0.777 ± 0.068 | -0.011 |
| Balanced accuracy | 0.718 ± 0.058 | 0.736 ± 0.078 | +0.018 |
| Precision (superhost) | 0.642 ± 0.111 | 0.596 ± 0.123 | -0.046 |
| Recall (superhost) | 0.560 ± 0.088 | 0.644 ± 0.115 | +0.084 |
| F1 (superhost) | 0.594 ± 0.088 | 0.616 ± 0.111 | +0.022 |
| ROC-AUC | 0.810 ± 0.080 | 0.809 ± 0.081 | -0.002 |
| PR-AUC (average precision) | 0.685 ± 0.105 | 0.685 ± 0.103 | -0.000 |

## 3. Min / max neper fold-e

| Metrika | Pa SMOTE (min - max) | Me SMOTE (min - max) |
|---|---|---|
| Accuracy | 0.698 - 0.849 | 0.698 - 0.868 |
| Balanced accuracy | 0.635 - 0.794 | 0.628 - 0.819 |
| Precision (superhost) | 0.438 - 0.769 | 0.444 - 0.769 |
| Recall (superhost) | 0.467 - 0.667 | 0.467 - 0.800 |
| F1 (superhost) | 0.467 - 0.714 | 0.467 - 0.741 |
| ROC-AUC | 0.690 - 0.909 | 0.690 - 0.907 |
| PR-AUC (average precision) | 0.532 - 0.851 | 0.526 - 0.844 |

## 4. Vlerat per cdo fold

### Pa SMOTE

| Metrika | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Accuracy | 0.698 | 0.811 | 0.774 | 0.811 | 0.849 |
| Balanced accuracy | 0.635 | 0.712 | 0.681 | 0.768 | 0.794 |
| Precision (superhost) | 0.438 | 0.700 | 0.636 | 0.667 | 0.769 |
| Recall (superhost) | 0.500 | 0.500 | 0.467 | 0.667 | 0.667 |
| F1 (superhost) | 0.467 | 0.583 | 0.538 | 0.667 | 0.714 |
| ROC-AUC | 0.690 | 0.883 | 0.758 | 0.812 | 0.909 |
| PR-AUC (average precision) | 0.532 | 0.728 | 0.646 | 0.669 | 0.851 |

### Me SMOTE

| Metrika | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Accuracy | 0.698 | 0.868 | 0.698 | 0.811 | 0.811 |
| Balanced accuracy | 0.658 | 0.819 | 0.628 | 0.808 | 0.768 |
| Precision (superhost) | 0.444 | 0.769 | 0.467 | 0.632 | 0.667 |
| Recall (superhost) | 0.571 | 0.714 | 0.467 | 0.800 | 0.667 |
| F1 (superhost) | 0.500 | 0.741 | 0.467 | 0.706 | 0.667 |
| ROC-AUC | 0.690 | 0.881 | 0.749 | 0.816 | 0.907 |
| PR-AUC (average precision) | 0.526 | 0.728 | 0.655 | 0.672 | 0.844 |

## Shenime

- Recall (superhost) = sa superhost gjen modeli nga te gjithe superhost-et reale.
- Specificity = sa jo-superhost klasifikohen sakte.
- Balanced accuracy = mesatarja e recall-it te dy klasave (me e drejte se accuracy kur klasat jane te pabalancuara).
- ROC-AUC dhe PR-AUC llogariten nga probabilitetet, pra nuk varen nga pragu 0.5.
- Test set ka vetem 53 rreshta, prandaj CV eshte vleresimi me i besueshem.