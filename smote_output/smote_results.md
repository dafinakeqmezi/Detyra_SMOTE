# Rezultatet e SMOTE

- Target: `host_is_superhost` | features: 94 | rreshta: 265
- Train/test: 212/53 (stratify, random_state=42)
- Train para SMOTE: 154 jo superhost / 58 superhost (raporti 2.7:1)
- Train pas SMOTE: 154 / 154 -> 96 rreshta sintetike
- SMOTE u aplikua VETEM mbi train set; test set mbeti origjinal.

## Test set (Logistic Regression)

| Metrika | Pa SMOTE | Me SMOTE |
|---|---|---|
| Precision (superhost) | 0.588 | 0.500 |
| Recall (superhost) | 0.667 | 0.667 |
| F1 (superhost) | 0.625 | 0.571 |

## 5-fold Cross-Validation (scaler + SMOTE brenda cdo fold-i)

| Metrika (superhost) | Pa SMOTE | Me SMOTE |
|---|---|---|
| Recall | 0.560 ± 0.088 | 0.644 ± 0.115 |
| F1 | 0.594 ± 0.088 | 0.616 ± 0.111 |
| Precision | 0.642 ± 0.111 | 0.596 ± 0.123 |

Statistikat e plota te metrikave: `metrikat_statistikat.md` / `.csv`

## Grafiket

- `01_shperndarja_klasave.png` - numri i rreshtave per klase para/pas
- `02_pca_para_pas.png` - train set ne 2D, pikat sintetike me trekendesha
- `03_matrica_konfuzionit.png` - gabimet e modelit pa/me SMOTE
- `04_metrikat.png` - precision, recall, F1 per superhost