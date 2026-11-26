# Preprocesimi dhe balancimi i klasave me SMOTE (Airbnb listings)

Projekti ka dy pjese:

1. **Preprocesimi**: pastrimi i dataset-it `integrated_processed_listings.csv` dhe krijimi i `listings_clean.csv`.
2. **SMOTE**: balancimi i klases `host_is_superhost` dhe krahasimi i modelit pa SMOTE dhe me SMOTE.

## Struktura

```
detyra_mergim/
├── integrated_processed_listings.csv    
├── preprocess_improved.py              
├── listings_clean.csv                  
├── preprocessing_report.md             
├── smote_analysis.py                  
└── smote_output/
    ├── 01_shperndarja_klasave.png      
    ├── 02_pca_para_pas.png             
    ├── 03_matrica_konfuzionit.png      
    ├── 04_metrikat.png                 
    ├── smote_results.md                
    ├── metrikat_statistikat.md         
    └── metrikat_statistikat.csv        
```

## Instalimi

Nevojitet Python 3.10 ose me i ri.

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib
```

## Ekzekutimi

```bash
python preprocess_improved.py   
python smote_analysis.py        
```

Te dy skriptat perdorin `random_state=42`, prandaj rezultatet dalin njesoj ne cdo ekzekutim.

## 1. Preprocesimi

Detajet jane ne [preprocessing_report.md](preprocessing_report.md). Shkurt:

- **Outliers**: u hoqen 5 listings me cmim ekstrem (mbi 3*IQR te log-price, p.sh. 9999).
- **Review**: 65 listings pa review merrnin mesatare te rreme. Tani marrin 0 dhe kane flag-un `has_reviews`.
- **Datat**: u kthyen ne numer ditesh.
- **Kodimi**: vlerat t/f u kthyen ne 0/1, `host_response_time` u kodua si ordinal, tekstet u kthyen ne flag-e.
- **Heqja e kolonave**: u hoqen kolonat raw/URL, kolonat konstante (10), kolonat identike (5) dhe kolonat e vjetra scaled/PCA.
- **Scaling dhe PCA**: 57 kolona u standardizuan. PCA ruan 95% te variances me 35 komponente, pa kolonat e cmimit.

## 2. SMOTE

**Target**: `host_is_superhost`, me klasa te pabalancuara (rreth 73% jo superhost dhe 27% superhost).

Hapat:

1. Train/test split 80/20 me stratify (212 / 53 rreshta).
2. StandardScaler i fit-uar vetem mbi train.
3. SMOTE (`k_neighbors=5`) vetem mbi train set. Test set mbetet origjinal.
4. Logistic Regression pa SMOTE dhe me SMOTE.
5. Vleresimi ne test set dhe me 5-fold Cross-Validation. Ne CV, scaler-i dhe SMOTE aplikohen brenda cdo fold-i (`imblearn.Pipeline`), qe te mos kete data leakage.

Klasat ne train set:

| | Jo superhost | Superhost |
|---|---|---|
| Para SMOTE | 154 | 58 |
| Pas SMOTE | 154 | 154 (58 origjinale + 96 sintetike) |

![Shperndarja e klasave](smote_output/01_shperndarja_klasave.png)

![PCA para dhe pas SMOTE](smote_output/02_pca_para_pas.png)

## Rezultatet

### 5-fold Cross-Validation (vleresimi kryesor)

| Metrika | Pa SMOTE | Me SMOTE | Ndryshimi |
|---|---|---|---|
| Accuracy | 0.789 ± 0.051 | 0.777 ± 0.068 | -0.011 |
| Balanced accuracy | 0.718 ± 0.058 | 0.736 ± 0.078 | +0.018 |
| Precision (superhost) | 0.642 ± 0.111 | 0.596 ± 0.123 | -0.046 |
| Recall (superhost) | 0.560 ± 0.088 | 0.644 ± 0.115 | +0.084 |
| F1 (superhost) | 0.594 ± 0.088 | 0.616 ± 0.111 | +0.022 |
| ROC-AUC | 0.810 ± 0.080 | 0.809 ± 0.081 | -0.002 |
| PR-AUC | 0.685 ± 0.105 | 0.685 ± 0.103 | -0.000 |

### Test set (53 rreshta, prej tyre 15 superhost)

| Metrika | Pa SMOTE | Me SMOTE |
|---|---|---|
| Accuracy | 0.774 | 0.717 |
| Precision (superhost) | 0.588 | 0.500 |
| Recall (superhost) | 0.667 | 0.667 |
| F1 (superhost) | 0.625 | 0.571 |
| ROC-AUC | 0.784 | 0.758 |

![Matrica e konfuzionit](smote_output/03_matrica_konfuzionit.png)

![Metrikat](smote_output/04_metrikat.png)

Te gjitha metrikat, edhe vlerat per cdo fold, jane ne [smote_output/metrikat_statistikat.md](smote_output/metrikat_statistikat.md).

## Perfundimi

- **SMOTE rrit recall-in per superhost** nga 0.56 ne 0.64 ne CV. Modeli gjen me shume superhost.
- **Precision bie** nga 0.64 ne 0.60. Modeli jep me shume alarme te rreme.
- **ROC-AUC dhe PR-AUC nuk ndryshojne.** SMOTE nuk e ben modelin me te mire ne dallimin e klasave. Ai vetem e zhvendos pragun e vendimit drejt klases superhost.
- **Ne test set SMOTE del pak me keq**, por test set ka vetem 15 superhost dhe nje rresht e ndryshon shume metriken. CV eshte vleresimi me i besueshem.
- **Devijimi standard** (±0.09 deri ±0.12) eshte me i madh se ndryshimet mes modeleve, prandaj perfitimi nga SMOTE eshte i vogel me kaq pak te dhena.

**Rekomandimi**: perdor SMOTE kur eshte me e rendesishme te mos humbasesh superhost (recall). Kur ke nevoje per parashikime te sakta (precision), perdor modelin pa SMOTE.

## Kufizimet

- Dataset-i eshte i vogel: 265 rreshta, prej tyre rreth 73 superhost.
- Dataset-i ka vetem listings me cmim >= 117, sepse burimi ishte filtruar keshtu.
- `is_luxury` nuk u perdor si target, sepse eshte rregull deterministik (`amenity_count > 42.5` dhe `price > 127`).
