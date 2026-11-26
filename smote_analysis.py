"""
Aplikimi i SMOTE dhe vizualizimi para/pas.

Target: host_is_superhost (0 = jo superhost, 1 = superhost) -> e pabalancuar (~72% / 28%)
Shenim: is_luxury NUK u perdor si target sepse eshte rregull deterministik
        (amenity_count > 42.5 dhe price > 127) -> modeli do ta gjente 100%.

Hapat:
 1. Ngarkimi i listings_clean.csv dhe zgjedhja e features
 2. Train/test split (80/20, stratify)
 3. Standardizimi (fit vetem mbi train)
 4. SMOTE vetem mbi train set
 5. Vizualizimet: shperndarja e klasave + PCA 2D para/pas
 6. Modeli pa SMOTE vs me SMOTE (test set + 5-fold CV)

Ekzekutimi:  python smote_analysis.py
Daljet:      smote_output/*.png, smote_output/smote_results.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, accuracy_score, balanced_accuracy_score,
                             roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
OUT = BASE / "smote_output"
OUT.mkdir(exist_ok=True)

TARGET = "host_is_superhost"
CLASS_NAMES = {0: "Jo superhost", 1: "Superhost"}
SEED = 42

# Ngjyrat (paleta e validuar: 3 slotet e para kalojne kontrollin per daltonizem)
C_MAJ, C_MIN, C_SYN = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight",
})

# ---------------------------------------------------------------------------
# 1. Te dhenat
# ---------------------------------------------------------------------------
df = pd.read_csv(BASE / "listings_clean.csv")
features = [c for c in df.select_dtypes("number").columns
            if c not in ("id", TARGET)
            and not c.endswith("_scaled")       # scaling behet ketu, vetem mbi train
            and not c.startswith(("PC_", "outlier_"))]
X, y = df[features], df[TARGET]
print(f"Features: {len(features)} | Klasat ne krejt dataset-in: {y.value_counts().to_dict()}")

# ---------------------------------------------------------------------------
# 2-4. Split -> scaling -> SMOTE (vetem train)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

smote = SMOTE(k_neighbors=5, random_state=SEED)
X_res, y_res = smote.fit_resample(X_train_s, y_train)
n_orig = len(X_train_s)               # imblearn i shton rreshtat sintetike ne fund
is_synth = np.r_[np.zeros(n_orig, bool), np.ones(len(X_res) - n_orig, bool)]

before = y_train.value_counts().sort_index()
after = pd.Series(y_res).value_counts().sort_index()
print(f"Train para SMOTE: {before.to_dict()} | pas SMOTE: {after.to_dict()} "
      f"| sintetike: {is_synth.sum()}")

# ---------------------------------------------------------------------------
# 5a. Grafiku 1: shperndarja e klasave para/pas
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, counts, title in [(axes[0], before, "Para SMOTE"), (axes[1], after, "Pas SMOTE")]:
    labels = [CLASS_NAMES[k] for k in counts.index]
    if title == "Pas SMOTE":
        # superhost = origjinale + sintetike (stacked)
        orig_min = before[1]
        ax.bar(labels, [counts[0], orig_min], color=[C_MAJ, C_MIN], width=0.55)
        ax.bar(labels[1], counts[1] - orig_min, bottom=orig_min + 1.5, color=C_SYN,
               width=0.55)
        ax.text(1, orig_min + (counts[1] - orig_min) / 2, f"+{counts[1] - orig_min}\nsintetike",
                ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(1, orig_min / 2, f"{orig_min}\norigjinale", ha="center", va="center",
                color="white", fontsize=9, fontweight="bold")
    else:
        ax.bar(labels, counts.values, color=[C_MAJ, C_MIN], width=0.55)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 3, f"{v}  ({v / counts.sum():.0%})", ha="center", color=TEXT, fontsize=9)
    ax.set_title(title, loc="left")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel("Numri i rreshtave (train set)")
fig.suptitle(f"Shperndarja e klasave te {TARGET}", x=0.01, y=1.03, ha="left",
             fontweight="bold", color=TEXT)
fig.savefig(OUT / "01_shperndarja_klasave.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 5b. Grafiku 2: PCA 2D para/pas (PCA fit vetem mbi train origjinal)
# ---------------------------------------------------------------------------
pca = PCA(n_components=2, random_state=SEED).fit(X_train_s)
P_res = pca.transform(X_res)
P_orig, y_orig = P_res[~is_synth], y_res[~is_synth]
P_syn = P_res[is_synth]
ev = pca.explained_variance_ratio_

# kufijte e akseve: 1-99 percentili, qe disa pika ekstreme mos ta shtypin grafikun
lo, hi = np.percentile(P_res, [1, 99], axis=0)
pad = (hi - lo) * 0.08
n_hidden = int((~((P_res >= lo - pad) & (P_res <= hi + pad)).all(axis=1)).sum())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
for ax, show_syn, title in [(axes[0], False, "Para SMOTE"), (axes[1], True, "Pas SMOTE")]:
    ax.scatter(*P_orig[y_orig == 0].T, s=22, c=C_MAJ, alpha=0.55, edgecolors="white",
               linewidths=0.5, label=f"{CLASS_NAMES[0]} ({(y_orig == 0).sum()})")
    ax.scatter(*P_orig[y_orig == 1].T, s=26, c=C_MIN, alpha=0.9, edgecolors="white",
               linewidths=0.5, label=f"{CLASS_NAMES[1]} ({(y_orig == 1).sum()})")
    if show_syn:
        ax.scatter(*P_syn.T, s=30, c=C_SYN, marker="^", alpha=0.9, edgecolors="white",
                   linewidths=0.5, label=f"Superhost sintetik ({len(P_syn)})")
    ax.set_title(title, loc="left")
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} e variances)")
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=3, columnspacing=1)
axes[0].set_ylabel(f"PC2 ({ev[1]:.0%} e variances)")
fig.suptitle("Train set ne 2D (PCA): pikat sintetike krijohen mes superhost-eve fqinje",
             x=0.01, y=1.02, ha="left", fontweight="bold", color=TEXT)
fig.text(0.01, -0.08, f"{n_hidden} pika ekstreme jane jashte kufijve te grafikut "
         "(akset: percentili 1-99).", color=TEXT2, fontsize=8.5)
fig.savefig(OUT / "02_pca_para_pas.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Modeli pa SMOTE vs me SMOTE
# ---------------------------------------------------------------------------
def model():
    return LogisticRegression(max_iter=5000, random_state=SEED)

m_base = model().fit(X_train_s, y_train)
m_smote = model().fit(X_res, y_res)

results, cms, test_full = {}, {}, {}
for name, m in [("Pa SMOTE", m_base), ("Me SMOTE", m_smote)]:
    p = m.predict(X_test_s)
    proba = m.predict_proba(X_test_s)[:, 1]
    cms[name] = confusion_matrix(y_test, p)
    tn, fp, fn, tp = cms[name].ravel()
    results[name] = {
        "Accuracy": accuracy_score(y_test, p),
        "Precision (superhost)": precision_score(y_test, p, zero_division=0),
        "Recall (superhost)": recall_score(y_test, p),
        "F1 (superhost)": f1_score(y_test, p),
    }
    test_full[name] = {
        "Accuracy": results[name]["Accuracy"],
        "Balanced accuracy": balanced_accuracy_score(y_test, p),
        "Precision (superhost)": results[name]["Precision (superhost)"],
        "Recall / Sensitivity (superhost)": results[name]["Recall (superhost)"],
        "Specificity (jo superhost)": tn / (tn + fp),
        "F1 (superhost)": results[name]["F1 (superhost)"],
        "Precision (jo superhost)": precision_score(y_test, p, pos_label=0),
        "Recall (jo superhost)": recall_score(y_test, p, pos_label=0),
        "F1 (jo superhost)": f1_score(y_test, p, pos_label=0),
        "F1 macro": f1_score(y_test, p, average="macro"),
        "F1 weighted": f1_score(y_test, p, average="weighted"),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC (average precision)": average_precision_score(y_test, proba),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }

# 5-fold CV: scaler + SMOTE brenda cdo fold-i (pa leakage)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "roc_auc", "average_precision"]
pipes = {
    "Pa SMOTE": Pipeline([("sc", StandardScaler()), ("lr", model())]),
    "Me SMOTE": ImbPipeline([("sc", StandardScaler()),
                             ("sm", SMOTE(random_state=SEED)), ("lr", model())]),
}
cv_res = {n: cross_validate(p, X, y, cv=cv, scoring=scoring) for n, p in pipes.items()}

# Grafiku 3: matricat e konfuzionit
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), gridspec_kw={"wspace": 0.1})
vmax = max(cm.max() for cm in cms.values())
for ax, (name, cm) in zip(axes, cms.items()):
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=13, fontweight="bold",
                color="white" if v > vmax * 0.55 else TEXT)
    ax.set_xticks([0, 1], [CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_yticks([0, 1], [CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_xlabel("Parashikimi"); ax.set_title(name, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("Vlera reale")
axes[1].set_yticklabels([])
fig.suptitle("Matrica e konfuzionit ne test set (Logistic Regression)",
             x=0.01, y=1.03, ha="left", fontweight="bold", color=TEXT)
fig.savefig(OUT / "03_matrica_konfuzionit.png"); plt.close(fig)

# Grafiku 4: metrikat per superhost - test set (majtas) dhe 5-fold CV (djathtas)
metric_names = ["Precision (superhost)", "Recall (superhost)", "F1 (superhost)"]
cv_keys = ["precision", "recall", "f1"]
series = [("Pa SMOTE", "#9c9c9c"), ("Me SMOTE", C_SYN)]
x = np.arange(len(metric_names)); w = 0.36
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, gridspec_kw={"wspace": 0.08})
for k, (name, color) in enumerate(series):
    off = (k - 0.5) * (w + 0.02)
    test_vals = [results[name][m] for m in metric_names]
    cv_mean = [cv_res[name]["test_" + s].mean() for s in cv_keys]
    cv_std = [cv_res[name]["test_" + s].std() for s in cv_keys]
    for ax, vals, err in [(axes[0], test_vals, None), (axes[1], cv_mean, cv_std)]:
        bars = ax.bar(x + off, vals, w, color=color, label=name, yerr=err,
                      error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 3})
        for i, (b, v) in enumerate(zip(bars, vals)):
            top = v + (err[i] if err else 0)
            ax.text(b.get_x() + b.get_width() / 2, top + 0.02, f"{v:.2f}",
                    ha="center", fontsize=9, color=TEXT)
for ax, title in [(axes[0], "Test set (53 rreshta)"),
                  (axes[1], "5-fold Cross-Validation (mesatarja ± std)")]:
    ax.set_xticks(x, [m.replace(" (superhost)", "") for m in metric_names])
    ax.set_ylim(0, 1.05); ax.set_title(title, loc="left")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[0].legend(frameon=False, ncol=2, loc="upper left")
axes[0].set_ylabel("Vlera per klasen superhost")
fig.suptitle("Pa SMOTE vs me SMOTE (Logistic Regression)", x=0.01, y=1.03,
             ha="left", fontweight="bold", color=TEXT)
fig.savefig(OUT / "04_metrikat.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# Raporti
# ---------------------------------------------------------------------------
lines = [
    "# Rezultatet e SMOTE\n",
    f"- Target: `{TARGET}` | features: {len(features)} | rreshta: {len(df)}",
    f"- Train/test: {len(X_train)}/{len(X_test)} (stratify, random_state={SEED})",
    f"- Train para SMOTE: {before[0]} jo superhost / {before[1]} superhost "
    f"(raporti {before[0] / before[1]:.1f}:1)",
    f"- Train pas SMOTE: {after[0]} / {after[1]} -> {is_synth.sum()} rreshta sintetike",
    "- SMOTE u aplikua VETEM mbi train set; test set mbeti origjinal.\n",
    "## Test set (Logistic Regression)\n",
    "| Metrika | Pa SMOTE | Me SMOTE |", "|---|---|---|",
    *[f"| {m} | {results['Pa SMOTE'][m]:.3f} | {results['Me SMOTE'][m]:.3f} |"
      for m in metric_names],
    "\n## 5-fold Cross-Validation (scaler + SMOTE brenda cdo fold-i)\n",
    "| Metrika (superhost) | Pa SMOTE | Me SMOTE |", "|---|---|---|",
    *[f"| {s.capitalize()} | {cv_res['Pa SMOTE']['test_' + s].mean():.3f} "
      f"± {cv_res['Pa SMOTE']['test_' + s].std():.3f} | "
      f"{cv_res['Me SMOTE']['test_' + s].mean():.3f} "
      f"± {cv_res['Me SMOTE']['test_' + s].std():.3f} |"
      for s in ("recall", "f1", "precision")],
    "\nStatistikat e plota te metrikave: `metrikat_statistikat.md` / `.csv`",
    "\n## Grafiket\n",
    "- `01_shperndarja_klasave.png` - numri i rreshtave per klase para/pas",
    "- `02_pca_para_pas.png` - train set ne 2D, pikat sintetike me trekendesha",
    "- `03_matrica_konfuzionit.png` - gabimet e modelit pa/me SMOTE",
    "- `04_metrikat.png` - precision, recall, F1 per superhost",
]
(OUT / "smote_results.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# Statistikat e plota te metrikave -> metrikat_statistikat.md + .csv
# ---------------------------------------------------------------------------
CV_NAMES = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
            "precision": "Precision (superhost)", "recall": "Recall (superhost)",
            "f1": "F1 (superhost)", "roc_auc": "ROC-AUC",
            "average_precision": "PR-AUC (average precision)"}
INT_KEYS = ("TN", "FP", "FN", "TP")

# CSV: nje rresht per cdo (burim, metrike, model)
rows = []
for name in test_full:
    for k, v in test_full[name].items():
        rows.append({"burimi": "test_set", "metrika": k, "modeli": name, "vlera": v})
    for s in scoring:
        vals = cv_res[name]["test_" + s]
        rows.append({"burimi": "cv_5fold", "metrika": CV_NAMES[s], "modeli": name,
                     "mesatarja": vals.mean(), "std": vals.std(), "min": vals.min(),
                     "max": vals.max(), **{f"fold_{i + 1}": v for i, v in enumerate(vals)}})
pd.DataFrame(rows).round(4).to_csv(OUT / "metrikat_statistikat.csv", index=False)

def fmt(k, v):
    return f"{int(v)}" if k in INT_KEYS else f"{v:.3f}"

def diff(k, a, b):
    return "" if k in INT_KEYS else f"{b - a:+.3f}"

md = [
    "# Statistikat e metrikave: pa SMOTE vs me SMOTE\n",
    f"Modeli: Logistic Regression | target: `{TARGET}` | features: {len(features)} | "
    f"rreshta: {len(df)}",
    f"Train/test: {len(X_train)}/{len(X_test)} (stratify, random_state={SEED}) | "
    f"superhost ne test: {int(y_test.sum())} nga {len(y_test)}\n",
    "## 1. Test set\n",
    "| Metrika | Pa SMOTE | Me SMOTE | Ndryshimi |", "|---|---|---|---|",
]
a, b = test_full["Pa SMOTE"], test_full["Me SMOTE"]
md += [f"| {k} | {fmt(k, a[k])} | {fmt(k, b[k])} | {diff(k, a[k], b[k])} |" for k in a]

md += ["\n## 2. 5-fold Cross-Validation (scaler + SMOTE brenda cdo fold-i)\n",
       "| Metrika | Pa SMOTE (mesatarja ± std) | Me SMOTE (mesatarja ± std) | Ndryshimi |",
       "|---|---|---|---|"]
for s in scoring:
    va, vb = cv_res["Pa SMOTE"]["test_" + s], cv_res["Me SMOTE"]["test_" + s]
    md.append(f"| {CV_NAMES[s]} | {va.mean():.3f} ± {va.std():.3f} | "
              f"{vb.mean():.3f} ± {vb.std():.3f} | {vb.mean() - va.mean():+.3f} |")

md += ["\n## 3. Min / max neper fold-e\n",
       "| Metrika | Pa SMOTE (min - max) | Me SMOTE (min - max) |", "|---|---|---|"]
for s in scoring:
    va, vb = cv_res["Pa SMOTE"]["test_" + s], cv_res["Me SMOTE"]["test_" + s]
    md.append(f"| {CV_NAMES[s]} | {va.min():.3f} - {va.max():.3f} | "
              f"{vb.min():.3f} - {vb.max():.3f} |")

md += ["\n## 4. Vlerat per cdo fold\n"]
for name in cv_res:
    md += [f"### {name}\n", "| Metrika | " + " | ".join(f"Fold {i}" for i in range(1, 6)) + " |",
           "|---" * 6 + "|"]
    md += [f"| {CV_NAMES[s]} | " + " | ".join(f"{v:.3f}" for v in cv_res[name]["test_" + s])
           + " |" for s in scoring]
    md.append("")

md += ["## Shenime\n",
       "- Recall (superhost) = sa superhost gjen modeli nga te gjithe superhost-et reale.",
       "- Specificity = sa jo-superhost klasifikohen sakte.",
       "- Balanced accuracy = mesatarja e recall-it te dy klasave (me e drejte se accuracy "
       "kur klasat jane te pabalancuara).",
       "- ROC-AUC dhe PR-AUC llogariten nga probabilitetet, pra nuk varen nga pragu 0.5.",
       "- Test set ka vetem 53 rreshta, prandaj CV eshte vleresimi me i besueshem.",
       ]
(OUT / "metrikat_statistikat.md").write_text("\n".join(md), encoding="utf-8")
print(f"\nU ruajt: {OUT / 'metrikat_statistikat.md'} dhe .csv")
