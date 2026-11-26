"""
Permiresimi i preprocesimit per integrated_processed_listings.csv

Hyrja : integrated_processed_listings.csv   (nuk ndryshohet)
Dalja : listings_clean.csv                  (dataset-i i permiresuar)
        preprocessing_report.md             (cka u ndryshua dhe pse)

Ekzekutimi:  python preprocess_improved.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
SRC = BASE / "integrated_processed_listings.csv"
OUT = BASE / "listings_clean.csv"
REPORT = BASE / "preprocessing_report.md"

PCA_VARIANCE = 0.95  # sa varianc duhet te mbajne komponentet PCA
PRICE_IQR_K = 3.0    # 3*IQR mbi log(price) = vetem outliers ekstreme

log = []  # rreshtat e raportit


def note(section, text):
    log.append((section, text))
    print(f"[{section}] {text}")


df = pd.read_csv(SRC)
n0, c0 = df.shape
note("Hyrja", f"{n0} rreshta, {c0} kolona")
REF_DATE = pd.to_datetime(df["last_scraped"].iloc[0])

# ---------------------------------------------------------------------------
# 1. Outliers ekstreme te cmimit (9999 eshte placeholder, jo cmim real)
# ---------------------------------------------------------------------------
log_price = np.log(df["price"])
q1, q3 = log_price.quantile([0.25, 0.75])
upper = q3 + PRICE_IQR_K * (q3 - q1)
bad = log_price > upper
note("Outliers", f"U hoqen {bad.sum()} rreshta me cmim > {np.exp(upper):.0f} "
                 f"(3*IQR mbi log-price): {sorted(df.loc[bad, 'price'].tolist())}")
df = df.loc[~bad].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2. Imputimi i rreme i review-ve -> vlera te sakta + flag
# ---------------------------------------------------------------------------
df = df.rename(columns={"number_of_reviews_x": "number_of_reviews",
                        "number_of_reviews_y": "reviews_in_reviews_file",
                        "neighbourhood_y": "neighbourhood_reviews_file"})
no_rev = df["number_of_reviews"] == 0
df["has_reviews"] = (~no_rev).astype(int)
df.loc[no_rev, "reviews_per_month"] = 0.0
df.loc[no_rev, "reviews_in_reviews_file"] = 0.0
df.loc[no_rev, "avg_review_length"] = 0.0
note("Review", f"{no_rev.sum()} listings pa review: reviews_per_month, "
               "reviews_in_reviews_file dhe avg_review_length u vendosen 0 "
               "(ishin mbushur me mesatare/mediane). U shtua flag-u has_reviews. "
               "review_scores_* mbeten me median, te interpretohen bashke me has_reviews.")

# ---------------------------------------------------------------------------
# 3. Datat -> numra (dite deri te data e scrape-it)
# ---------------------------------------------------------------------------
for col, new in [("first_review", "days_since_first_review"),
                 ("last_review", "days_since_last_review")]:
    days = (REF_DATE - pd.to_datetime(df[col])).dt.days
    df[new] = days.fillna(days.median())
note("Datat", f"first_review/last_review -> dite deri {REF_DATE.date()} "
              "(NaN -> mediana, shih has_reviews). host_since mbulohet nga host_experience_years.")

# ---------------------------------------------------------------------------
# 4. Kolona kategorike/tekst -> features numerike
# ---------------------------------------------------------------------------
for col in ["host_has_profile_pic", "host_identity_verified", "has_availability"]:
    df[col] = df[col].map({"t": 1, "f": 0})
df["has_availability"] = df["has_availability"].fillna(1).astype(int)

rt_order = {"within an hour": 0, "within a few hours": 1,
            "within a day": 2, "a few days or more": 3}
df["host_response_time_missing"] = df["host_response_time"].isna().astype(int)
df["host_response_time_ord"] = (df["host_response_time"].map(rt_order)
                                .fillna(df["host_response_time"].map(rt_order).median())
                                .astype(int))

df["has_description"] = df["description"].notna().astype(int)
df["description_words"] = df["description"].fillna("").str.split().str.len()
df["has_neighborhood_overview"] = df["neighborhood_overview"].notna().astype(int)
df["has_host_about"] = df["host_about"].notna().astype(int)
df["has_license"] = df["license"].notna().astype(int)
df["host_is_local"] = df["host_location"].fillna("").str.contains(
    "Naples|Napoli|Campania", case=False).astype(int)
df["host_verifications_count"] = df["host_verifications"].fillna("").str.count("'") // 2
df["bath_is_shared"] = df["bathrooms_text"].fillna("").str.contains(
    "shared", case=False).astype(int)
note("Kodimi", "t/f -> 0/1; host_response_time -> ordinal + flag missing; "
               "tekstet/licenca/lokacioni -> flag-e dhe numerime.")

# ---------------------------------------------------------------------------
# 5. Heqja e kolonave te panevojshme
# ---------------------------------------------------------------------------
drop_raw = [
    # URL / ID / PII
    "listing_url", "picture_url", "host_url", "host_thumbnail_url",
    "host_picture_url", "host_id", "host_name", "name",
    # tekst i lire (u zevendesua me flag-e)
    "description", "neighborhood_overview", "host_about", "license",
    "host_location", "host_verifications", "bathrooms_text", "amenities",
    "host_response_time",
    # data (u kthyen ne numra)
    "host_since", "first_review", "last_review", "last_scraped",
    "calendar_last_scraped",
    # te dyfishta / pothuajse krejt NaN
    "host_neighbourhood",          # 267/270 NaN
    "neighbourhood_x",             # 155 NaN, e njejte me neighbourhood_cleansed
    "neighbourhood_reviews_file",  # identike me neighbourhood_cleansed
]
# scaled/PCA/bins e vjetra jane llogaritur me outliers brenda -> rillogariten
old_derived = [c for c in df if c.endswith("_scaled") or c.startswith("PC_")
               or c.endswith("_binned")]
# flag-et per-feature te outliers (permbledhja mbetet ne outlier_score/type/confirmed)
old_flags = [c for c in df if c.startswith(("outlier_iqr_", "outlier_zscore_"))]
df = df.drop(columns=drop_raw + old_derived + old_flags)
note("Heqja", f"U hoqen {len(drop_raw)} kolona raw/URL/tekst, {len(old_derived)} "
              f"scaled/PCA/binned te vjetra dhe {len(old_flags)} flag-e per-feature outliers.")

const = [c for c in df if df[c].nunique(dropna=False) <= 1]
df = df.drop(columns=const)
note("Heqja", f"U hoqen {len(const)} kolona konstante: {', '.join(const)}")

# bool -> int (one-hot dhe flag-et)
bool_cols = df.select_dtypes("bool").columns
df[bool_cols] = df[bool_cols].astype(int)

# kolona identike me nje tjeter (p.sh. is_superhost_binary == host_is_superhost)
dupe_cols = df.columns[df.T.duplicated()].tolist()
df = df.drop(columns=dupe_cols)
note("Heqja", f"U hoqen {len(dupe_cols)} kolona identike me nje tjeter: {', '.join(dupe_cols)}")

# ---------------------------------------------------------------------------
# 6. Binning i ri (bins e vjetra kishin 1-2 kategori dominuese)
# ---------------------------------------------------------------------------
df["price_binned"] = pd.qcut(df["price"], 4, labels=["Low", "Medium", "High", "Very High"])
df["number_of_reviews_binned"] = pd.cut(df["number_of_reviews"], [-1, 0, 10, 50, np.inf],
                                        labels=["Zero", "Few", "Some", "Many"])
df["availability_365_binned"] = pd.cut(df["availability_365"], [-1, 90, 180, 270, 365],
                                       labels=["Low", "Medium", "High", "Very High"])
df["accommodates_binned"] = pd.cut(df["accommodates"], [0, 2, 4, 6, np.inf],
                                   labels=["Small", "Medium", "Large", "Extra Large"])
note("Binning", "price me kuartile; reviews/availability/accommodates me kufij kuptimplote.")

# ---------------------------------------------------------------------------
# 7. Standardizimi + PCA (rillogaritur pa outliers ekstreme)
# ---------------------------------------------------------------------------
# kolonat qe rrjedhin nga cmimi -> nuk futen ne PCA (leakage nese price eshte target)
PRICE_DERIVED = ["price", "price_log", "price_per_person"]
# kolonat e analizes se outliers jane meta-informacion, jo features
OUTLIER_META = [c for c in df if c.startswith("outlier_")]
ID_COLS = ["id"]

numeric = df.select_dtypes("number").columns
binary = [c for c in numeric if set(df[c].dropna().unique()) <= {0, 1}]
continuous = [c for c in numeric
              if c not in binary + ID_COLS + OUTLIER_META]

scaler = StandardScaler()
scaled = pd.DataFrame(scaler.fit_transform(df[continuous]),
                      columns=[f"{c}_scaled" for c in continuous], index=df.index)

pca_input_cols = [f"{c}_scaled" for c in continuous if c not in PRICE_DERIVED]
pca_input = pd.concat([scaled[pca_input_cols],
                       df[[c for c in binary if c not in OUTLIER_META]]], axis=1)
pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=42)
pcs = pca.fit_transform(pca_input)
pc_df = pd.DataFrame(pcs, columns=[f"PC_{i+1}" for i in range(pcs.shape[1])], index=df.index)
note("Scaling/PCA", f"{len(continuous)} kolona numerike u standardizuan (StandardScaler). "
                    f"PCA mbi {pca_input.shape[1]} features (pa kolonat e cmimit) -> "
                    f"{pcs.shape[1]} komponente per {pca.explained_variance_ratio_.sum():.1%} te variances.")

df = pd.concat([df, scaled, pc_df], axis=1)

# ---------------------------------------------------------------------------
# 8. Kontrollet finale + ruajtja
# ---------------------------------------------------------------------------
num_na = df.select_dtypes("number").isna().sum().sum()
assert num_na == 0, f"Ka ende {num_na} NaN numerike"
assert df["id"].is_unique
df.to_csv(OUT, index=False)
note("Dalja", f"{df.shape[0]} rreshta, {df.shape[1]} kolona -> {OUT.name}")

leakage = PRICE_DERIVED + ["price_binned"] + [f"{c}_scaled" for c in PRICE_DERIVED]

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("# Raporti i preprocesimit te permiresuar\n\n")
    f.write(f"Hyrja: `{SRC.name}` ({n0} x {c0}) -> Dalja: `{OUT.name}` "
            f"({df.shape[0]} x {df.shape[1]})\n\n")
    for section, text in log:
        f.write(f"- **{section}**: {text}\n")
    f.write("\n## Kujdes per modelimin\n\n")
    f.write("- Nese `price` eshte target, MOS i perdor si features: "
            + ", ".join(f"`{c}`" for c in leakage) + ".\n")
    f.write("- `PC_*` jane llogaritur pa kolonat e cmimit, prandaj jane te sigurta per parashikimin e cmimit.\n")
    f.write("- Scaler-i dhe PCA jane fit-uar mbi krejt dataset-in. Per vleresim te paster, "
            "rifit-oji brenda nje sklearn Pipeline vetem mbi train set.\n")
    f.write("- Dataset-i permban vetem listings me cmim >= 117 (filtrim i trasheguar nga burimi).\n")
    f.write("- `outlier_*` jane rezultate te analizes se outliers (meta-informacion), jo features.\n")
    f.write("- Variancia e PCA sipas komponenteve: "
            + ", ".join(f"{v:.3f}" for v in pca.explained_variance_ratio_) + "\n")
note("Dalja", f"Raporti -> {REPORT.name}")
