# Raporti i preprocesimit te permiresuar

Hyrja: `integrated_processed_listings.csv` (270 x 252) -> Dalja: `listings_clean.csv` (265 x 201)

- **Hyrja**: 270 rreshta, 252 kolona
- **Outliers**: U hoqen 5 rreshta me cmim > 958 (3*IQR mbi log-price): [1800.0, 2008.0, 3325.0, 8500.0, 9999.0]
- **Review**: 65 listings pa review: reviews_per_month, reviews_in_reviews_file dhe avg_review_length u vendosen 0 (ishin mbushur me mesatare/mediane). U shtua flag-u has_reviews. review_scores_* mbeten me median, te interpretohen bashke me has_reviews.
- **Datat**: first_review/last_review -> dite deri 2025-06-19 (NaN -> mediana, shih has_reviews). host_since mbulohet nga host_experience_years.
- **Kodimi**: t/f -> 0/1; host_response_time -> ordinal + flag missing; tekstet/licenca/lokacioni -> flag-e dhe numerime.
- **Heqja**: U hoqen 25 kolona raw/URL/tekst, 90 scaled/PCA/binned te vjetra dhe 30 flag-e per-feature outliers.
- **Heqja**: U hoqen 10 kolona konstante: scrape_id, source, neighbourhood_group_cleansed, calendar_updated, has_availability, calculated_host_listings_count_shared_rooms, neighbourhood_group, is_expensive, room_type_Shared room, room_type_Unknown
- **Heqja**: U hoqen 5 kolona identike me nje tjeter: is_superhost_binary, is_instant_bookable_binary, property_type_Room in bed and breakfast, outlier_agreement_count, outlier_confirmed
- **Binning**: price me kuartile; reviews/availability/accommodates me kufij kuptimplote.
- **Scaling/PCA**: 57 kolona numerike u standardizuan (StandardScaler). PCA mbi 92 features (pa kolonat e cmimit) -> 35 komponente per 95.0% te variances.
- **Dalja**: 265 rreshta, 201 kolona -> listings_clean.csv

## Kujdes per modelimin

- Nese `price` eshte target, MOS i perdor si features: `price`, `price_log`, `price_per_person`, `price_binned`, `price_scaled`, `price_log_scaled`, `price_per_person_scaled`.
- `PC_*` jane llogaritur pa kolonat e cmimit, prandaj jane te sigurta per parashikimin e cmimit.
- Scaler-i dhe PCA jane fit-uar mbi krejt dataset-in. Per vleresim te paster, rifit-oji brenda nje sklearn Pipeline vetem mbi train set.
- Dataset-i permban vetem listings me cmim >= 117 (filtrim i trasheguar nga burimi).
- `outlier_*` jane rezultate te analizes se outliers (meta-informacion), jo features.
- Variancia e PCA sipas komponenteve: 0.142, 0.120, 0.085, 0.070, 0.065, 0.057, 0.046, 0.038, 0.035, 0.031, 0.029, 0.021, 0.019, 0.017, 0.017, 0.016, 0.015, 0.014, 0.013, 0.012, 0.012, 0.009, 0.009, 0.009, 0.008, 0.007, 0.006, 0.005, 0.005, 0.005, 0.004, 0.004, 0.004, 0.003, 0.003
