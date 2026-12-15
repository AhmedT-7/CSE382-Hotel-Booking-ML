# Task C: Clustering and Booking Segmentation

**Member 5: Ali Amr (GitHub: ali4mr)**

Code: `src/clustering.py`, `src/clustering_plots.py` · Results: `outputs/clustering/` · Model: `artifacts/clustering/final_segmenter.joblib` (generated locally, not committed)

## 1. Summary

Three clustering algorithms were compared, each in a baseline configuration and after a systematic grid search: K-Means, Agglomerative Hierarchical Clustering and a Gaussian Mixture Model (GMM). Every algorithm improved after tuning. The selected segmentation is **K-Means with k = 8**: it has the best Silhouette and Davies–Bouldin scores of the tuned models and is highly stable (ARI 0.96 across re-fits). It divides the 79,163 bookings into eight interpretable segments, from last-minute business travellers to non-refundable group blocks.

ADR and IsCanceled were never used to form, tune or select the clusters. They are attached afterwards only to describe the segments, and the segments still separate them clearly: cancellation ranges from 14% to 100% across segments.

## 2. Analysis point and data

- **Analysis point:** booking time. Segments use only information available when the reservation is made.
- **Data:** the shared `clean_data` with zero-guest bookings removed (167 rows), leaving **79,163 bookings**. Duplicate rows are kept, following the team's EDA decision.
- **No train/test split:** clustering has no target to predict, so there is nothing to hold out. Quality is judged with internal metrics and stability instead.
- **Sampling:** K-Means and the GMM use all bookings. Agglomerative clustering stores every pairwise distance (about 3.1 billion pairs for the full data), so it is fitted on a random sample of **5,000 bookings** (seed 42).

## 3. Features and preprocessing

### 3.1 Selected features

| Feature | Why it is valid at booking time | Transformation |
|---|---|---|
| LeadTime | Known when the booking is made | log(1 + x), standard scaling |
| StaysInWeekendNights, StaysInWeekNights | Requested stay | log(1 + x), standard scaling |
| Adults | Party size | log(1 + x), standard scaling |
| IsRepeatedGuest | Guest history before this booking | 0/1 flag |
| HasKids (Children + Babies > 0) | Party composition | 0/1 flag |
| HasPreviousCancellation, HasPreviousBooking | Guest history before this booking | 0/1 flags |
| MarketSegment, DistributionChannel, CustomerType, DepositType, Meal | Booking terms agreed at booking | One-hot encoding |

After encoding there are 32 features. Scaling is required because all three algorithms use distances or variances; without it LeadTime (0–629 days) would dominate. Feature derivation, encoding and scaling are saved inside one pipeline with the model, so new bookings are processed exactly like the training data.

### 3.2 Correction to the Milestone 1 representation

Milestone 1 standard-scaled raw counts. This turned rare values into extreme coordinates: a booking with 10 children sat **25.8 standard deviations** from the mean, a 41-night stay 22.2, and a guest with many previous bookings 17.0. These few bookings controlled the cluster geometry, so the "best" splits isolated a 2.6% group of repeat guests, and some linkages isolated groups of almost 0% of bookings.

The fix: counts are log-transformed before scaling, and rare counts become 0/1 flags on the same scale as the one-hot columns. The largest coordinate is now **5.7** standard deviations, and the smallest K-Means cluster at k = 4 rose from 2.6% to about 15% of bookings. All Milestone 2 results use this corrected representation.

## 4. Leakage audit

Clustering leaks when a feature encodes an outcome, so the clusters "discover" an answer that was effectively supplied.

| Excluded feature | Reason |
|---|---|
| IsCanceled, ReservationStatus | Final outcome of the booking |
| ReservationStatusDate | Recorded after the outcome |
| ADR | Regression target and settled price |
| AssignedRoomType | Known only at check-in |
| BookingChanges, DaysInWaitingList | Accumulate after the booking is made |
| TotalOfSpecialRequests, RequiredCarParkingSpaces | Can change after the booking is made |
| Country | Often confirmed at check-in; 166 levels would dominate distances |
| Agent, Company | Anonymised IDs with over 200 levels; Company is about 95% missing |
| ArrivalDate (year, month, week, day) | Calendar position rather than booking behaviour |
| ReservedRoomType | Anonymised room codes that cannot be interpreted |

- **No labels in tuning:** every selection criterion (Silhouette, cluster size, stability) is computed from the booking features only.
- **Post-hoc description only:** ADR and IsCanceled are attached after the final model is fixed (`profile_segments`), purely to describe the segments.

### 4.1 DepositType check

DepositType is agreed when the booking is made, so it is a valid booking-time input. However, 99.8% of "Non Refund" bookings in the data were cancelled, and Segment 4 is 99.6% non-refundable with a 100% cancellation rate. To test whether DepositType is doing the work of an outcome, the final configuration (K-Means, k = 8) was refitted without it (`python src/clustering.py --deposit-check`, results in `outputs/clustering/deposit_type_check.csv`):

| Inputs | Silhouette | Davies–Bouldin | Stability ARI | Agreement with final segments (ARI) | Segment cancel rates |
|---|---|---|---|---|---|
| With DepositType (final) | **0.190** | **1.66** | **0.96** | 1.00 | 14% – 100% |
| Without DepositType | 0.176 | 1.79 | 0.73 | 0.77 | 14% – 62% |

Without DepositType every quality measure is worse, and stability falls to 0.73, below the 0.90 bar used for selection, so that segmentation would itself be rejected. The cancellation pattern does not depend on DepositType: the segments still range from 14% to 62% cancelled, and a segment of far-ahead group bookings (median lead time 193 days, about half Groups) still forms with the highest cancellation rate. DepositType sharpens a pattern already present in lead time and market segment rather than creating it. It is therefore kept, consistent with the classification task, which also keeps DepositType after the same check. The near-certain cancellation of non-refundable bookings is reported as a property of the H2 data, not used as an input.

## 5. Algorithms, baselines and search spaces

**DBSCAN was considered and rejected.** On the evaluation sample it produced either 65–96 tiny clusters with 23–48% of bookings labelled noise (eps 0.5–1.0), or one cluster holding 73–79% of bookings (eps 1.5–2.0). The many one-hot columns and duplicate rows give this data uneven density, which DBSCAN cannot handle, so the GMM was chosen as the third algorithm.

**Baselines** use k = 4 (the Milestone 1 choice) with every other parameter at the scikit-learn default.

**Tuning technique: grid search.** Every combination in each search space is fitted and scored (162 configurations in total). Scikit-learn's `GridSearchCV` was not used because it scores settings against true labels, which clustering does not have; each configuration is instead scored with internal metrics and stability.

| Algorithm | Baseline | Search space (all combinations) |
|---|---|---|
| K-Means | k = 4, init k-means++, n_init 1 (default) | k 2–10 × init {k-means++, random} × n_init {1, 10}: 36 |
| Agglomerative | k = 4, Ward linkage, Euclidean (default) | k 2–10 × {Ward/Euclidean} ∪ {average, complete, single} × {Euclidean, Manhattan, cosine}: 90 |
| GMM | k = 4, full covariance (default) | k 2–10 × covariance {full, tied, diag, spherical}: 36 |

## 6. Evaluation protocol and selection rule

All configurations of all three algorithms are scored on the **same 5,000-booking evaluation sample** (seed 42), in the same encoded feature space. Metrics: Silhouette (higher is better), Davies–Bouldin (lower is better) and Calinski–Harabasz (higher is better); K-Means inertia and GMM BIC are also recorded.

**Stability:** each configuration is re-fitted 10 times on resampled data (K-Means and GMM on a random half of the bookings with a new seed; agglomerative clustering on a different 5,000-booking sample, with labels transferred by nearest neighbour). Agreement with the original labels is measured with the Adjusted Rand Index (ARI; 1 = identical, 0 = random).

**Selection rule (identical for all three algorithms):** maximise Silhouette among configurations that:

1. **have at least 3 clusters.** k = 2 has the highest K-Means Silhouette (0.208) but only separates last-minute from advance bookings, which LeadTime alone already does;
2. **give every cluster at least 5% of bookings,** which removes configurations that isolate a handful of unusual bookings;
3. **reach a mean stability ARI of at least 0.90,** the "excellent agreement" level for ARI (Steinley, 2004). If no configuration of an algorithm reaches it, the most stable eligible configuration is taken.

The stability condition matters: K-Means at k = 9 has a higher Silhouette (0.196) than the selected k = 8 (0.190), but its stability is only 0.86, so a re-fit regroups a noticeable share of bookings. k = 9 is rejected.

## 7. Results: baseline vs tuned

Scores on the common 5,000-booking evaluation sample; stability is the mean ARI over 10 re-fits.

| Algorithm | Configuration | Parameters | Silhouette | Davies–Bouldin | k | Cluster sizes | Stability |
|---|---|---|---|---|---|---|---|
| K-Means | Baseline | k=4, k-means++, n_init 1 | 0.170 | 1.79 | 4 | 16%–35% | 0.82 |
| K-Means | **Tuned** | k=8, k-means++, n_init 10 | **0.190** | **1.66** | 8 | 8%–24% | **0.96** |
| Agglomerative | Baseline | k=4, Ward, Euclidean | 0.163 | 1.95 | 4 | 13%–37% | 0.56 |
| Agglomerative | **Tuned** | k=3, average, cosine | **0.171** | **1.80** | 3 | 5%–74% | **0.80** |
| GMM | Baseline | k=4, full covariance | 0.081 | 2.66 | 4 | 7%–57% | 0.60 |
| GMM | **Tuned** | k=3, spherical | **0.138** | **1.99** | 3 | 30%–36% | **0.93** |

Every algorithm improved on Silhouette, Davies–Bouldin and stability after tuning. Each configuration fits in a few seconds or less.

### 7.1 K-Means

Of 36 configurations, 29 met the size conditions and 10 reached the stability bar. With a single initialisation (the library default) no configuration was stable (mean ARI 0.66); with 10 restarts k = 3–5 became almost perfectly stable (ARI 0.99) and some k = 6–8 variants passed 0.90. Among the stable configurations, k = 8 with k-means++ has the best Silhouette. The inertia curve has no sharp elbow, consistent with overlapping, gradual segments.

![K-Means search](../outputs/clustering/kmeans_selection.png)

### 7.2 Agglomerative clustering

Of 90 configurations, only 10 met the size conditions. Average, complete and single linkage with Euclidean or Manhattan distance repeatedly produced one giant cluster plus tiny ones; their high Silhouette values (up to 0.47) come from isolating unusual bookings, which the 5% rule excludes. No configuration reached 0.90 stability, as expected when each re-fit uses a different sample, so the most stable eligible configuration was taken: average linkage with cosine distance, k = 3 (ARI 0.80), which also has the highest eligible Silhouette.

![Agglomerative search](../outputs/clustering/agglomerative_selection.png)

![Dendrograms](../outputs/clustering/agglomerative_dendrograms.png)

### 7.3 Gaussian Mixture Model

Only spherical covariance at k = 3 reached the stability bar (ARI 0.93). BIC was recorded but not used for selection: for full, tied and diagonal covariance it is negative in the millions and keeps falling as k grows, because the 0/1 columns allow near-zero variances and therefore extremely high likelihoods. On this data BIC rewards degenerate fits, so the same Silhouette-based rule was applied.

![GMM search](../outputs/clustering/gmm_selection.png)

### 7.4 Two-dimensional view

![Baseline vs tuned in PCA space](../outputs/clustering/pca_baseline_vs_tuned.png)

## 8. Final model

**K-Means, k = 8 (k-means++, 10 restarts).** Among the tuned models it has the highest Silhouette (0.190), the lowest Davies–Bouldin (1.66), far higher stability than agglomerative clustering (0.96 vs 0.80) and balanced clusters (8%–24%). It also uses all bookings and assigns new bookings directly (nearest centre), which the application needs. Refitted on all 79,163 bookings: Silhouette 0.186 (20,000-booking sample), Davies–Bouldin 1.66, Calinski–Harabasz 11,234, matching the evaluation-sample scores.

## 9. Segment interpretation

Segments are numbered from largest to smallest. Median ADR and cancellation rate are post-hoc descriptions only.

| # | Segment | Share | Defining characteristics | Median ADR | Cancel rate |
|---|---|---|---|---|---|
| 0 | Online leisure, longer stays | 24% | Weekday plus weekend stays (about 5 nights), couples, 74% Online TA, booked about 3 months ahead | 105 | 38% |
| 1 | Weekday-only online stays | 16% | No weekend nights, 2.6 weekday nights, 84% Online TA | 115 | 39% |
| 2 | Weekend breaks | 12% | 1.6 weekend nights, few weekday nights; mix of online, group and party bookings | 100 | 40% |
| 3 | Solo travellers booked through agents | 12% | One adult, booked about 3 months ahead, mostly offline agents and groups, 25% non-refundable | 91 | 46% |
| 4 | Non-refundable group blocks | 11% | Booked about 8 months ahead (median 253 days), 68% Groups, 99.6% non-refundable | 80 | 100% |
| 5 | Tour-operator party bookings | 9% | 97% Transient-Party customers via offline agents and groups, booked about 5 months ahead | 99 | 31% |
| 6 | Last-minute couples | 8% | Booked 2 days ahead (median), short stays | 110 | 14% |
| 7 | Last-minute solo business travellers | 8% | One adult, booked 5 days ahead, 30% Corporate, 19% repeat guests | 88 | 16% |

![Segment profiles](../outputs/clustering/final_segment_profiles.png)

**Insights.**

- The segments separate cancellation behaviour although cancellation was never an input: 14–16% for the last-minute segments (6 and 7) up to 100% for the non-refundable group blocks (4).
- Lead time and deposit terms matter most: the last-minute segments cancel least, while the segment booked furthest ahead with non-refundable deposits cancels most. Across the dataset, 99.8% of non-refundable bookings were cancelled, which suggests block reservations by agents and groups that are released rather than individual paid stays (see Section 4.1).
- Price also differs by segment: weekday online stays pay the most (median 115) and group blocks the least (80).

![Final segments](../outputs/clustering/final_segments_pca.png)

## 10. Limitations

- Silhouette values of 0.14–0.19 show that the segments overlap; they are gradual groups rather than sharply separated clusters. Stability and interpretability support the result, but the boundaries are soft.
- Agglomerative clustering is limited to a 5,000-booking sample, and its stability estimate includes sampling variation, so it is not perfectly comparable with the full-data algorithms.
- The 5% minimum cluster size and the 0.90 stability bar are judgement calls, fixed before selection and applied identically to every algorithm.
- Segment 4 depends on DepositType, which is valid at booking time but tied to a strong data property (Section 4.1).

## 11. Reproduction and use in the application

| Command | What it does |
|---|---|
| `python src/clustering.py` | Full run: 3 baselines, 162 searched configurations, final model, DepositType check, all tables and figures (about 8 minutes) |
| `python src/clustering.py --algorithm kmeans` | Runs one algorithm only (`kmeans`, `agglomerative` or `gmm`) |
| `python src/clustering.py --deposit-check` | Reruns only the DepositType check (under 30 seconds) |
| `python src/clustering.py --no-plots` | Skips the figures |

All randomness is fixed with seed 42; two full runs produced identical result tables. The application assigns a booking to a segment with `assign_segments(bookings)` from `src/clustering.py`, using the 14 raw booking fields. For example, a non-refundable group booking made 260 days ahead is assigned to Segment 4, and a last-minute repeat corporate guest to Segment 7.
