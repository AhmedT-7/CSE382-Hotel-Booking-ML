# Task C: Clustering and Booking Segmentation

**Member 5: Ali Amr (GitHub: ali4mr)**

Code: `src/clustering.py`, `src/clustering_plots.py` · Results: `outputs/clustering/` · Model: `artifacts/clustering/final_segmenter.joblib` (generated locally, not committed)

## 1. Summary

Three clustering algorithms were compared, each in a baseline configuration and after a systematic grid search: K-Means, Agglomerative Hierarchical Clustering and a Gaussian Mixture Model (GMM). Every algorithm improved after tuning. The selected segmentation is **K-Means with k = 6**: it has the best Silhouette of all tuned models (0.197) and is stable (ARI 0.92 across re-fits). It divides the 79,163 bookings into six interpretable segments, from last-minute business travellers to weekday stays booked months ahead.

ADR and IsCanceled were never used to form, tune or select the clusters. They are attached afterwards only to describe the segments, and the segments still separate them: cancellation ranges from 16% to 53% across segments.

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
| MarketSegment, DistributionChannel, CustomerType, Meal | Booking terms chosen at booking | One-hot encoding |

After encoding there are 29 features. Scaling is required because all three algorithms use distances or variances; without it LeadTime (0–629 days) would dominate. Feature derivation, encoding and scaling are saved inside one pipeline with the model, so new bookings are processed exactly like the training data.

### 3.2 Correction to the Milestone 1 representation

Milestone 1 standard-scaled raw counts. This turned rare values into extreme coordinates: a booking with 10 children sat **25.8 standard deviations** from the mean, a 41-night stay 22.2, and a guest with many previous bookings 17.0. These few bookings controlled the cluster geometry, so the "best" splits isolated a 2.6% group of repeat guests, and some linkages isolated groups of almost 0% of bookings.

The fix: counts are log-transformed before scaling, and rare counts become 0/1 flags on the same scale as the one-hot columns. The largest coordinate is now **5.7** standard deviations, and the smallest K-Means cluster at k = 4 rose from 2.6% to about 14% of bookings. All Milestone 2 results use this corrected representation.

## 4. Leakage audit

Clustering leaks when a feature encodes an outcome or information recorded after the booking, so the clusters "discover" something that was effectively supplied.

| Excluded feature | Reason |
|---|---|
| IsCanceled, ReservationStatus | Final outcome of the booking |
| ReservationStatusDate | Recorded after the outcome |
| ADR | Regression target and settled price |
| DepositType | Calculated from payments recorded up to arrival or cancellation (see 4.1) |
| AssignedRoomType | Known only at check-in |
| BookingChanges, DaysInWaitingList | Accumulate after the booking is made |
| TotalOfSpecialRequests, RequiredCarParkingSpaces | Can change after the booking is made |
| Country | Often confirmed at check-in; 166 levels would dominate distances |
| Agent, Company | Anonymised IDs with over 200 levels; Company is about 95% missing |
| ArrivalDate (year, month, week, day) | Calendar position rather than booking behaviour |
| ReservedRoomType | Anonymised room codes that cannot be interpreted |

- **No labels in tuning:** every selection criterion (Silhouette, cluster size, stability) is computed from the booking features only.
- **Post-hoc description only:** ADR, IsCanceled and DepositType are attached after the final model is fixed (`profile_segments`), purely to describe the segments.

### 4.1 Why DepositType is excluded

DepositType looks like a booking term, but the dataset article (Antonio, de Almeida and Nunes, *Hotel booking demand datasets*, Data in Brief, 2019) defines it as a value calculated from the payments found for the booking before its arrival or cancellation date: "No Deposit" if no payment was found, "Non Refund" if the payments covered the full stay. It can therefore contain information recorded after the booking was made, up to the moment of cancellation. In the data, 99.8% of "Non Refund" bookings were cancelled, which is consistent with this. The same decision is made in the classification task.

An earlier version of this segmentation included DepositType; it produced a segment that was 99.6% non-refundable with a 100% cancellation rate. To show what DepositType would add, the final configuration (K-Means, k = 6) was also fitted with it (`python src/clustering.py --deposit-check`, results in `outputs/clustering/deposit_type_check.csv`):

| Inputs | Silhouette | Davies–Bouldin | Stability ARI | Agreement with final segments (ARI) | Segment cancel rates |
|---|---|---|---|---|---|
| Without DepositType (used) | **0.197** | 1.67 | **0.92** | 1.00 | 16% – 53% |
| With DepositType | 0.178 | 1.65 | 0.90 | 0.69 | 12% – 85% |

Adding DepositType lowers the Silhouette and the stability, and it widens the cancellation range from 53% to 85% at the top. That jump comes from a column partly recorded at cancellation, which is exactly why it is excluded.

## 5. Algorithms, baselines and search spaces

**DBSCAN was considered and rejected.** On the evaluation sample it produced either 60–91 tiny clusters with 22–47% of bookings labelled noise (eps 0.5–1.0), or one cluster holding 73–79% of bookings (eps 1.5–2.0). The many one-hot columns and duplicate rows give this data uneven density, which DBSCAN cannot handle, so the GMM was chosen as the third algorithm.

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

1. **have at least 3 clusters.** k = 2 has the highest K-Means Silhouette (0.220) but only separates last-minute from advance bookings, which LeadTime alone already does;
2. **give every cluster at least 5% of bookings,** which removes configurations that isolate a handful of unusual bookings;
3. **reach a mean stability ARI of at least 0.90,** the "excellent agreement" level for ARI (Steinley, 2004). If no configuration of an algorithm reaches it, the most stable eligible configuration is taken.

The stability condition matters: K-Means at k = 7–10 is eligible on size, but its stability falls to 0.73–0.87, so a re-fit regroups a noticeable share of bookings. Those configurations are rejected.

## 7. Results: baseline vs tuned

Scores on the common 5,000-booking evaluation sample; stability is the mean ARI over 10 re-fits.

| Algorithm | Configuration | Parameters | Silhouette | Davies–Bouldin | k | Cluster sizes | Stability |
|---|---|---|---|---|---|---|---|
| K-Means | Baseline | k=4, k-means++, n_init 1 | 0.192 | 1.70 | 4 | 14%–40% | 0.82 |
| K-Means | **Tuned** | k=6, k-means++, n_init 10 | **0.197** | **1.67** | 6 | 8%–29% | **0.92** |
| Agglomerative | Baseline | k=4, Ward, Euclidean | 0.169 | 1.78 | 4 | 9%–36% | 0.73 |
| Agglomerative | **Tuned** | k=3, average, cosine | **0.180** | **1.74** | 3 | 5%–74% | 0.73 |
| GMM | Baseline | k=4, full covariance | 0.152 | 2.92 | 4 | 2%–50% | 0.75 |
| GMM | **Tuned** | k=5, spherical | **0.182** | **1.68** | 5 | 14%–30% | **0.94** |

Every algorithm improved on Silhouette and Davies–Bouldin after tuning; K-Means and the GMM also became clearly more stable. Each configuration fits in a few seconds or less.

### 7.1 K-Means

Of 36 configurations, 29 met the size conditions and 9 reached the stability bar. With a single initialisation (the library default) only one configuration was stable (mean ARI 0.74); with 10 restarts k = 3–5 became almost perfectly stable (ARI 0.995–0.998) and k = 6 passed at 0.92. Among the stable configurations, k = 6 with k-means++ has the best Silhouette (0.197). The inertia curve has no sharp elbow, consistent with overlapping, gradual segments.

![K-Means search](../outputs/clustering/kmeans_selection.png)

### 7.2 Agglomerative clustering

Of 90 configurations, only 7 met the size conditions. Average, complete and single linkage with Euclidean or Manhattan distance repeatedly produced one giant cluster plus tiny ones; their high Silhouette values (up to 0.49) come from isolating unusual bookings, which the 5% rule excludes. No configuration reached 0.90 stability, as expected when each re-fit uses a different sample, so the most stable eligible configuration was taken: average linkage with cosine distance, k = 3 (ARI 0.73), which also has the highest eligible Silhouette.

![Agglomerative search](../outputs/clustering/agglomerative_selection.png)

![Dendrograms](../outputs/clustering/agglomerative_dendrograms.png)

### 7.3 Gaussian Mixture Model

Only spherical covariance at k = 5 reached the stability bar (ARI 0.94). BIC was recorded but not used for selection: for full, tied and diagonal covariance it is negative in the millions and keeps falling as k grows, because the 0/1 columns allow near-zero variances and therefore extremely high likelihoods. On this data BIC rewards degenerate fits, so the same Silhouette-based rule was applied.

![GMM search](../outputs/clustering/gmm_selection.png)

### 7.4 Two-dimensional view

![Baseline vs tuned in PCA space](../outputs/clustering/pca_baseline_vs_tuned.png)

## 8. Final model

**K-Means, k = 6 (k-means++, 10 restarts).** Among the tuned models it has the highest Silhouette (0.197), Davies–Bouldin close to the best (1.67 vs 1.68 for the GMM), much higher stability than agglomerative clustering (0.92 vs 0.73), and balanced clusters (8%–29%). It also uses all bookings and assigns new bookings directly (nearest centre), which the application needs. Refitted on all 79,163 bookings: Silhouette 0.193 (20,000-booking sample), Davies–Bouldin 1.69, Calinski–Harabasz 13,153, matching the evaluation-sample scores.

## 9. Segment interpretation

Segments are numbered from largest to smallest. Median ADR and cancellation rate are post-hoc descriptions only.

| # | Segment | Share | Defining characteristics | Median ADR | Cancel rate |
|---|---|---|---|---|---|
| 0 | Weekday stays booked well ahead | 29% | No weekend nights, 2.4 weekday nights, couples, booked about 4 months ahead (median 115 days); mix of online (44%), groups (26%) and party bookings (25%) | 100 | 53% |
| 1 | Longer online leisure stays | 27% | About 5 nights over weekdays and a weekend, couples, 64% Online TA | 103 | 43% |
| 2 | Weekend breaks | 14% | 1.5 weekend nights with few weekday nights, booked about 3 months ahead | 97 | 45% |
| 3 | Solo travellers booked through agents | 12% | One adult, booked about 3 months ahead, mostly offline agents (36%) and groups (28%), 43% Transient-Party | 91 | 45% |
| 4 | Last-minute couples | 11% | Booked 4 days ahead (median), short stays, the most bookings with kids (12%) | 112 | 18% |
| 5 | Last-minute solo business travellers | 8% | One adult, booked 4 days ahead, 31% Corporate, 19% repeat guests | 88 | 16% |

![Segment profiles](../outputs/clustering/final_segment_profiles.png)

**Insights.**

- The segments separate cancellation behaviour although cancellation was never an input: 16–18% for the two last-minute segments, 43–53% for the segments booked months ahead.
- Lead time is the strongest driver: the further ahead a booking is made, the more likely it is to be cancelled, and the weekday stays booked furthest ahead cancel most (53%).
- Price also differs by segment: last-minute couples pay the most (median 112) and solo business travellers the least (88).

![Final segments](../outputs/clustering/final_segments_pca.png)

## 10. Limitations

- Silhouette values of 0.15–0.20 show that the segments overlap; they are gradual groups rather than sharply separated clusters. Stability and interpretability support the result, but the boundaries are soft.
- Agglomerative clustering is limited to a 5,000-booking sample, and its stability estimate includes sampling variation, so it is not perfectly comparable with the full-data algorithms.
- The 5% minimum cluster size and the 0.90 stability bar are judgement calls, fixed before selection and applied identically to every algorithm.
- The remaining booking fields come from the hotel's records as of the day before arrival (dataset article), so a small amount of post-booking change cannot be ruled out for any of them; the clearly affected fields are excluded in Section 4.

## 11. Reproduction and use in the application

| Command | What it does |
|---|---|
| `python src/clustering.py` | Full run: 3 baselines, 162 searched configurations, final model, DepositType check, all tables and figures (about 8–10 minutes) |
| `python src/clustering.py --algorithm kmeans` | Runs one algorithm only (`kmeans`, `agglomerative` or `gmm`) |
| `python src/clustering.py --deposit-check` | Reruns only the DepositType check (under 30 seconds) |
| `python src/clustering.py --no-plots` | Skips the figures |

All randomness is fixed with seed 42, so repeated runs produce identical result tables. The application assigns a booking to a segment with `assign_segments(bookings)` from `src/clustering.py`, using the 13 raw booking fields it needs.
