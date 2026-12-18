# CSE382 • City Hotel Booking Demand

[GitHub repository](https://github.com/AhmedT-7/CSE382-Hotel-Booking-ML) · [Combined report](reports/CSE382_Milestone2_Report.pdf)

Source commit SHA — [f11bd5112be49cf7ed2d515c4382c9eb4695dd54](https://github.com/AhmedT-7/CSE382-Hotel-Booking-ML/tree/f11bd5112be49cf7ed2d515c4382c9eb4695dd54). This package includes updated documentation and refreshed PCA/LDA results.

The project includes the Python source, requirements, tests, example booking and H2 data. The PCA/LDA comparison uses the current 55-column classifier input after encoding. Regenerate the five experimental pipelines with the train command and score the selected variants with evaluate. Fitted pipelines are generated locally.

## Setup

Extract the ZIP and open Git Bash in the folder containing main.py. The team ran the application on Windows with Python 3.14 and pandas 2.3.3. Use the complete requirements.txt for the application. The preprocessing-only list is for isolated development.

```bash
py -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pip check
```

## Verify and inspect saved results

```bash
python src/data_validation.py
python -m unittest discover -s tests -v
python main.py analyze
python main.py compare
python main.py tuning
python main.py clustering
```

These commands check the data and code or display recorded results. To regenerate the descriptive figures and inspect the grouped splits, run `python src/eda.py` and `python src/preprocessing.py`. Close any plot windows to continue.

## Train locally for the demo

Run these once before the live discussion. Full searches can take considerable time. The scripts update generated charts, tables and fitted models. Keep a separate copy of the submitted results if reproducing the experiments.

```bash
python -u src/regression.py
python -u src/tune_classification.py
python -u src/clustering.py
python main.py train
```

The first three commands create the deployment files below. The fourth fits five separate PCA/LDA comparison pipelines in artifacts/member6_milestone2/.

| Task | Expected local file | Selection |
|---|---|---|
| ADR | artifacts/reg_xgboost_tuned.pkl | XGBoost, validation RMSE 16.9320 |
| Cancellation | artifacts/classification_model.joblib | Random Forest, validation F1 0.6933 |
| Segmentation | artifacts/clustering/final_segmenter.joblib | K-Means, six segments |

## Run the application

```bash
python main.py predict example_booking.json
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Use Overview, Model results, Predict and Clustering. Check that all three model files appear in the sidebar. For the example JSON the team observed ADR 3.64 and cancellation probability 21.6%. The initial GUI form uses a different booking. Match the fields to compare outputs. The 1 July 2015 example has lead time 6, one adult, zero weekend nights, two weekday nights, Offline TA/TO and HB. In the team run this mapped to segment 5. Segment IDs may change after refitting. Stop Streamlit with Ctrl+C.

## Reproduce evaluation after freezing choices

```bash
python src/eval_reg_artifacts.py
python src/eval_reg_artifacts.py --final reg_xgboost_tuned.pkl
python main.py evaluate
python main.py compare
```

The first command regenerates regression validation metrics. The second evaluates the selected ADR pipeline. The third evaluates the two representation winners and writes test.json. Classification evaluation runs inside tune_classification.py. The full clustering script includes the deposit sensitivity check. Run `python src/clustering.py --deposit-check` only after fitting the final segmenter. Do not use holdout metrics to choose settings.

The team grouped exact cleaned rows with seed 42. The price comparison excludes ADR ≥ 1,000 after splitting, affecting one validation booking. Ridge retains all rows. Country and DepositType require booking-time verification for pricing. Classification and clustering exclude DepositType. The clustering and dashboard overview omit 167 zero-guest bookings. For the detailed leakage audit see the section titled **Leakage audit** in the combined report.

## Contributions

| Team member | GitHub | Contribution |
|---|---|---|
| Ahmed Tamer Shahin | AhmedT-7 | EDA, cleaning, validation, integration and reporting |
| Aley Derbala | aleyderbala-alt | Preprocessing, features, grouped split and tests |
| Mohamed Fouad | mohamedahmedfouad007 | Regression, tuning and price evaluation |
| Marwan Khattab | marwankhattab | Classification, tuning and cancellation evaluation |
| Ali Amr | ali4mr | Clustering, stability, segments and plots |
| Aley Abdelkader | aleyabdelkader | PCA/LDA, application and integration |

