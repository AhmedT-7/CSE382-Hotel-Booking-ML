# Milestone 2 — preprocessing branch update

These are changes for the supervised preprocessing member; no regression or classification training script is included; the clustering member maintains separate code. This is not the team's entire final project. Merge them into the existing repository without deleting your teammates' work. Four existing src files are updated; the tests and audit report are new. Keep the original H2.csv inside data/. The archive does not duplicate the dataset or include saved model artifacts.

## Run from the repository root
```bash
python -m pip install -r requirements-preprocessing.txt
python -m src.eda
python -m src.cleaning
python -m src.features
python -m src.preprocessing
python -m unittest discover -s tests -p test_preprocessing_update.py
```
If the team has a requirements.txt, merge these compatible dependencies into it. EDA saves four plots to outputs/eda/. The preprocessing script reports training and validation shapes without evaluating the final test set.

## Shared preprocessing handoff (both supervised tasks)

The Regression branch's `src/regression.py` imports `prepare_supervised_data`; its
copies of cleaning.py, eda.py, features.py and preprocessing.py matched the
feature/preprocessing branch at the time of review (2026-12-13). These are shared
preparation modules, not duplicate regression-model implementations.
Do not delete the ADR target, regression feature selection, or the task argument.
The existing import and return-value interface is retained.

- `prepare_supervised_data(df, task)` returns the raw split dictionary and an unfitted preprocessor.
- `build_preprocessor(X_train)` configures imputation, scaling and encoding.
- `build_model_pipeline(X_train, model, reduction=None)` attaches a model and optional reduction supplied by the relevant teammate. It does not choose, fit, tune, or evaluate a model itself.
- `predict_booking(fitted_pipeline, booking, task)` accepts a saved, already fitted full pipeline and a target-free booking. The model/application teammate supplies the fitted pipeline.

The regression/classification teammates own estimator selection, baseline experiments,
hyperparameter search, scores, and model serialization. The dimensionality-reduction
teammate implements PCA/LDA comparisons. To prevent leakage, fit the entire
preprocessor + optional reducer + estimator inside group-aware cross-validation
on training rows only, using `groups_train`. Save the selected fitted full pipeline
for inference; the final holdout is not for tuning.

The unit tests use LinearRegression and LogisticRegression on small training-only
subsets to check preprocessing, optional dimensionality reduction, and saved inference.
These are integration tests, not the team's regression/classification model experiments.

## What the team must still complete
- At least three regression models, three classifiers and three clusterers; each baseline and tuned / optimized.
- Group-aware cross-validation and final untouched supervised test evaluation; log search space, parameters, metrics, time.
- PCA explained variance and at least two supervised model comparisons, plus original vs PCA vs LDA for one classifier.
- Clustering internal metrics, visualization, dendrogram where practical, interpreted cluster profiles.
- CLI/GUI loading saved fitted pipelines, prediction, model comparisons and analysis.
- Final report, complete leakage audit and identifiable member contributions.
- README with GitHub URL, submitted commit SHA, environment setup, exact commands.
- Final ZIP with source/config/report/results, not fitted models; keep fitted artifacts locally for live discussion.

Use incremental commits of genuine work; coordinate shared split, features and dependencies before final model experiments. The original default split is retained. The optional predictor-group strategy changes the split and must not be used to replace an already evaluated holdout.
