# Milestone 2 CLI

Run these commands from the repository root. The comparison and tuning commands read the recorded results. Generate the saved models once before predicting.

~~~powershell
python -m pip install -r requirements.txt
python main.py compare
python main.py tuning
python src/tune_classification.py
python src/regression.py
python main.py predict example_booking.json
~~~

Prediction loads the tuned Random Forest for cancellation and the tuned XGBoost pipeline for ADR. Edit the example JSON to try another booking. Use `python main.py analyze` and `python main.py clustering` to inspect data quality and segmentation.

For the separate PCA/LDA comparison, `python main.py train` fits five experimental pipelines and `python main.py evaluate` scores the validation-selected variants. See [the experiment report](reports/member6_milestone2.md).

# CSE382 Hotel Booking ML

End-to-end machine learning project for CSE382 using the City Hotel (H2) Booking Demand dataset: EDA and cleaning, ADR regression, cancellation classification, booking segmentation with clustering, and PCA/LDA experiments.

- **GitHub repository:** https://github.com/AhmedT-7/CSE382-Hotel-Booking-ML
- **Submitted commit (Milestone 1):** 976a2308f3f72eb02df11e8d2d5460de165f360d

## Team

| Member | Name | GitHub account | Task |
|---|---|---|---|
| 1 | Ahmed Tamer Shahin | AhmedT-7 | EDA and data cleaning |
| 2 | Aley Derbala | aleyderbala-alt | Preprocessing and feature engineering |
| 3 | Mohamed Fouad | mohamedahmedfouad007 | Regression (ADR) |
| 4 | Marwan Khattab | marwankhattab | Classification (IsCanceled) |
| 5 | Ali Amr | ali4mr | Clustering |
| 6 | Aley Abdelkader | aleyabdelkader | Dimensionality reduction (PCA/LDA) and integration |

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/AhmedT-7/CSE382-Hotel-Booking-ML.git
cd CSE382-Hotel-Booking-ML
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (Git Bash): `source .venv/Scripts/activate`
- macOS / Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Run all commands from the project root.

| Step | Command | Output |
|---|---|---|
| EDA | `python src/eda.py` | Dataset summary and plots |
| Cleaning check | `python src/cleaning.py` | Cleaning summary |
| Feature sets | `python src/features.py` | Task-specific feature lists |
| Preprocessing | `python src/preprocessing.py` | Train/validation/test shapes |
| Regression | `python src/regression.py` | ADR model results; models saved to `artifacts/` |
| Classification baseline | `python src/classification.py` | Untuned cancellation model results |
| Classification tuning | `python src/tune_classification.py` | Baseline vs tuned and test results in `outputs/classification/`; best model saved to `artifacts/` |
| Cancellation prediction | `python src/classification.py predict` | Predicts one booking with the saved model (run tuning first) |
| Clustering | `python src/clustering.py` | Three clustering comparisons, profiles and plots in `outputs/clustering/` |
| PCA / LDA | `python src/member6_milestone2.py` | Results in `outputs/member6_milestone2/` |

`src/eda.py` opens plot windows; close each one to continue.

## Project structure

```
data/        H2.csv dataset
src/         source code, one module per task
outputs/     generated result tables and figures
reports/     progress report and task reports
artifacts/   saved models (generated locally, not committed)
```

## Report

The Milestone 1 progress report is `reports/Complete_Project_Report.pdf`.
