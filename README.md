# Week 03 – Supervised Prediction Comparison

## Project overview
This practical compares supervised classification and regression models using Python and scikit-learn.

### Classification
- Dataset: built-in scikit-learn Wine dataset.
- Features: the 13 numeric wine measurements supplied by `load_wine()`.
- Target: `target`, a three-class wine cultivar label (0, 1, or 2).
- Models: Logistic Regression, K-Nearest Neighbours (KNN), and Support Vector Machine (SVM).
- Method: stratified 75% training / 25% held-out test split. Five-fold cross-validation is performed only on the training portion. Imputation and scaling are inside each pipeline to avoid leakage.
- Selection: the model with the highest mean cross-validation accuracy is selected and evaluated once on held-out examples.

### Regression
- Dataset: 18 self-created fictional rows generated in code.
- Features: `study_hours` and `practice_tasks`.
- Target: a fictional numeric `score`.
- Models: mean Dummy Regressor, Linear Regression, and degree-2 PolynomialFeatures + LinearRegression.
- Method: one fixed 75% development / 25% held-out split with the same random seed for all models. Models are compared on the same held-out split using RMSE and R². This is a small teaching example, not evidence of real-world deployment performance.

## Why the outputs differ
Classification predicts a category (for example, wine class 0, 1, or 2). Regression predicts a numeric quantity (the fictional score), so its output can be a decimal value.

## Dependencies
- Python 3.9+
- numpy
- pandas
- scikit-learn

Install:
```bash
python -m pip install -r requirements.txt
```

## Run
From this folder:
```bash
python week03_supervised_comparison.py
python walkthrough/walkthrough_demo.py
```
Generated CSV, TXT and JSON results are saved in `outputs/`.

## Data provenance
- Wine data: built-in `sklearn.datasets.load_wine()` teaching dataset; no external download.
- Regression data: 18 fictional rows generated directly in the source code with a fixed random seed.
- Walkthrough data: small toy arrays embedded in `walkthrough/walkthrough_demo.py`. The exact Sheet 3 handout was not supplied with this task, so replace these arrays with the instructor's exact Sheet 3 inputs if required.

## Observations and limitations
1. Validation scores may differ slightly across scikit-learn versions, but the fixed split and random seeds make the exercise reproducible.
2. Scaling is important for distance- and margin-based classifiers such as KNN and SVM; it is applied within the pipeline.
3. Polynomial regression can represent a curved relationship, but with only 18 synthetic observations it may be sensitive to the particular split.
4. The negative-input boundary test is computationally accepted, but negative study hours are not meaningful in the fictional domain. It demonstrates input handling, not a valid real-world prediction.
5. The empty-input test is expected to raise an error because a trained estimator needs at least one sample to predict.
6. Results describe only these teaching datasets and must not be generalized to unrelated real deployment data.

## Boundary and regression tests
The regression script checks one row, zero values, a negative value, duplicate rows, and an empty input. Review `outputs/boundary_tests.txt` after running.

## Suggested repository structure
```text
week-03/
├── week03_supervised_comparison.py
├── requirements.txt
├── README.md
├── walkthrough/
│   ├── README.md
│   └── walkthrough_demo.py
└── outputs/
    ├── classification_validation.csv
    ├── classification_report.txt
    ├── classification_heldout_examples.csv
    ├── regression_comparison.csv
    ├── regression_heldout_examples.csv
    ├── synthetic_regression_data.csv
    ├── boundary_tests.txt
    └── run_summary.json
```
