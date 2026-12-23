"""
Week 03: Supervised Prediction Comparison
Classification: built-in scikit-learn wine dataset.
Regression: self-created synthetic numeric dataset.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def run_classification():
    """Compare three classifiers with 5-fold CV on the training split."""
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target, name="wine_class")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "KNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf"))
        ]),
    }
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        rows.append({"model": name, "cv_accuracy_mean": scores.mean(),
                     "cv_accuracy_std": scores.std()})
    results = pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)
    chosen_name = results.iloc[0]["model"]
    chosen = models[chosen_name]
    chosen.fit(X_train, y_train)
    predictions = chosen.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)

    results.to_csv(OUT / "classification_validation.csv", index=False)
    (OUT / "classification_report.txt").write_text(
        f"Selected model: {chosen_name}\n"
        f"Held-out test accuracy: {test_accuracy:.4f}\n\n"
        + classification_report(y_test, predictions, target_names=wine.target_names),
        encoding="utf-8"
    )
    sample = X_test.iloc[:5]
    sample_out = pd.DataFrame({
        "actual_category": [wine.target_names[i] for i in y_test.iloc[:5]],
        "predicted_category": [wine.target_names[i] for i in predictions[:5]]
    })
    sample_out.to_csv(OUT / "classification_heldout_examples.csv", index=False)
    return results, chosen_name, test_accuracy

def make_regression_data():
    """Create 18 fictional rows; target is a numeric teaching outcome."""
    rng = np.random.default_rng(17)
    study_hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 8, 3, 5, 7, 9, 1, 10], dtype=float)
    practice_tasks = np.array([1, 1, 2, 2, 3, 3, 4, 4, 2, 3, 4, 5, 1, 4, 5, 5, 0, 6], dtype=float)
    noise = rng.normal(0, 2.0, size=len(study_hours))
    score = 35 + 4.2 * study_hours + 2.5 * practice_tasks + 0.35 * study_hours**2 + noise
    return pd.DataFrame({
        "study_hours": study_hours,
        "practice_tasks": practice_tasks,
        "score": score.round(2)
    })

def run_regression():
    data = make_regression_data()
    X = data[["study_hours", "practice_tasks"]]
    y = data["score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    models = {
        "Dummy Regressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="mean"))
        ]),
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression())
        ]),
        "Polynomial Regression (degree 2)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression())
        ]),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "test_r2": float(r2_score(y_test, pred))
        })
    results = pd.DataFrame(rows).sort_values("test_rmse")
    results.to_csv(OUT / "regression_comparison.csv", index=False)
    data.to_csv(OUT / "synthetic_regression_data.csv", index=False)

    best_name = results.iloc[0]["model"]
    best = models[best_name]
    pred = best.predict(X_test)
    pd.DataFrame({
        "study_hours": X_test["study_hours"].to_numpy(),
        "practice_tasks": X_test["practice_tasks"].to_numpy(),
        "actual_numeric_score": y_test.to_numpy().round(2),
        "predicted_numeric_score": pred.round(2)
    }).to_csv(OUT / "regression_heldout_examples.csv", index=False)

    # Boundary/regression checks: empty input, one row, zero and negative values,
    # and duplicate rows. The pipeline should return finite numeric predictions.
    checks = []
    for label, frame in [
        ("single_row", pd.DataFrame({"study_hours":[2.0], "practice_tasks":[1.0]})),
        ("zero_values", pd.DataFrame({"study_hours":[0.0], "practice_tasks":[0.0]})),
        ("negative_value", pd.DataFrame({"study_hours":[-1.0], "practice_tasks":[1.0]})),
        ("duplicate_rows", pd.DataFrame({"study_hours":[3.0,3.0], "practice_tasks":[2.0,2.0]})),
    ]:
        values = best.predict(frame)
        checks.append(f"{label}: {np.isfinite(values).all()} (predictions={values.round(2).tolist()})")
    try:
        best.predict(pd.DataFrame(columns=["study_hours", "practice_tasks"]))
        empty_result = "empty_input: unexpectedly accepted"
    except Exception as exc:
        empty_result = f"empty_input: correctly raised {type(exc).__name__}"
    checks.append(empty_result)
    (OUT / "boundary_tests.txt").write_text("\n".join(checks), encoding="utf-8")
    return results, best_name

def main():
    cls_results, selected_cls, cls_test = run_classification()
    reg_results, selected_reg = run_regression()
    summary = {
        "classification_selected_model": selected_cls,
        "classification_heldout_accuracy": round(float(cls_test), 4),
        "regression_best_by_rmse": selected_reg,
        "classification_features": load_wine().feature_names,
        "classification_target": "wine cultivar category (0, 1, 2)",
        "regression_features": ["study_hours", "practice_tasks"],
        "regression_target": "fictional numeric score"
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CLASSIFICATION VALIDATION")
    print(cls_results.to_string(index=False))
    print(f"\nSelected classifier: {selected_cls}; held-out accuracy: {cls_test:.4f}")
    print("\nREGRESSION COMPARISON")
    print(reg_results.to_string(index=False))
    print(f"\nBest regression model by RMSE: {selected_reg}")
    print(f"\nFiles written to: {OUT}")

if __name__ == "__main__":
    main()
