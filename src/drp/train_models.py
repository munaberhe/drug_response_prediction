from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_data(
    expr_path: str = "data/gene_expression_synthetic.csv",
    resp_path: str = "data/drug_response_synthetic.csv",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load gene expression matrix and drug response labels, join on sample_id,
    and return (X, y).
    """
    expr_df = pd.read_csv(expr_path, index_col=0)
    resp_df = pd.read_csv(resp_path)

    # Join on sample_id, keep only rows that exist in both
    merged = resp_df.set_index("sample_id").join(expr_df, how="inner")

    y = merged["response_binary"]
    X = merged.drop(columns=["drug_name", "response_binary", "response_prob"])

    return X, y


def train_and_evaluate_models(X: pd.DataFrame, y: pd.Series, out_dir: Path) -> None:
    """
    Train Logistic Regression and RandomForest models to predict
    drug sensitivity (binary) and evaluate them on a held-out test set.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Logistic Regression with scaling
    logreg_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    # RandomForest
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    # ---- Logistic Regression ----
    print("=== Logistic Regression ===")
    logreg_pipe.fit(X_train, y_train)

    y_pred_log = logreg_pipe.predict(X_test)
    y_proba_log = logreg_pipe.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred_log))
    roc_log = roc_auc_score(y_test, y_proba_log)
    print(f"ROC-AUC (Logistic Regression): {roc_log:.3f}\n")

    # ---- Random Forest ----
    print("=== Random Forest ===")
    rf_clf.fit(X_train, y_train)

    y_pred_rf = rf_clf.predict(X_test)
    y_proba_rf = rf_clf.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred_rf))
    roc_rf = roc_auc_score(y_test, y_proba_rf)
    print(f"ROC-AUC (Random Forest): {roc_rf:.3f}\n")

    # ---- Save metrics summary ----
    metrics_path = out_dir / "metrics.txt"
    with metrics_path.open("w") as f:
        f.write("Drug response prediction (synthetic dataset)\n")
        f.write("\n=== Logistic Regression ===\n")
        f.write(classification_report(y_test, y_pred_log))
        f.write(f"\nROC-AUC (Logistic Regression): {roc_log:.3f}\n")

        f.write("\n=== Random Forest ===\n")
        f.write(classification_report(y_test, y_pred_rf))
        f.write(f"\nROC-AUC (Random Forest): {roc_rf:.3f}\n")

    print(f"Saved metrics summary to: {metrics_path}")

    # ---- Feature importance plot for Random Forest ----
    importances = rf_clf.feature_importances_
    feature_names = np.array(X.columns)

    # Take top 20 features by importance
    idx = np.argsort(importances)[::-1][:20]
    top_importances = importances[idx]
    top_features = feature_names[idx]

    plt.figure(figsize=(8, 6))
    plt.barh(range(len(top_features)), top_importances)
    plt.yticks(range(len(top_features)), top_features)
    plt.gca().invert_yaxis()
    plt.xlabel("Feature importance")
    plt.title("Random Forest feature importance (top 20 genes)")
    plt.tight_layout()

    fig_path = out_dir / "random_forest_feature_importance.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Saved Random Forest feature importance plot to: {fig_path}")


def main() -> None:
    X, y = load_data()
    out_dir = Path("results")
    train_and_evaluate_models(X, y, out_dir)


if __name__ == "__main__":
    main()

