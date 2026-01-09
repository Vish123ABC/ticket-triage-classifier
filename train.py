import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression

DATA = "transactions_with_features.csv"

OUT_DIR = Path("models")

# scikit-learn pipeline
def build_pipeline():
    numeric = ["amount"]
    for additional in ["is_foreign", "is_night", "amount_z_user", "amount_z_user_category"]:
        numeric.append(additional)

    categorical = ["category", "merchant", "payment_type", "day_part", "country"]

    # Apply transformations to specific columns (numeric/categorical)
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    return Pipeline([("pre", pre), ("clf", clf)])

def main():
    df = pd.read_csv(DATA)

    y = df["is_suspicious"]
    X = df.drop(columns=["is_suspicious"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, preds, digits=3))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 3))

    joblib.dump(model, OUT_DIR / "anomaly_model.joblib")
    print("\nSaved -> models/anomaly_model.joblib")

if __name__ == "__main__":
    main()
