"""
Train the final XGBoost credit-score model and save it for the Streamlit app.

Usage:   python train_model.py [path/to/train.csv]      (default: data/train.csv)
Outputs: model.joblib  (full preprocessing + XGBoost pipeline)
         meta.json     (input ranges/defaults/categories the app uses to build its form)
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

LABELS = ["Poor", "Standard", "Good"]
LABEL_TO_INT = {l: i for i, l in enumerate(LABELS)}

NUM_COLS = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
            "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
            "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
            "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age",
            "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"]
CAT_COLS = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
INT_COLS = ["Age", "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate", "Num_of_Loan",
            "Delay_from_due_date", "Num_of_Delayed_Payment", "Num_Credit_Inquiries",
            "Credit_History_Age"]

# Plausible ranges; anything outside is an impossible value -> treated as missing
VALID = {"Age": (14, 100), "Annual_Income": (0, 250_000), "Num_Bank_Accounts": (0, 20),
         "Num_Credit_Card": (0, 15), "Interest_Rate": (1, 40), "Num_of_Loan": (0, 10),
         "Num_of_Delayed_Payment": (0, 30), "Num_Credit_Inquiries": (0, 30),
         "Total_EMI_per_month": (0, 5_000), "Amount_invested_monthly": (0, 5_000),
         "Monthly_Balance": (-1_000, 5_000), "Delay_from_due_date": (-10, 100)}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning steps as the notebook: strip symbols, drop impossible values,
    then fill gaps from the same customer's other months."""
    df = df.copy()
    for c in NUM_COLS:
        if c == "Credit_History_Age":
            continue
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
                              errors="coerce")
    yrs = df["Credit_History_Age"].str.extract(r"(\d+) Years")[0].astype(float)
    mos = df["Credit_History_Age"].str.extract(r"(\d+) Months")[0].astype(float)
    df["Credit_History_Age"] = yrs * 12 + mos          # total months
    df["Occupation"] = df["Occupation"].replace("_______", np.nan)
    df["Credit_Mix"] = df["Credit_Mix"].replace("_", np.nan)
    df["Payment_Behaviour"] = df["Payment_Behaviour"].replace("!@9#%8", np.nan)
    for c, (lo, hi) in VALID.items():
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
    months = ["January", "February", "March", "April", "May", "June", "July", "August"]
    df["_m"] = df["Month"].map({m: i for i, m in enumerate(months)})
    df = df.sort_values(["Customer_ID", "_m"])
    g = df.groupby("Customer_ID")
    for c in NUM_COLS + CAT_COLS:
        df[c] = g[c].transform(lambda s: s.ffill().bfill())
    return df.sort_index().drop(columns="_m")


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
    ])
    clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                        objective="multi:softprob", eval_metric="mlogloss",
                        random_state=42, n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/train.csv")
    here = Path(__file__).parent

    df = clean(pd.read_csv(path, low_memory=False))
    X = df[NUM_COLS + CAT_COLS]
    y = df["Credit_Score"].map(LABEL_TO_INT)

    # Honest check first: hold out whole CUSTOMERS so nobody appears in both sets
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(X, y, groups=df["Customer_ID"]))
    check = build_pipeline().fit(X.iloc[tr], y.iloc[tr])
    pred = check.predict(X.iloc[va])
    cm = confusion_matrix(y.iloc[va], pred, labels=[0, 1, 2])
    val = {"accuracy": float(accuracy_score(y.iloc[va], pred)),
           "poor_recall": float(cm[0, 0] / cm[0].sum()),
           "poor_to_good_rate": float(cm[0, 2] / cm[0].sum())}
    print("Validation (split by customer):", {k: round(v, 4) for k, v in val.items()})

    # Final model: refit on ALL labeled data
    model = build_pipeline().fit(X, y)
    joblib.dump(model, here / "model.joblib", compress=3)

    meta = {
        "labels": LABELS,
        "num": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                    "median": float(X[c].median()), "is_int": c in INT_COLS}
                for c in NUM_COLS},
        "cat": {c: {"options": sorted(X[c].dropna().unique().tolist()),
                    "default": X[c].mode().iloc[0]} for c in CAT_COLS},
        "validation": val,
    }
    (here / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved model.joblib and meta.json")
