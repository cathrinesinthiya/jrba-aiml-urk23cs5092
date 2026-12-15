import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


# AI-assisted (Claude), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numbers = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    prepare = ColumnTransformer([
        ("num", numbers, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Claude), checked by me
def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({"y": list(y_true), "p": list(y_pred), "g": list(groups)})
    rows = {}
    for name, part in data.groupby("g"):
        churners = part[part["y"] == 1]
        recall = (churners["p"] == 1).mean() if len(churners) else 0.0
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(part["y"].mean() * 100, 1),
            "predicted_churn_pct": round(part["p"].mean() * 100, 1),
            "recall": round(float(recall), 3),
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def print_line(name, m):
    print(f"{name:<18} acc={m['accuracy']:.3f} precision={m['precision']:.3f} "
          f"recall={m['recall']:.3f} f1={m['f1']:.3f} confusion={m['confusion']}")


def main(argv=None):
    df = prep.clean_customers(prep.load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  "
          f"Test churners: {int(y_test.sum())}")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print_line(name, results[name])

    # Business cost view: a call costs Rs 50, a missed leaver costs Rs 8,388
    print("\nBusiness view (test set): calls cost Rs 50, each leaver kept saves Rs 8,388")
    for name in ["logistic", "logistic_balanced"]:
        (tn, fp), (fn, tp) = results[name]["confusion"]
        net = tp * 8388 - (tp + fp) * 50
        print(f"{name:<18} calls={tp + fp} leavers_reached={tp} missed={fn} "
              f"net_value_if_all_calls_work=Rs {net}")
    print()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        X_train, y_train, cv=cv, scoring="f1")
    print(f"logistic_balanced 5-fold CV F1 (training rows): "
          f"{scores.mean():.3f} +/- {scores.std():.3f}")

    # Leakage experiment: add final_bill_raised
    leak_features = FEATURES + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, leak_features)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000),
                               categorical=CATEGORICAL + ["final_bill_raised"])
    leak_pipe.fit(Xl_train, yl_train)
    results["leakage_run"] = evaluate(leak_pipe, Xl_test, yl_test)
    print_line("leakage_run", results["leakage_run"])

    # Fairness check by area_type (area_type is NOT a feature)
    pred = fitted["logistic_balanced"].predict(X_test)
    groups = df.loc[X_test.index, "area_type"]
    print("\nFairness check (logistic_balanced, test set, by area_type):")
    print(group_report(y_test, pred, groups))

    Path("out").mkdir(exist_ok=True)
    with open("out/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
