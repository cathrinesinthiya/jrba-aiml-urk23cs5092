import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_customers(raw):
    columns = list(raw.columns)
    df = raw.copy()

    # R1: remove spaces at the start and end of every value
    df = df.apply(lambda col: col.str.strip())

    # R2: Title case for plan and area_type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: monthly_fee -> whole number ("Rs 1,099" -> 1099)
    fee = (df["monthly_fee"]
           .str.replace("Rs", "", case=False, regex=False)
           .str.replace(",", "", regex=False)
           .str.strip())
    df["monthly_fee"] = pd.to_numeric(fee).astype(int)

    # R4: churned -> 1/0, drop anything else (for example empty)
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df[df["churned"].notna()].copy()
    df["churned"] = df["churned"].astype(int)

    # R5: drop repeated customer_id, keep the first
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: tenure_months must be a whole number of at least 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    keep = tenure.notna() & (tenure >= 1) & (tenure % 1 == 0)
    df = df[keep].copy()
    df["tenure_months"] = tenure[keep].astype(int)

    # R7: avg_speed_mbps -> number, missing stays NaN
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: count columns -> int
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = pd.to_numeric(df[col]).astype(int)

    return df[columns].reset_index(drop=True)


def churn_rate_by(df, column):
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_index()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    Path("out").mkdir(exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    churn_rate_by(clean, "payment_mode").plot.bar(ax=axes[0], title="Churn % by payment mode")
    churn_rate_by(clean, "support_calls_last_3m").plot.bar(ax=axes[1], title="Churn % by support calls")
    axes[0].set_ylabel("Churn %")
    fig.tight_layout()
    fig.savefig("out/eda.png")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
