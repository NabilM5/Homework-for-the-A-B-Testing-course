import numpy as np
import pandas as pd


INPUT_FILE = "user_activity_feb_2024.csv"
OUTPUT_FILE = "metrics.csv"


def main() -> None:
    df = pd.read_csv(INPUT_FILE, parse_dates=["dt"])

    # One row per user-day. This makes payer and retention logic robust even if
    # the raw input contains multiple events for the same user on the same date.
    user_day = (
        df.groupby(["dt", "user_id"], as_index=False)
        .agg(revenue=("revenue", "sum"))
        .sort_values(["user_id", "dt"], ignore_index=True)
    )

    user_day["is_payer"] = user_day["revenue"] > 0

    daily = (
        user_day.groupby("dt", as_index=False)
        .agg(
            DAU=("user_id", "nunique"),
            paying_DAU=("is_payer", "sum"),
            amount=("revenue", "sum"),
        )
        .sort_values("dt", ignore_index=True)
    )

    daily["ARPU"] = daily["amount"] / daily["DAU"]
    daily["ARPPU"] = np.where(
        daily["paying_DAU"] > 0,
        daily["amount"] / daily["paying_DAU"],
        0.0,
    )

    # A user is retained for day D if their next active day is within 7 days.
    next_dt = user_day.groupby("user_id")["dt"].shift(-1)
    retained_mask = (next_dt - user_day["dt"]).dt.days.le(7).fillna(False)

    returned_7d = (
        user_day.loc[retained_mask]
        .groupby("dt", as_index=False)
        .agg(returned_7d=("user_id", "nunique"))
    )

    result = daily.merge(returned_7d, on="dt", how="left")
    result["returned_7d"] = result["returned_7d"].fillna(0).astype(int)
    result["Retention"] = result["returned_7d"] / result["DAU"] * 100

    for col in ["amount", "ARPU", "ARPPU", "Retention"]:
        result[col] = result[col].round(2)

    result = result[
        ["dt", "DAU", "paying_DAU", "amount", "ARPU", "ARPPU", "returned_7d", "Retention"]
    ]

    result.to_csv(OUTPUT_FILE, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
