# Create baseline features for accuracy

import pandas

IN_PATH = "transactions_real_merchants.csv"
OUT_PATH = "transactions_with_features.csv"

def main():
    df = pandas.read_csv(IN_PATH)

    # Check for suspicious international transactions
    df["is_foreign"] = (df["country"] != "CA").astype(int)

    # Spending online high amounts during the night is a common anomaly
    df["is_night"] = (df["day_part"] == "night").astype(int)

    # Aggregate average and standard deviation of user's spending on ONE category
    user_stats = df.groupby("user_id")["amount"].agg(["mean", "std"]).rename(
        columns={"mean": "user_avg_amount", "std": "user_std_amount"}
    )
    df = df.merge(user_stats, on="user_id", how="left")
    df["user_std_amount"] = df["user_std_amount"].fillna(1.0)

    df["amount_z_user"] = (df["amount"] - df["user_avg_amount"]) / df["user_std_amount"]

    uc_stats = df.groupby(["user_id", "category"])["amount"].agg(["mean", "std"]).rename(
        columns={"mean": "uc_avg_amount", "std": "uc_std_amount"}
    )
    df = df.merge(uc_stats, on=["user_id", "category"], how="left")
    df["uc_std_amount"] = df["uc_std_amount"].fillna(1.0)

    df["amount_z_user_category"] = (df["amount"] - df["uc_avg_amount"]) / df["uc_std_amount"]

    df.to_csv(OUT_PATH, index=False)

if __name__ == "__main__":
    main()
