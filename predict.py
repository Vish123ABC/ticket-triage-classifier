import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date

MODEL_PATH = Path("models/anomaly_model.joblib")

HISTORY_RAW = "transactions_real_merchants.csv"   # raw file

N_NORMAL = 6
N_SUSPICIOUS = 6
THRESHOLD = 0.50


def compute_baselines(history: pd.DataFrame):
    user_stats = (
        history.groupby("user_id")["amount"]
        .agg(user_avg_amount="mean", user_std_amount="std")
        .reset_index()
    )

    uc_stats = (
        history.groupby(["user_id", "category"])["amount"]
        .agg(uc_avg_amount="mean", uc_std_amount="std")
        .reset_index()
    )

    user_cat = (
        history.groupby(["user_id", "category"])
        .size()
        .reset_index(name="count")
    )
    user_cat["p"] = user_cat.groupby("user_id")["count"].transform(lambda s: s / s.sum())

    return user_stats, uc_stats, user_cat


def add_derived_features(df_new: pd.DataFrame, user_stats: pd.DataFrame, uc_stats: pd.DataFrame):
    df = df_new.copy()

    df["is_foreign"] = (df["country"] != "CA").astype(int)
    df["is_night"] = (df["day_part"] == "night").astype(int)

    df = df.merge(user_stats, on="user_id", how="left")
    df["user_std_amount"] = df["user_std_amount"].fillna(1.0).replace(0, 1.0)
    df["user_avg_amount"] = df["user_avg_amount"].fillna(df["amount"].mean())

    df["amount_z_user"] = (df["amount"] - df["user_avg_amount"]) / df["user_std_amount"]

    df = df.merge(uc_stats, on=["user_id", "category"], how="left")
    df["uc_std_amount"] = df["uc_std_amount"].fillna(df["user_std_amount"]).replace(0, 1.0)
    df["uc_avg_amount"] = df["uc_avg_amount"].fillna(df["user_avg_amount"])

    df["amount_z_user_category"] = (df["amount"] - df["uc_avg_amount"]) / df["uc_std_amount"]

    return df


def pick_from_dist(options, probs):
    probs = np.array(probs, dtype=float)
    probs = probs / probs.sum()
    return np.random.choice(options, p=probs)


def generate_demo(history: pd.DataFrame, user_cat_probs: pd.DataFrame, n_normal: int, n_suspicious: int):
    np.random.seed(42)

    users = history["user_id"].unique().tolist()
    categories = history["category"].unique().tolist()

    merchants_by_cat = {
        cat: history.loc[history["category"] == cat, "merchant"].dropna().unique().tolist()
        for cat in categories
    }

    day_dist = history["day_part"].value_counts(normalize=True).to_dict()
    day_parts, day_probs = list(day_dist.keys()), list(day_dist.values())

    pay_dist = history["payment_type"].value_counts(normalize=True).to_dict()
    pay_types, pay_probs = list(pay_dist.keys()), list(pay_dist.values())

    rows = []

    def choose_category_for_user(u):
        sub = user_cat_probs[user_cat_probs["user_id"] == u]
        if len(sub) == 0:
            return np.random.choice(categories)
        return pick_from_dist(sub["category"].tolist(), sub["p"].tolist())

    def typical_amount(u, cat):
        sub = history[(history["user_id"] == u) & (history["category"] == cat)]
        if len(sub) >= 5:
            mu = float(sub["amount"].mean())
            sd = float(sub["amount"].std())
        else:
            subu = history[history["user_id"] == u]
            mu = float(subu["amount"].mean()) if len(subu) else float(history["amount"].mean())
            sd = float(subu["amount"].std()) if len(subu) else float(history["amount"].std())

        if not (sd == sd) or sd == 0:
            sd = 10.0

        amt = np.random.normal(mu, max(sd, 5.0))
        return round(float(max(1.0, amt)), 2)

    # Normal
    for _ in range(n_normal):
        u = int(np.random.choice(users))
        cat = choose_category_for_user(u)
        merchant = np.random.choice(merchants_by_cat[cat])
        amt = typical_amount(u, cat)

        rows.append({
            "date": str(date.today()),
            "user_id": u,
            "category": cat,
            "merchant": merchant,
            "amount": amt,
            "payment_type": pick_from_dist(pay_types, pay_probs),
            "day_part": pick_from_dist(day_parts, day_probs),
            "country": pick_from_dist(["CA","US","GB","FR","DE"], [0.90,0.07,0.01,0.01,0.01]),
        })

    # Suspicious patterns
    for _ in range(n_suspicious):
        u = int(np.random.choice(users))
        pattern = np.random.choice(["foreign_high", "night_online_spike", "electronics_spike"])

        if pattern == "foreign_high":
            cat = np.random.choice(["online", "electronics", "restaurant"])
            merchant = np.random.choice(merchants_by_cat[cat])
            amt = round(typical_amount(u, cat) * np.random.uniform(2.5, 5.0), 2)
            country = np.random.choice(["US","FR","GB","DE"])
            day_part = np.random.choice(["evening", "night"])

        elif pattern == "night_online_spike":
            cat = "online"
            merchant = np.random.choice(merchants_by_cat[cat])
            amt = round(typical_amount(u, cat) * np.random.uniform(2.0, 4.0), 2)
            country = np.random.choice(["CA","US"])
            day_part = "night"

        else:
            cat = "electronics"
            merchant = np.random.choice(merchants_by_cat[cat])
            amt = round(typical_amount(u, cat) * np.random.uniform(2.0, 4.5), 2)
            country = np.random.choice(["CA","US"])
            day_part = np.random.choice(["afternoon", "evening", "night"])

        rows.append({
            "date": str(date.today()),
            "user_id": u,
            "category": cat,
            "merchant": merchant,
            "amount": amt,
            "payment_type": "credit",
            "day_part": day_part,
            "country": country,
        })

    return pd.DataFrame(rows)


def top_reasons(model, X_row: pd.DataFrame, top_k=8):
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]

    X_trans = pre.transform(X_row)
    X_dense = X_trans.toarray() if hasattr(X_trans, "toarray") else np.asarray(X_trans)

    contrib = X_dense[0] * clf.coef_[0]
    names = pre.get_feature_names_out()

    idx = np.argsort(contrib)[::-1]
    out = []
    for i in idx:
        if contrib[i] <= 0:
            break
        out.append((names[i], float(contrib[i])))
        if len(out) >= top_k:
            break
    return out


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python train.py")

    history_path = Path(HISTORY_RAW)
    if not history_path.exists():
        raise FileNotFoundError(f"History CSV not found: {HISTORY_RAW}")

    model = joblib.load(MODEL_PATH)
    history = pd.read_csv(history_path)

    user_stats, uc_stats, user_cat_probs = compute_baselines(history)

    demo_raw = generate_demo(history, user_cat_probs, N_NORMAL, N_SUSPICIOUS)
    demo_feat = add_derived_features(demo_raw, user_stats, uc_stats)

    probs = model.predict_proba(demo_feat)[:, 1]
    preds = (probs >= THRESHOLD).astype(int)

    out = demo_raw.copy()
    out["prob_suspicious"] = probs
    out["prediction"] = np.where(preds == 1, "SUSPICIOUS", "NORMAL")
    out = out.sort_values("prob_suspicious", ascending=False).reset_index(drop=True)

    print(f"\nClassified {len(out)} auto-generated transactions with threshold of {THRESHOLD}")
    print(out[["user_id","category","merchant","amount","day_part","country","prediction","prob_suspicious"]].to_string(index=False))

    print("\n--- DATA classification reasons for top 3 ---")
    for i in range(min(3, len(out))):
        one_raw = out.iloc[i:i+1].drop(columns=["prob_suspicious","prediction"])
        one_feat = add_derived_features(one_raw, user_stats, uc_stats)

        p = float(model.predict_proba(one_feat)[0, 1])
        print(f"\n#{i+1}  prob={p:.3f}")
        print(one_raw[["user_id","category","merchant","amount","day_part","country"]].to_string(index=False))
        for name, score in top_reasons(model, one_feat, top_k=8):
            print(f"  + {name} (contribution={score:.3f})")


if __name__ == "__main__":
    main()
