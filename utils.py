import numpy as np
import pandas as pd

# -----------------------------
# BASIC PRICE CLEANING
# -----------------------------
def clean_price(df):
    df["price"] = (
        df["price"].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.dropna(subset=["price"])


# -----------------------------
# FULL DATA CLEANING
# -----------------------------
def clean_data(df):
    df = clean_price(df)

    # Convert numeric columns properly
    num_cols = ["accommodates", "bathrooms", "bedrooms", "beds"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop missing
    df = df.dropna(subset=[
        "accommodates", "bathrooms",
        "bedrooms", "beds",
        "room_type", "neighbourhood_cleansed"
    ])

    # Remove invalid values
    df = df[
        (df["accommodates"] > 0) &
        (df["bedrooms"] > 0) &
        (df["beds"] > 0) &
        (df["bathrooms"] > 0)
    ]

    # FIX #2 — cast to int AFTER dropping NaNs so range() works safely
    for col in num_cols:
        df[col] = df[col].astype(int)

    # FIX #1 — preserve original casing for model compatibility;
    # store lowercased copies only for filtering/display
    df["room_type"] = df["room_type"].astype(str).str.strip()
    df["neighbourhood_cleansed"] = df["neighbourhood_cleansed"].astype(str).str.strip()

    # Lowercase copies used only for filtering (FIX #3)
    df["room_type_lower"] = df["room_type"].str.lower()
    df["neighbourhood_lower"] = df["neighbourhood_cleansed"].str.lower()

    # Remove price outliers
    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    df = df[(df["price"] >= q1 - 1.5 * iqr) & (df["price"] <= q3 + 1.5 * iqr)]

    df["price_log"] = np.log1p(df["price"])

    return df.reset_index(drop=True)


# -----------------------------
# PREDICTION
# -----------------------------
def predict_price(model, input_data):
    log_price = model.predict(input_data)[0]
    return float(np.expm1(log_price))


# -----------------------------
# RECOMMENDATIONS
# FIX #3 — use lowercase columns for comparison, not re-calling .lower() on mixed-case data
# -----------------------------
def get_recommendations(df, price, room_type, neighbourhood):
    low = price - max(20, price * 0.15)
    high = price + max(20, price * 0.15)
    low = max(low, df["price"].quantile(0.05))
    high = min(high, df["price"].quantile(0.95))

    filtered = df[
        (df["price"] >= low) &
        (df["price"] <= high)
    ].copy()

    # FIX #3 — compare against pre-lowercased columns
    filtered = filtered[
        (filtered["room_type_lower"] == room_type.lower()) &
        (filtered["neighbourhood_lower"] == neighbourhood.lower())
    ]

    if filtered.empty:
        filtered = df.sample(min(6, len(df)))

    return filtered.head(6), low, high
