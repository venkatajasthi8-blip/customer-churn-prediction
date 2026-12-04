import numpy as np
import pandas as pd

TARGET = "is_churned"
TIME_COL = "prediction_time"

CAT_COLS = ["main_payment_type", "main_category", "customer_state"]

NUM_COLS = [
    # transactions
    "payment_value", "n_payment_methods", "max_installments", "n_items",
    "items_price", "freight_value", "freight_ratio", "n_sellers",
    "n_categories", "avg_weight_g",
    # logistics logs (our stand-in for usage logs)
    "approval_hours", "carrier_days", "delivery_days", "estimated_days",
    "delay_days", "is_late",
    # satisfaction survey (our stand-in for support interactions)
    "review_score", "has_review", "has_comment", "comment_length",
    "survey_answer_hours",
    # timing
    "purchase_hour", "purchase_dow",
]


def most_common(values):
    counts = values.mode()
    if len(counts) == 0:
        return np.nan
    return counts.iloc[0]


def hours_between(later, earlier):
    return (later - earlier).dt.total_seconds() / 3600


def days_between(later, earlier):
    return (later - earlier).dt.total_seconds() / 86400


def payment_features(payments):
    grouped = payments.groupby("order_id")
    out = pd.DataFrame({
        "payment_value": grouped["payment_value"].sum(),
        "n_payment_methods": grouped["payment_type"].nunique(),
        "max_installments": grouped["payment_installments"].max(),
        "main_payment_type": grouped["payment_type"].agg(most_common),
    })
    return out.reset_index()


def item_features(items, products):
    items = items.merge(
        products[["product_id", "product_category_name", "product_weight_g"]],
        on="product_id", how="left",
    )
    grouped = items.groupby("order_id")
    out = pd.DataFrame({
        "n_items": grouped["order_item_id"].count(),
        "items_price": grouped["price"].sum(),
        "freight_value": grouped["freight_value"].sum(),
        "n_sellers": grouped["seller_id"].nunique(),
        "n_categories": grouped["product_category_name"].nunique(),
        "avg_weight_g": grouped["product_weight_g"].mean(),
        "main_category": grouped["product_category_name"].agg(most_common),
    })
    return out.reset_index()


def review_features(reviews):
    # some orders have more than one review, we keep the latest
    reviews = reviews.sort_values("review_answer_timestamp")
    reviews = reviews.drop_duplicates("order_id", keep="last").copy()

    reviews["has_comment"] = reviews["review_comment_message"].notna().astype(int)
    reviews["comment_length"] = reviews["review_comment_message"].fillna("").str.len()
    reviews["survey_answer_hours"] = hours_between(
        reviews["review_answer_timestamp"], reviews["review_creation_date"]
    )
    columns = ["order_id", "review_score", "has_comment", "comment_length",
               "survey_answer_hours", "review_comment_message", "review_answer_timestamp"]
    return reviews[columns]


def build_customer_table(tables, cfg):
    wait_days = cfg["data"]["wait_days"]
    horizon = pd.Timedelta(days=cfg["data"]["horizon_days"])

    # 1. keep delivered orders and number them for each customer (1st, 2nd, ...)
    customers = tables["customers"][["customer_id", "customer_unique_id", "customer_state"]]
    orders = tables["orders"].merge(customers, on="customer_id")
    orders = orders[orders["order_status"] == "delivered"]
    orders = orders.dropna(subset=["order_delivered_customer_date"])
    orders = orders.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    orders["order_number"] = orders.groupby("customer_unique_id").cumcount()
    data_end = orders["order_purchase_timestamp"].max()

    # 2. first order of every customer + date of their second order (if any)
    first = orders[orders["order_number"] == 0].copy()
    second = orders[orders["order_number"] == 1][["customer_unique_id", "order_purchase_timestamp"]]
    second = second.rename(columns={"order_purchase_timestamp": "second_purchase"})
    first = first.merge(second, on="customer_unique_id", how="left")

    # 3. prediction time and target
    first[TIME_COL] = first["order_delivered_customer_date"] + pd.Timedelta(days=wait_days)
    ordered_again_too_early = first["second_purchase"] <= first[TIME_COL]
    first = first[~ordered_again_too_early].copy()
    first[TARGET] = (
    first["second_purchase"].isna()
    | (first["second_purchase"] > first[TIME_COL] + horizon)
    ).astype(int)

    # only keep customers where we can see the whole 90 day window
    start_ok = first[TIME_COL] >= pd.Timestamp(cfg["data"]["min_prediction_date"])
    end_ok = first[TIME_COL] + horizon <= data_end
    first = first[start_ok & end_ok].copy()

    # 4. join the three sources
    first = first.merge(payment_features(tables["payments"]), on="order_id", how="left")
    first = first.merge(item_features(tables["items"], tables["products"]), on="order_id", how="left")
    first = first.merge(review_features(tables["reviews"]), on="order_id", how="left")

    # a survey answered after the prediction day is not known yet, so we hide it
    survey_cols = ["review_score", "has_comment", "comment_length",
                   "survey_answer_hours", "review_comment_message"]
    answered_too_late = first["review_answer_timestamp"] > first[TIME_COL]
    first.loc[answered_too_late, survey_cols] = np.nan
    first["has_review"] = first["review_score"].notna().astype(int)

    # 5. logistics features
    purchase = first["order_purchase_timestamp"]
    first["approval_hours"] = hours_between(first["order_approved_at"], purchase)
    first["carrier_days"] = days_between(first["order_delivered_carrier_date"], first["order_approved_at"])
    first["delivery_days"] = days_between(first["order_delivered_customer_date"], purchase)
    first["estimated_days"] = days_between(first["order_estimated_delivery_date"], purchase)
    first["delay_days"] = days_between(first["order_delivered_customer_date"], first["order_estimated_delivery_date"])
    first["is_late"] = (first["delay_days"] > 0).astype(int)

    # 6. a few simple extra features
    first["freight_ratio"] = first["freight_value"] / (first["items_price"] + 0.01)
    first["purchase_hour"] = purchase.dt.hour
    first["purchase_dow"] = purchase.dt.dayofweek
    first[CAT_COLS] = first[CAT_COLS].fillna("missing").astype(str)

    keep = ["customer_unique_id", "order_id", TIME_COL, TARGET, "review_comment_message"]
    keep = keep + CAT_COLS + NUM_COLS
    return first[keep].sort_values(TIME_COL).reset_index(drop=True)