import pandas as pd


def load_tables(raw_dir):
    """Read the csv files we need and return them in a dictionary."""
    tables = {}

    tables["orders"] = pd.read_csv(
        f"{raw_dir}/olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    tables["customers"] = pd.read_csv(f"{raw_dir}/olist_customers_dataset.csv")
    tables["payments"] = pd.read_csv(f"{raw_dir}/olist_order_payments_dataset.csv")
    tables["items"] = pd.read_csv(f"{raw_dir}/olist_order_items_dataset.csv")
    tables["products"] = pd.read_csv(f"{raw_dir}/olist_products_dataset.csv")
    tables["reviews"] = pd.read_csv(
        f"{raw_dir}/olist_order_reviews_dataset.csv",
        parse_dates=["review_creation_date", "review_answer_timestamp"],
    )
    return tables