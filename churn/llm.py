
import json
import math
import os

import anthropic
import pandas as pd


def rate_batch(client, model, texts):
    """Return validated sentiment scores for a batch of reviews."""

    numbered = "\n".join(
        f"{i}. {text}" for i, text in enumerate(texts)
    )

    prompt = (
        "Rate the sentiment of each Portuguese customer review from "
        "-1 (very negative) to 1 (very positive). "
        "Answer with only a JSON list of numbers, one per review, "
        "in the same order.\n\n" + numbered
    )

    reply = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )

    try:
        scores = json.loads(reply.content[0].text)
    except (json.JSONDecodeError, IndexError, AttributeError, TypeError):
        return [None] * len(texts)

    if not isinstance(scores, list) or len(scores) != len(texts):
        return [None] * len(texts)

    validated_scores = []

    for score in scores:
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not -1 <= score <= 1
        ):
            validated_scores.append(None)
        else:
            validated_scores.append(float(score))

    return validated_scores


def add_llm_sentiment(df, cfg):
    """Add cached or newly generated review sentiment scores."""

    interim_dir = cfg["paths"]["interim_dir"]
    cache_file = os.path.join(interim_dir, "llm_sentiment.csv")

    if os.path.exists(cache_file):
        cache = pd.read_csv(cache_file)
    else:
        cache = pd.DataFrame(
            columns=["order_id", "llm_sentiment"]
        )

    has_text = df["review_comment_message"].notna()
    not_scored_yet = ~df["order_id"].isin(cache["order_id"])

    todo = df[has_text & not_scored_yet].head(
        cfg["llm"]["max_comments"]
    )

    # Avoid creating an API client if there are no reviews to process.
    if todo.empty:
        cache["llm_sentiment"] = pd.to_numeric(
            cache["llm_sentiment"], errors="coerce"
        )
        return df.merge(cache, on="order_id", how="left")

    batch_size = cfg["llm"]["batch_size"]

    if batch_size <= 0:
        raise ValueError("LLM batch_size must be greater than zero.")

    client = anthropic.Anthropic()
    new_parts = []

    for start in range(0, len(todo), batch_size):
        batch = todo.iloc[start:start + batch_size]

        texts = [
            str(text).replace("\n", " ")[:300]
            for text in batch["review_comment_message"]
        ]

        scores = rate_batch(
            client,
            cfg["llm"]["model"],
            texts,
        )

        new_parts.append(
            pd.DataFrame({
                "order_id": batch["order_id"].values,
                "llm_sentiment": scores,
            })
        )

    if new_parts:
        cache = pd.concat(
            [cache] + new_parts,
            ignore_index=True,
        )

        # Create the cache directory before saving.
        os.makedirs(interim_dir, exist_ok=True)

        cache.to_csv(cache_file, index=False)

    cache["llm_sentiment"] = pd.to_numeric(
        cache["llm_sentiment"], errors="coerce"
    )

    return df.merge(cache, on="order_id", how="left")
