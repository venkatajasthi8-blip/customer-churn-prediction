import json
import os

import anthropic
import pandas as pd


def rate_batch(client, model, texts):
    numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(texts))
    prompt = (
        "Rate the sentiment of each Portuguese customer review from -1 (very negative) "
        "to 1 (very positive). Answer with only a JSON list of numbers, one per review, "
        "in the same order.\n\n" + numbered
    )
    reply = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        scores = json.loads(reply.content[0].text)
    except json.JSONDecodeError:
        return [None] * len(texts)

    if len(scores) != len(texts):
        return [None] * len(texts)
    return scores


def add_llm_sentiment(df, cfg):
    cache_file = cfg["paths"]["interim_dir"] + "/llm_sentiment.csv"
    if os.path.exists(cache_file):
        cache = pd.read_csv(cache_file)
    else:
        cache = pd.DataFrame({"order_id": [], "llm_sentiment": []})

    has_text = df["review_comment_message"].notna()
    not_scored_yet = ~df["order_id"].isin(cache["order_id"])
    todo = df[has_text & not_scored_yet].head(cfg["llm"]["max_comments"])

    client = anthropic.Anthropic()   # takes the key from the environment
    batch_size = cfg["llm"]["batch_size"]
    new_parts = []

    for start in range(0, len(todo), batch_size):
        batch = todo.iloc[start:start + batch_size]
        texts = [str(t).replace("\n", " ")[:300] for t in batch["review_comment_message"]]
        scores = rate_batch(client, cfg["llm"]["model"], texts)
        new_parts.append(pd.DataFrame({"order_id": batch["order_id"].values,
                                       "llm_sentiment": scores}))

    if new_parts:
        cache = pd.concat([cache] + new_parts, ignore_index=True)
        cache.to_csv(cache_file, index=False)

    cache["llm_sentiment"] = pd.to_numeric(cache["llm_sentiment"], errors="coerce")
    return df.merge(cache, on="order_id", how="left")