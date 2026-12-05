import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def profit(y_true, scores, threshold, cfg):
    """Estimate campaign profit when contacting high-churn-risk customers."""
    money = cfg["business"]
    contacted = scores >= threshold

    churners_reached = y_true[contacted].sum()

    gain = (
        churners_reached
        * money["repeat_margin_eur"]
        * money["offer_success_rate"]
    )
    cost = contacted.sum() * money["contact_cost_eur"]

    return float(gain - cost)



def pick_threshold(y_true, scores, cfg):
    """Choose the threshold with the highest estimated validation profit."""

    scores = np.asarray(scores)

    if len(scores) == 0:
        raise ValueError("Cannot select a threshold with empty scores.")

    if not np.all(np.isfinite(scores)):
        raise ValueError("Prediction scores contain invalid values.")

    # Test every unique score as a possible threshold.
    thresholds = np.unique(scores)

    # Also include a threshold that contacts nobody.
    no_contact_threshold = np.nextafter(scores.max(), np.inf)
    thresholds = np.append(thresholds, no_contact_threshold)

    # Calculate estimated profit for every possible campaign size.
    profits = [
        profit(y_true, scores, threshold, cfg)
        for threshold in thresholds
    ]

    # Return the threshold with the highest estimated profit.
    best_index = int(np.argmax(profits))

    return float(thresholds[best_index])



def lift_top_10_percent(y_true, scores):
    """Measure how well the model identifies the rare retained customers."""
    n_top = max(1, int(len(y_true) * 0.10))
    top = np.argsort(-scores)[:n_top]

    return float(y_true[top].mean() / y_true.mean())


def evaluate(y_true, churn_scores, threshold, cfg):
    """Evaluate retention identification and churn campaign targeting."""
    retention_true = 1 - y_true
    retention_scores = 1.0 - churn_scores

    contacted = churn_scores >= threshold
    hits = int(y_true[contacted].sum())
    n_contacted = int(contacted.sum())

    return {
        "retention_pr_auc": float(
            average_precision_score(retention_true, retention_scores)
        ),
        "retention_baseline": float(retention_true.mean()),
        "retention_roc_auc": float(
            roc_auc_score(retention_true, retention_scores)
        ),
        "retention_lift_top_10_percent": lift_top_10_percent(
            retention_true, retention_scores
        ),
        "churn_threshold": float(threshold),
        "customers_contacted": n_contacted,
        "churn_precision_at_threshold": hits / max(1, n_contacted),
        "churn_recall_at_threshold": hits / max(1, int(y_true.sum())),
        "estimated_profit_eur": profit(
            y_true, churn_scores, threshold, cfg
        ),
        "estimated_profit_eur_if_contact_nobody": profit(
            y_true, churn_scores, np.inf, cfg
       ),
        "estimated_profit_eur_if_contact_nobody": profit(
            y_true, churn_scores, np.inf, cfg
       ),
        "estimated_profit_eur_if_contact_everyone": profit(
            y_true, churn_scores, -np.inf, cfg
       ),
    }


def save_plots(y_true, churn_scores, path, cfg):
    """Save retention-performance and churn-campaign evaluation charts."""
    retention_true = 1 - y_true
    retention_scores = 1.0 - churn_scores

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    precision, recall, _ = precision_recall_curve(
        retention_true, retention_scores
    )
    ap = average_precision_score(retention_true, retention_scores)

    axes[0].plot(recall, precision, label=f"model (AP = {ap:.3f})")
    axes[0].axhline(
        retention_true.mean(),
        linestyle="--",
        color="grey",
        label="random",
    )
    axes[0].set_title("Retention Precision-Recall curve")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()

    fpr, tpr, _ = roc_curve(retention_true, retention_scores)
    auc = roc_auc_score(retention_true, retention_scores)

    axes[1].plot(fpr, tpr, label=f"model (AUC = {auc:.3f})")
    axes[1].plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="grey",
        label="random",
    )
    axes[1].set_title("Retention ROC curve")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].legend()

    money = cfg["business"]
    order = np.argsort(-churn_scores)
    shares = np.linspace(0.01, 1.0, 100)
    profits = []

    for share in shares:
        n = max(1, int(share * len(y_true)))
        churners_reached = y_true[order[:n]].sum()

        estimated_gain = (
            churners_reached
            * money["repeat_margin_eur"]
            * money["offer_success_rate"]
        )
        contact_cost = n * money["contact_cost_eur"]

        profits.append(estimated_gain - contact_cost)

    axes[2].plot(shares * 100, profits)
    axes[2].axhline(0, linestyle="--", color="grey")
    axes[2].set_title("Estimated campaign profit")
    axes[2].set_xlabel("% of customers contacted (highest churn risk first)")
    axes[2].set_ylabel("Estimated profit (EUR)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)