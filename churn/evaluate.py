import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)


def profit(y_true, scores, threshold, cfg):
    """Expected profit in EUR if we contact everyone with score >= threshold."""
    money = cfg["business"]
    contacted = scores >= threshold
    returners_reached = y_true[contacted].sum()
    gain = returners_reached * money["repeat_margin_eur"] * money["offer_success_rate"]
    cost = contacted.sum() * money["contact_cost_eur"]
    return float(gain - cost)


def pick_threshold(y_true, scores, cfg):
    """Try many thresholds and keep the one with the highest profit."""
    thresholds = np.quantile(scores, np.linspace(0.5, 0.999, 200))
    profits = [profit(y_true, scores, t, cfg) for t in thresholds]
    return float(thresholds[int(np.argmax(profits))])


def lift_top_10_percent(y_true, scores):
    """How many times better than random are the top 10% of scores?"""
    n_top = max(1, int(len(y_true) * 0.10))
    top = np.argsort(-scores)[:n_top]
    return float(y_true[top].mean() / y_true.mean())


def evaluate(y_true, scores, threshold, cfg):
    contacted = scores >= threshold
    hits = int(y_true[contacted].sum())
    n_contacted = int(contacted.sum())

    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "pr_auc_if_random": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "lift_top_10_percent": lift_top_10_percent(y_true, scores),
        "threshold": float(threshold),
        "customers_contacted": n_contacted,
        "precision_at_threshold": hits / max(1, n_contacted),
        "recall_at_threshold": hits / max(1, int(y_true.sum())),
        "profit_eur": profit(y_true, scores, threshold, cfg),
        "profit_eur_if_we_contact_everyone": profit(y_true, scores, -1.0, cfg),
    }


def save_plots(y_true, scores, path, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    axes[0].plot(recall, precision, label=f"model (AP = {ap:.3f})")
    axes[0].axhline(y_true.mean(), linestyle="--", color="grey", label="random")
    axes[0].set_title("Precision-Recall curve")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()

    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    axes[1].plot(fpr, tpr, label=f"model (AUC = {auc:.3f})")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey", label="random")
    axes[1].set_title("ROC curve")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].legend()

    # profit if we contact the top x% of customers
    money = cfg["business"]
    order = np.argsort(-scores)
    shares = np.linspace(0.01, 1.0, 100)
    profits = []
    for share in shares:
        n = int(share * len(y_true))
        hits = y_true[order[:n]].sum()
        profits.append(hits * money["repeat_margin_eur"] * money["offer_success_rate"]
                       - n * money["contact_cost_eur"])
    axes[2].plot(shares * 100, profits)
    axes[2].axhline(0, linestyle="--", color="grey")
    axes[2].set_title("Expected profit by share contacted")
    axes[2].set_xlabel("% of customers contacted (best score first)")
    axes[2].set_ylabel("Profit (EUR)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)