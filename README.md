# Customer Churn Prediction

**An end-to-end machine learning project for identifying customer retention patterns using the Olist Brazilian E-Commerce dataset.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-Model-green)
![Prefect](https://img.shields.io/badge/Prefect-Workflow-purple)
![Project Version](https://img.shields.io/badge/version-0.2.0-blue)

---

## 1. Project Overview

Customer retention is an important challenge for e-commerce businesses. Understanding which customers are likely to make another purchase can help businesses improve customer engagement and retention strategies.

This project develops a machine learning pipeline using the **Olist Brazilian E-Commerce dataset (2016–2018)** to analyze customer purchasing behavior and predict whether customers will return within a defined period.

The project covers the end-to-end machine learning workflow, including:

- Data preparation and feature engineering
- Customer-level prediction dataset creation
- Time-based training, validation, and testing
- Handling severe class imbalance
- Model comparison and hyperparameter tuning
- Model evaluation and business-oriented analysis
- Workflow orchestration using Prefect
- Experiment outputs and prediction exports

## 2. Business Problem

E-commerce businesses need to understand customer purchasing behavior to make better retention decisions.

The main objective is to identify customers who are unlikely to make another purchase within 90 days after their first delivered order.

This can help businesses:

- Understand customer retention patterns.
- Identify potentially inactive customers.
- Prioritize customer engagement campaigns.
- Evaluate the potential business impact of retention strategies.

## 3. Dataset

This project uses the publicly available **Olist Brazilian E-Commerce dataset**.

The dataset contains information about orders, customers, payments, products, sellers, reviews, and delivery activity.

The project combines multiple dataset tables to create a customer-level feature dataset.

**Dataset characteristics:**

| Attribute | Description |
|---|---|
| Source | Olist Brazilian E-Commerce |
| Period | 2016–2018 |
| Prediction unit | Customer |
| Feature dataset | 69,076 rows |
| Prediction horizon | 90 days |

## 4. Target Definition

The target variable is `is_churned`.

It is defined using the customer's second delivered purchase:

- `1` — No second delivered purchase within 90 days after the prediction date.
- `0` — A second delivered purchase occurred within 90 days.

The prediction date is set 14 days after the customer's first delivered order. The model then predicts whether the customer will make a second delivered purchase within the following 90 days.

The dataset excludes customers whose second delivered purchase occurred on or before the prediction date. It also excludes observations without a complete 90-day outcome window.

**Observed target distribution:**

| Target | Percentage |
|---|---:|
| Churned (1) | 99.12% |
| Retained (0) | 0.88% |

This represents a highly imbalanced classification problem.

## 5. Feature Engineering

The project creates customer-level features using order, payment, product, delivery, and review information.

Examples include:

**Purchase and payment features**
- Payment value
- Number of payment methods
- Maximum installments
- Number of items
- Item price
- Freight value

**Product features**
- Number of sellers
- Number of product categories
- Average product weight
- Main product category

**Delivery features**
- Approval time
- Carrier delivery time
- Actual delivery time
- Estimated delivery time
- Delivery delay
- Late delivery indicator

**Review features**
- Review score
- Review availability
- Comment availability
- Comment length
- Survey response time

**Customer and time features**
- Customer state
- Purchase hour
- Purchase day of week

The feature engineering process also considers prediction-time availability to reduce information leakage.

## Optional LLM-Based Sentiment Analysis

The project includes an optional sentiment analysis component using the Anthropic API to analyze Portuguese customer reviews.

This feature can generate sentiment scores between -1 (very negative) and 1 (very positive).

**Important:**
- LLM sentiment analysis is disabled by default in `configs/config.yaml`.
- The main machine learning pipeline does not require an Anthropic API key.
- To enable this feature, set `llm.enabled` to `true` in the configuration file.
- Set your Anthropic API key in the `ANTHROPIC_API_KEY` environment variable.
- API usage may incur additional costs.
- Generated sentiment scores are cached in the configured interim data directory to avoid repeatedly processing the same reviews.

## 6. Machine Learning Approach

The project uses a time-based validation strategy rather than a random train-test split.

This better reflects how a model would perform when predicting future customer behavior using historical data.

### Data splitting

- Training set: Historical customer observations
- Validation set: Later observations used for model selection and threshold selection
- Test set: Held-out future observations for final evaluation

### Models evaluated

- Logistic Regression with class weighting
- LightGBM with class weighting
- LightGBM with SMOTE oversampling
- Tuned LightGBM using Optuna

The pipeline includes:

- Missing-value imputation
- Numerical feature scaling
- Categorical feature encoding
- Rare-category handling
- Feature selection
- Class imbalance handling
- Model training and prediction

### Hyperparameter tuning

Optuna is used to tune LightGBM hyperparameters.

Average Precision for the minority retention class is used as the optimization metric.

## 7. Model Results

The latest experiment selected Logistic Regression with class weighting.

### Model comparison

| Model | Validation Average Precision |
|---|---:|
| Logistic Regression (class weight) | 0.013488 |
| Tuned LightGBM | 0.012751 |
| LightGBM (SMOTE) | 0.011961 |
| LightGBM (class weight) | 0.010350 |

### Final test evaluation

| Metric | Result |
|---|---:|
| Retention PR-AUC | 0.01334 |
| Retention baseline | 0.00820 |
| Retention ROC-AUC | 0.55110 |
| Retention top-10% lift | 1.558 |
| Customers in test set | 14,886 |

The retention PR-AUC is approximately 1.63 times the baseline.

The top 10% of customers ranked by predicted retention probability have approximately 1.56 times the overall retention rate.

However, the ROC-AUC of 0.551 indicates that the model has only modest ranking ability.

These results show that identifying the minority retention class remains challenging.

## 8. Business Evaluation

The project also includes a simplified campaign-profit calculation.

It estimates the potential financial impact of contacting customers based on predicted churn risk.

The calculation uses configurable assumptions such as:

- Repeat purchase margin
- Offer success rate
- Customer contact cost

In the latest test evaluation:

| Metric | Result |
|---|---:|
| Estimated campaign profit | €40,698.90 |
| Estimated profit contacting everyone | €87,095.40 |

**Important:** These are assumption-based estimates, not measured business results. Because the model's predictive performance is modest, the estimates should not be interpreted as proof that a targeted campaign would generate actual profit.

A real business evaluation would require validated campaign assumptions and ideally a controlled experiment.

## 9. Project Structure

```text
churn-project/
│
├── churn/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── evaluate.py
│   ├── features.py
│   ├── llm.py
│   ├── models.py
│   ├── splits.py
│   ├── train_flow.py
│   └── tuning.py
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── interim/
│
├── flows/
│   └── __init__.py
│
├── reports/
│   └── run_*/
│
├── tests/
│   └── test_splits.py
│
├── requirements.txt
└── README.md
```

**Folder descriptions:**

- `churn/` — Data processing, feature engineering, model training, tuning, and evaluation modules.
- `configs/` — YAML configuration files.
- `data/raw/` — Original dataset files.
- `data/interim/` — Intermediate processed data.
- `flows/` — Workflow package.
- `reports/` — Experiment results, evaluation charts, metrics, and predictions.
- `tests/` — Automated tests.

## 10. Installation and Execution

### Requirements

- Python 3.10
- pip
- Git

### Clone the repository

```bash
git clone https://github.com/venkatajasthi8-blip/customer-churn-prediction.git
cd customer-churn-prediction
```

### Create a virtual environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure the dataset

1. Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle.
2. Extract the downloaded ZIP file.
3. Place the following six CSV files inside `data/raw/`:

```text
data/raw/
├── olist_orders_dataset.csv
├── olist_customers_dataset.csv
├── olist_order_payments_dataset.csv
├── olist_order_items_dataset.csv
├── olist_products_dataset.csv
└── olist_order_reviews_dataset.csv
```

4. Check `configs/config.yaml` to confirm the configured raw data directory.

**Note:** The raw dataset is not included in this GitHub repository. You must download it separately before running the pipeline.

### Run the pipeline

```bash
python -m churn.train_flow
```

The Prefect workflow executes the training and evaluation pipeline.

Generated reports include:

- `config_used.yaml`
- `model_comparison.csv`
- `metrics.json`
- `evaluation.png`
- `predictions.csv`
- `selected_features.csv`

## 11. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| LightGBM | Gradient boosting |
| Imbalanced-learn | Class imbalance handling |
| Optuna | Hyperparameter optimization |
| Feature-engine | Feature preprocessing |
| Prefect | Workflow orchestration |
| Matplotlib | Data visualization |
| PyYAML | Configuration management |
| Pytest | Testing |
| Git | Version control |

## 12. Limitations and Future Improvements

The current model has modest predictive performance, particularly for identifying retained customers.

Potential improvements include:

- Investigating alternative churn definitions.
- Testing additional customer behavioral features.
- Improving minority-class prediction.
- Evaluating different classification algorithms.
- Performing probability calibration.
- Testing campaign thresholds using realistic business assumptions.
- Validating campaign effectiveness through A/B testing.
- Improving experiment tracking and model monitoring.

The current target is based on a second delivered purchase, so it does not necessarily capture every repeat order or all forms of customer inactivity.

## 13. Project Version

**Current version:** `v0.2.0`

Version history:

- `v0.1.0` — Initial machine learning pipeline.
- `v0.2.0` — Improved churn target, model comparison, and evaluation pipeline.

---

## Author

Developed as an end-to-end machine learning and customer analytics portfolio project.