# Cedent Retention Model

Predicting which cedents (insurance companies) will leave a reinsurer at treaty renewal, and deciding which ones are worth acting on first.

## Business problem

In reinsurance, the "customers" are cedents: insurance companies that pass part of their risk to a reinsurer through a treaty. Treaties come up for renewal every year, and at that moment a cedent either renews or moves to another reinsurer. Losing a cedent means losing its whole premium, and winning a new one costs far more than keeping an existing one.

The reinsurer needs to know **before renewal** which cedents are likely to leave, so it can act in time: discuss pricing, settle claims faster, or send a relationship manager.

## Approach

This is a supervised binary classification problem. A model learns from past renewals (renewed vs. left) and outputs a **probability of leaving** for each cedent. That probability is then turned into a business decision using costs, not a fixed 0.5 cutoff.

## Data

Real cedent data is confidential, so the notebook generates a **synthetic dataset** of 2,000 cedents (one row per cedent, about 22% churn, so the classes are imbalanced).

| Type | Columns |
|---|---|
| Identity | `cedent_id` (not used by the model) |
| Numeric | `years_rel`, `premium_m`, `loss_ratio`, `price_chg`, `big_claims`, `claim_days` |
| Category | `size`, `treaty_type`, `comp_offer` (competitor offer) |
| Target | `churn` (1 = left, 0 = renewed) |

Churn is generated from a risk score (largest weight on `price_chg`, then competitor offer and claim delay, with long relationships reducing risk), passed through a sigmoid, then a random coin flip adds noise. Because the data is synthetic, the results show how the method behaves, not how a real portfolio would perform.

## Pipeline

1. Setup and synthetic data generation
2. Data checks: size, types, missing values, duplicates, class balance
3. Preparation: encoding, stratified 80/20 train-test split
4. Baseline: Logistic Regression
5. Comparison: Logistic Regression, Random Forest, XGBoost
6. Threshold selection from business cost, then 5-fold cross-validation
7. Premium-aware decision rule
8. Model saved to `model.joblib`

## Results (test set, 400 cedents)

**Why accuracy is misleading here.** Predicting "everyone renews" already gives about 78% accuracy while catching no leavers. Logistic Regression at the default 0.5 threshold reaches 81% accuracy but only 39% recall; moving the threshold to 0.3 lifts recall to 71% (precision 54%) with almost the same accuracy.

**Model comparison** (5-fold CV AUC on the training set):

| Model | AUC |
|---|---|
| Logistic Regression | 0.848 ± 0.021 |
| Random Forest | 0.819 ± 0.028 |
| XGBoost | 0.816 ± 0.017 |

The differences are within noise, and Logistic Regression is competitive because the data was generated from a logistic process. On real data with non-linear interactions, tree models would likely do better, but a simple baseline should always be checked first.

**Decision strategies, total cost in million** (assumptions: a missed cedent costs 10% of its premium; each flag costs 0.2 million):

| Strategy | Cost |
|---|---|
| Do nothing | 136.9 |
| Flag everyone | 80.0 |
| Single threshold chosen by cross-validation (0.08) | 65.5 |
| **Premium-aware rule** (flag if probability × margin > action cost) | **44.9** |

The premium-aware rule catches 85% of the margin at risk (premium-weighted recall) while flagging 122 of 400 cedents. Its normal recall is only 52%, because it deliberately ignores small cedents whose margin is not worth the cost of acting.

Top drivers by XGBoost importance: price change, then competitor offer and claim settlement time, which matches how the data was built.

## Limitations

- Synthetic data, so absolute numbers are illustrative only.
- The cost figures are assumptions; in practice the finance team would provide them.
- The premium-aware rule assumes a flagged cedent always stays. Real retention actions succeed only part of the time, so the true savings would be lower.
- One test split of 400 rows; the cross-validated figures are more reliable than any single test number.
- The first cost-optimal threshold (0.31) was chosen on the test set and is optimistic; the cross-validated threshold avoids that.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook cedent_retention_model.ipynb
```

Or open the notebook in Google Colab and use **Runtime → Run all**. The notebook creates `cedents.csv` and `model.joblib` itself.

## Tech stack

Python, NumPy, pandas, scikit-learn, XGBoost, matplotlib, joblib.

## 30-second summary

"I built a model that predicts which cedents will leave a reinsurer at treaty renewal. On synthetic data with about 22% churn, accuracy was misleading, so I focused on recall and used cross-validation to compare Logistic Regression, Random Forest and XGBoost. The key step was turning probabilities into decisions using cost: a rule that flags a cedent when its probability times its margin exceeds the cost of acting cut total cost from 136.9 to 44.9 million, compared with 65.5 for a single threshold."
