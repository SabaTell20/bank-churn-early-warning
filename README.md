# Bank Customer Churn Early-Warning System

An end-to-end machine-learning system that predicts which retail bank customers are likely to leave, explains **why** for each customer, and turns the scores into a prioritised retention list with an estimated business value, ready for a Power BI dashboard.

> **Headline result:** contacting the **top 20%** highest-risk customers reaches **63% of all churners** (3.2× better than random targeting) and **€23.6M** of their balances in the test sample.

## Power BI Dashboard

![Power BI churn early-warning dashboard](outputs/figures/dashboard.png)

The dashboard reads `outputs/churn_risk_scores_powerbi.csv`. Open `churn_dashboard.pbix` in Power BI Desktop to explore it.

---

## 1. Business problem

Losing a customer costs a bank more than one account. The deposits leave, fee income stops, and the chance to sell more products is gone. Retention teams can only contact a limited number of customers, so the bank needs to know:

1. **Who** is likely to leave? (a churn probability for every customer)
2. **Why?** (the drivers behind each score, so staff know what to say)
3. **Where to start?** (a ranked list and the value of acting on it)

## 2. Data

| | |
|---|---|
| Source | `Churn_Modelling.csv`, a public, anonymised dataset of 10,000 retail bank customers in France, Germany and Spain ([Kaggle: Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)). Not included in this repo; see [Get the data](#get-the-data) |
| Target | `Exited` (1 = customer left the bank) |
| Churn rate | **20.4%** (2,037 churners, 7,963 stayers), so the classes are imbalanced |
| Features | CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary |
| Quality | No missing values, no duplicate customers |
| Not used | `RowNumber`, `CustomerId`, `Surname`. These are identifiers, not behaviour. `Surname` is never exported (GDPR data minimisation) |

## 3. Approach

| Step | What was done | Why it matters |
|---|---|---|
| **Exploration** | Churn rates by segment, distributions, correlation | Found non-linear patterns (age, number of products) before modelling |
| **Preparation** | One-hot encoding, scaling and a stratified 80/20 split, all inside a scikit-learn `Pipeline` | Prevents data leakage: transformations are fitted on training data only, and re-fitted in every CV fold |
| **Modelling** | Logistic regression (baseline), decision tree, random forest, XGBoost. Small grid search, 5-fold stratified CV, selected on PR-AUC | Fair comparison of simple and complex models |
| **Imbalance** | Class weights vs no weights; decision threshold tuned on out-of-fold predictions | The default 0.5 cut-off misses most churners |
| **Calibration** | Checked that predicted probabilities match real churn rates | Needed for money-based estimates and risk segments |
| **Evaluation** | Test set used **once**: confusion matrix, precision, recall, F1, ROC-AUC, PR curve | Honest estimate of real-world performance |
| **Explainability** | SHAP: global drivers plus individual explanations | Regulation (GDPR, EU AI Act, model-risk rules like SR 11-7 / PRA SS1/23), staff trust, fairness review |
| **Business impact** | Campaign simulation on the test set vs random targeting, with stated assumptions and sensitivity analysis | Turns model metrics into customers and euros |
| **Deployment output** | Out-of-fold scores, segments, reasons and actions for all 10,000 customers, exported to CSV; production model saved | Feeds a Power BI dashboard |

## 4. Model comparison

**Test set** (2,000 unseen customers, 407 churners). Each model uses its own threshold, tuned on out-of-fold training predictions.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **XGBoost (selected)** | **0.865** | **0.871** | **0.720** | 0.611 | **0.661** | 0.635 |
| Random Forest | 0.860 | 0.864 | 0.708 | **0.653** | 0.619 | **0.636** |
| Decision Tree | 0.838 | 0.845 | 0.646 | 0.570 | 0.634 | 0.600 |
| Logistic Regression (baseline) | 0.763 | 0.775 | 0.479 | 0.442 | 0.590 | 0.505 |

- **Why XGBoost:** it is the best at **ranking** customers (highest ROC-AUC and PR-AUC), which is what a "top-N% riskiest" list needs. It also has the highest recall, and it overfits much less than random forest (train-vs-CV ROC-AUC gap 0.023 vs 0.083), which ties with it on F1.
- **Why not class weights:** after threshold tuning, weighted and unweighted XGBoost reach the same F1 (0.632 vs 0.634). The weighted version over-predicts risk (average 0.375 vs an actual churn rate of 0.204), while the unweighted one is well calibrated (0.203).
- **Threshold:** 0.29 instead of 0.50. On the test set this catches **269 of 407 churners instead of 197** (+72), at the cost of 122 more false alarms. Accuracy falls from 0.870 to 0.846 even though the model is more useful, which is why accuracy is not used to judge it.
- **Generalisation:** the test scores match cross-validation (F1 0.635 vs 0.634), so the model did not just memorise the training data.

| Confusion matrix (test, threshold 0.29) | Predicted: stay | Predicted: churn |
|---|---|---|
| **Actually stayed** | 1,422 | 171 (false alarms) |
| **Actually churned** | 138 (missed) | **269 (caught)** |

![Model comparison](outputs/figures/06_model_comparison_cv.png)
![ROC and PR curves](outputs/figures/11_roc_pr_curves.png)

## 5. Key insights: what drives churn

Ranked by SHAP importance (mean |SHAP| on the test set): **Age 0.82 · NumOfProducts 0.78 · IsActiveMember 0.36 · Geography 0.27 · Gender 0.22 · Balance 0.17**. Tenure, credit card and salary have little effect.

| Driver | Finding |
|---|---|
| **Age** | Churn rises from 7.5% (ages 18–30) to **56.2% (51–60)**, then drops to 24.8% (61+) |
| **Number of products** | U-shaped: 1 product 27.7%, **2 products 7.6%**, 3 products 82.7%, 4 products 100% (60 customers) |
| **Activity** | Inactive members churn at 26.9% vs 14.3% for active members |
| **Geography** | **Germany 32.4%**, twice France (16.2%) and Spain (16.7%) |
| **Gender** | Female 25.1% vs male 16.5% |
| **Balance** | Churners hold *more* money (median €109k vs €92k), so churn takes deposits with it |

**Typical churner:** aged 40–60, inactive, holding one product (or 3+), with a meaningful balance, often in Germany.

![SHAP drivers](outputs/figures/13_shap_beeswarm.png)

**Individual explanations (example, test set):** customer 15679249, churn probability 95.5%. Top reasons: age 57, credit score 351, inactive member. The waterfall charts for three high-risk customers are in `outputs/figures/15_shap_customer_*.png`.

**Fairness note:** Gender is the 5th strongest driver. It is shown in the reasons for transparency, but **Age and Gender are never used to choose a retention action**. Whether Gender should stay in the model is flagged as a compliance decision.

## 6. Business impact

Simulated on the 2,000 test customers (407 churners holding €36.7M), compared with random targeting of the same number of customers.

| Campaign: top 20% riskiest (400 customers) | Model | Random |
|---|---|---|
| Churners caught | **257 (63.1%)** | ~81 (20%) |
| Contacted customers who really churn | **64.2%** | 20.4% |
| Churner balance reached | **€23.6M** | €7.3M |
| Balance kept (30% retention success) | **€7.1M** | €2.2M |

- **Lift of 3.16×:** a call from the model's list is three times more likely to reach a real churner.
- **Whole bank (×5):** about **€35.4M of balance kept** for a campaign of about 2,000 contacts (about €100k). At a 1.5% margin, that is about €0.53M a year.
- **Sensitivity:** with only 10% retention success, the whole-bank estimate is still about €11.8M kept (€8.1M more than random targeting).
- **Ranking by expected balance at risk** (probability × balance) reaches €27.1M instead of €23.6M of churner balance, but catches fewer churners (215 vs 257). It is a business choice: save the most customers, or save the most deposits.

| Campaign size | Churners caught | Precision | Lift |
|---|---|---|---|
| Top 5% | 22.9% | 93.0% | 4.57× |
| Top 10% | 42.3% | 86.0% | 4.23× |
| Top 20% | 63.1% | 64.2% | 3.16× |
| Top 30% | 76.2% | 51.7% | 2.54× |
| Top 50% | 89.9% | 36.6% | 1.80× |

![Gains curve](outputs/figures/16_gains_curve.png)

**Assumptions:** (A1) balances are in euros (the dataset does not say); (A2) a churner's whole balance leaves; (A3) **30% of contacted churners are retained**, tested from 10% to 50%; (A4) €50 per contact; (A5) 1.5% yearly margin on balances; (A6) the test set is scaled ×5 to the full customer base. These are illustrative. The real effect should be measured with an **A/B test** (contact a random half of the high-risk list and compare churn).

## 7. Power BI export

`outputs/churn_risk_scores_powerbi.csv` has one row per customer (10,000 × 23), scored **out-of-fold**: every customer is scored by a model that never saw them during training (all-customer ROC-AUC 0.868, PR-AUC 0.709).

| Risk segment | Rule | Customers | Actual churn rate | Share of all churners |
|---|---|---|---|---|
| **High** | probability ≥ 0.50 | 1,246 (12.5%) | 77.3% | 47.3% |
| **Medium** | 0.29–0.50 | 922 (9.2%) | 39.5% | 17.9% |
| **Low** | < 0.29 | 7,832 (78.3%) | 9.1% | 34.9% |

Key columns: `ChurnProbability`, `RiskSegment`, `RiskRank`, `ExpectedBalanceAtRisk`, `TopReason`, `Reason2`, `Reason3`, `SuggestedAction`, and `ActualExited` (historical, for validation only). The full definitions are in `outputs/powerbi_data_dictionary.csv`.

## 8. Project structure

```
bank-churn-early-warning/
├── churn_dashboard.pbix                 Power BI dashboard
├── data/
│   └── Churn_Modelling.csv              raw data: download it yourself (not in the repo)
├── notebooks/
│   └── churn_early_warning.ipynb        the full analysis, Steps 1–9
├── outputs/
│   ├── figures/                         all charts (PNG)
│   ├── churn_risk_scores_powerbi.csv    scores, segments and reasons for Power BI
│   ├── powerbi_data_dictionary.csv      column definitions
│   └── churn_model.joblib               production model plus threshold
├── requirements.txt                     pinned library versions
└── README.md
```

## 9. How to run (Windows, PowerShell)

### Get the data

The dataset is not included in this repository. To get it:

1. Download **`Churn_Modelling.csv`** from Kaggle: <https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling> (a free Kaggle account is needed).
2. Place it here, keeping the exact file name: `data/Churn_Modelling.csv`
3. Check it: the file has 10,000 rows and 14 columns, starting with `RowNumber, CustomerId, Surname`.

### Set up and run

Requires Python 3.12. From the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name bank-churn --display-name "Bank Churn (.venv)"
.\.venv\Scripts\jupyter.exe notebook notebooks\churn_early_warning.ipynb
```

Select the **"Bank Churn (.venv)"** kernel and choose *Run All*. To run the whole notebook without opening it (this regenerates every figure and output file):

```powershell
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\churn_early_warning.ipynb
```

All randomness is fixed (`RANDOM_STATE = 42`), so the results are reproducible.

**Score new customers with the saved model:**

```python
import joblib, pandas as pd
bundle = joblib.load("outputs/churn_model.joblib")
new = pd.read_csv("new_customers.csv")[bundle["features"]]
proba = bundle["pipeline"].predict_proba(new)[:, 1]
flagged = proba >= bundle["threshold"]
```

## 10. Limitations and next steps

- **One snapshot in time:** the data has no dates, so the model cannot use behaviour trends (for example falling balances or fewer logins). Transaction history would be the biggest improvement.
- **Assumed business values:** retention success, cost and margin should be replaced with real campaign data from an A/B test.
- **Fairness:** review whether Gender (and Geography) should stay in the model with compliance, and measure the performance cost of removing them.
- **Monitoring:** in production, track drift in the input data and monthly precision and recall, and retrain when they degrade.
- **Uplift modelling:** the next step after "who will leave" is "who will stay *because* we contacted them".
