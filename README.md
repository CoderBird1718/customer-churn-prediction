# Customer Churn Prediction

Predicts whether a telecom customer will leave, compares three classifiers, explains the main churn drivers, and serves predictions through a Streamlit app.

## Problem
Acquiring a new customer costs far more than keeping an existing one. This project flags customers likely to churn so a retention team can act early.

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 20 features). Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and save it as `data/telco_churn.csv`.

## Approach
1. Cleaning: fix blank `TotalCharges`, drop `customerID`, encode target.
2. Preprocessing: scaling for numeric columns, one-hot encoding for categorical columns (inside a scikit-learn `Pipeline`, so there is no data leakage).
3. Class imbalance (~27% churn) handled with `class_weight="balanced"`.
4. Models compared: Logistic Regression, Random Forest, Gradient Boosting.
5. Metrics: ROC-AUC, accuracy, precision, recall, F1 on a stratified 20% test set.
6. Explainability: permutation importance on the raw features.

## Results
Evaluated on a stratified 20% test set (Telco Customer Churn, 7,043 customers).

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Gradient Boosting | 0.8433 | 0.6655 | 0.5160 | 0.5813 |
| Logistic Regression | 0.8416 | 0.5043 | 0.7834 | 0.6136 |
| Random Forest | 0.8369 | 0.5356 | 0.7433 | 0.6226 |

Gradient Boosting has the best ROC-AUC (0.843) and the highest precision. Logistic Regression catches the most churners (recall 0.78), which suits a retention campaign where missing a churner costs more than a false alarm.

![Churn app](Screenshot/churn_app.png)

![ROC curves](reports/roc_curves.png)

![Confusion matrix](reports/confusion_matrix.png)

![Top churn drivers](reports/feature_importance.png)

## Business insights (fill in from your run)
- Month-to-month contracts churn the most; push customers toward 1 or 2 year plans.
- Short-tenure customers are the highest risk; target the first months with onboarding offers.
- Fiber optic and electronic-check customers show higher churn; investigate service quality and payment friction.
- Customers without tech support churn more; bundle support into plans.

## Run it
```bash
pip install -r requirements.txt
# put the Kaggle CSV at data/telco_churn.csv
# (no internet? python src/make_sample_data.py creates a synthetic stand-in for testing only)
python src/train.py
streamlit run app.py
```

## Project structure
```
app.py                 Streamlit app
src/train.py           training, evaluation, reports
src/make_sample_data.py synthetic data generator (testing only)
data/                  dataset (not committed)
models/                saved model
reports/               metrics and charts
```

## Tech
Python, pandas, scikit-learn, matplotlib, Streamlit.
