# Telco Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to leave, and turns those predictions into a ranked list for retention outreach. It covers everything from the raw CSV to a deployed web app, in one notebook that runs top to bottom.

**Notebook:** `Churn_Prediction_2_fixed_with_outputs.ipynb`
**Dataset:** IBM Telco Customer Churn sample (`Telco-Customer-Churn.csv`)
**Final model:** XGBoost, scored at a decision threshold of 0.43

---

## At a Glance

| | |
|---|---|
| Customers | 7,043 |
| Raw columns | 21 |
| Model features (after encoding) | 23 |
| Churn rate | 26.5% |
| Split | 80 / 20, stratified (5,634 train, 1,409 test) |
| Models compared | Logistic Regression, Random Forest, XGBoost |
| Tuning | 5-fold stratified CV, scored on ROC-AUC, training data only |
| Final test ROC-AUC | 0.843 |
| Final test recall / precision | 84.5% / 48.3% (at threshold 0.43) |

---

## The Business Question

A lost customer costs more than a retention offer. So the goal is not the highest accuracy. It is to **catch most of the churners (recall of at least 85%) while wasting as few offers as possible**. That is why the project chooses a decision threshold on purpose, instead of accepting the default 0.5.

---

## Pipeline

```mermaid
flowchart LR
    A[Data audit] --> B[One shared<br/>preprocessing function]
    B --> C[Stratified split<br/>80/20]
    C --> D[Tune 3 models<br/>5-fold CV, ROC-AUC]
    D --> E[Pick threshold<br/>from out-of-fold<br/>training predictions]
    E --> F[Single final<br/>test evaluation]
    F --> G[Insights]
    G --> H[Export + deploy]
```

| Phase | What happens |
|---|---|
| 1 and 2 | Data understanding and audit: class balance, data types, missing values |
| 3 and 4 | Cleaning and one shared `clean_raw()` / `encode_for_model()` used for training and every serving path |
| 5 and 6 | Stratified split; scaler fit on the training set only |
| 7 | Model building and tuning with `GridSearchCV` |
| 8 | Model comparison with metrics and ROC curves |
| 8b | Threshold selection with no test-set peeking |
| | Feature importance and business insights |
| 9 | Interactive Gradio demo |
| 11 | Export of the model and config |
| 12 | `TelcoChurnPredictor` class that loads only the saved files |
| 13 | Bulk scoring of held-out customers |
| | Streamlit deployment instructions |

---

## Data Preparation

- **`TotalCharges`** is stored as text. It holds 11 blank values, all for customers with `tenure = 0`, so they are set to 0 (nothing has been billed yet).
- **"No internet service" and "No phone service"** are mapped to "No" in the add-on columns and `MultipleLines`, since they carry the same meaning.
- **`customerID`** is dropped.
- **One-hot encoding** with `drop_first=True` gives 23 features.
- **Scaling** is used by Logistic Regression only. Random Forest and XGBoost run on unscaled features.
- **Serving safety:** an assertion confirms the serving-path encoding reproduces the training matrix exactly, so the feature columns cannot drift apart.

---

## Models and Results

Each model was tuned by 5-fold CV on the training set. Class imbalance is handled with `class_weight='balanced'` (Logistic Regression, Random Forest) and `scale_pos_weight` (XGBoost).

| Model | Best parameters | CV ROC-AUC | Test ROC-AUC |
|---|---|---|---|
| Logistic Regression | `C = 10` | 0.8462 | 0.8406 |
| Random Forest | `max_depth=5`, `n_estimators=200`, `min_samples_split=5`, `min_samples_leaf=1` | 0.8463 | 0.8433 |
| XGBoost | `learning_rate=0.1`, `max_depth=3`, `n_estimators=100` | 0.8470 | 0.8430 |

The three models sit within about 0.005 ROC-AUC of each other, which is inside normal split noise. **XGBoost was kept because it gives useful feature-importance output and handles non-linear effects, not because it is meaningfully more accurate.**

### Threshold selection

The threshold is the highest value whose **out-of-fold recall on the training set** is at least 85%, which comes out at **0.43**. The test set is used only once afterwards, to report the result.

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.435 | 0.908 | 0.588 |
| 0.40 | 0.479 | 0.872 | 0.618 |
| **0.43** | **0.489** | **0.851** | **0.621** |
| 0.50 | 0.519 | 0.808 | 0.632 |

*(Out-of-fold values on training data.)*

### Final result on the held-out test set (threshold 0.43)

| | Predicted retained | Predicted churn |
|---|---|---|
| **Actually retained** | 697 | 338 |
| **Actually churned** | 58 | 316 |

- **Churners caught:** 316 of 374 (recall 84.5%)
- **Churners missed:** 58
- **False alarms:** 338 (precision 48.3%)
- **Accuracy:** 0.72

Test recall lands slightly under the 85% target. That is normal when a threshold chosen on training data meets unseen data.

---

## What Drives Churn

Top XGBoost features by gain-based importance:

| Rank | Feature | Importance |
|---|---|---|
| 1 | Contract_Two year | 0.3008 |
| 2 | Contract_One year | 0.2080 |
| 3 | InternetService_Fiber optic | 0.1391 |
| 4 | InternetService_No | 0.0763 |
| 5 | StreamingMovies_Yes | 0.0429 |
| 6 | PaymentMethod_Electronic check | 0.0420 |
| 7 | tenure | 0.0355 |
| 8 | PaperlessBilling_Yes | 0.0232 |
| 9 | OnlineSecurity_Yes | 0.0216 |
| 10 | TechSupport_Yes | 0.0121 |

**Hypotheses worth testing** (not proven levers):

1. Contract length is the dominant signal, so month-to-month customers are the group to target with offers to move to longer terms.
2. Fiber optic customers appear to churn more, which justifies an audit of service quality and pricing in the first months.
3. Electronic-check payers appear to churn more, so an incentive to switch to automatic payment is worth testing.
4. Security and tech-support add-ons appear to be associated with lower churn, so bundling them for at-risk customers is worth testing.

> **Caution:** feature importance shows what the model *uses*, not what *causes* churn, and it does not show direction. Treat the points above as ideas for an A/B retention test.

---

## Getting Started

### Requirements

```
pandas
numpy
scikit-learn
xgboost
seaborn
matplotlib
joblib
gradio        # for the demo cell (installed automatically if missing)
```

### Run in Google Colab

1. Open `Churn_Prediction_2_fixed_with_outputs.ipynb` in Colab.
2. Run the first code cell. When prompted, upload `Telco-Customer-Churn.csv`.
3. Run the remaining cells top to bottom.

### Run locally

1. Place `Telco-Customer-Churn.csv` in the same folder as the notebook.
2. Install the requirements above.
3. Run all cells in order.

The random seed is fixed (`RANDOM_STATE = 42`), so the split and the tuning are reproducible.

---

## Outputs

Running the export cell produces two files:

| File | Contents |
|---|---|
| `best_xgb_churn_model.pkl` | The tuned XGBoost model, trained on unscaled features |
| `churn_config.pkl` | The exact feature column list and the decision threshold |

No scaler is exported because the final model does not use one.

---

## Using the Predictor

```python
predictor = TelcoChurnPredictor()   # loads the two saved files only

predictor.predict_one({
    'gender': 'Male', 'SeniorCitizen': 1, 'Partner': 'No', 'Dependents': 'No', 'tenure': 3,
    'PhoneService': 'Yes', 'MultipleLines': 'No', 'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No', 'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'No',
    'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 74.85, 'TotalCharges': 224.55
})
# {'Churn_Probability': 0.8417, 'Predicted_Churn': 1, 'Status': 'High Risk (intervention suggested)'}
```

`predict_proba(df)` scores many customers at once. The notebook checks that the loaded predictor reproduces the in-notebook test probabilities exactly.

---

## Deployment

**Gradio demo:** built into the notebook. It returns a risk status, a probability, and a suggested action based on the customer's contract, internet service, and payment method.

**Streamlit Community Cloud:** the notebook's final section gives the full `app.py` and `requirements.txt`. Put these in one repository:

```
app.py
best_xgb_churn_model.pkl
churn_config.pkl
requirements.txt
```

---

## Design Choices Worth Knowing

- **No test-set leakage.** The scaler is fit on training data only, tuning uses CV on training data only, and the threshold comes from out-of-fold training predictions. The test set gets one final look.
- **One preprocessing path.** Training, the Gradio demo, the predictor class, batch scoring, and Streamlit all share the same encoding logic.
- **Threshold over algorithm.** The three models are nearly tied on ROC-AUC, so the threshold is what drives the recall and precision trade-off.

## Limitations

- Results come from a single 80/20 split, with no confidence intervals.
- The 85% recall target is a business judgement, not derived from actual retention costs.
- Class weighting shifts the probabilities upward, so the output is best read as a **risk score**, not a calibrated probability.
- Feature importance gives no direction, so the insights above need confirmation with EDA or SHAP and a controlled retention test.
- The dataset is a public sample, so real-world performance would need to be validated on live customer data.

## Possible Next Steps

- Add churn-rate-by-feature plots and SHAP for direction and per-customer explanations
- Choose the threshold from a cost model (cost of a lost customer against cost of an offer)
- Add a baseline model and repeated CV or bootstrapped confidence intervals
- Calibrate the probabilities
