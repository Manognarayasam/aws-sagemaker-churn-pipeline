
# MODEL CARD — Telco Churn (XGBoost on AWS SageMaker)

**Intended Use**: Predict probability of customer churn for telco subscribers.

**Algorithm**: XGBoost (binary:logistic), trained on processed features (numeric + one‑hot encoding).

**Input Features**: Derived from Telco CSV after cleaning (drop `customerID`, coerce `TotalCharges`, one‑hot encode categoricals).

**Target**: `Churn` mapped to 1 (Yes), 0 (No).

**Metrics (example)**:
- ROC AUC: _fill after evaluation_
- PR AUC: _fill after evaluation_
- Accuracy@0.5: _fill after evaluation_

**Limitations**:
- Dataset is from one provider/time; may not generalize to other contexts without recalibration.
- Sensitive to distribution shift; monitor performance if applied to new cohorts.

**Responsible Use**:
- Avoid decisions that negatively affect users without human oversight.
- Periodically re‑train and re‑evaluate.
