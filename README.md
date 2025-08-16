
# Telco Customer Churn — End‑to‑End on AWS SageMaker (Studio, Jupyter)

This project trains and deploys a **real‑time churn prediction model** using the **Kaggle Telco Customer Churn** dataset, fully executed in **SageMaker Studio (Python Jupyter Notebook)**. It covers **ETL → Training (XGBoost) → Deployment → Online Inference**, with simple, reproducible steps.

---

Here’s clean, ready-to-paste README copy for those sections.

---

##  Project Aim

* Build a **clean, minimal, production-style** churn prediction pipeline on **AWS SageMaker** that covers **ETL → Train → Deploy → Real-time Predict** in a single Jupyter notebook.
* Demonstrate **cloud ML engineering** skills end-to-end: data prep, model training (XGBoost), S3 artifact management, managed **real-time endpoint**, and evaluation.
* Keep inference **schema-stable** across train/infer by persisting the one-hot **feature order**.

##  Why We Built This

* **Business need:** Churn is expensive; an early churn-risk score helps target retention offers and reduce revenue loss.
* **Engineering goal:** Show how to stand up a **reproducible** ML workflow on AWS with minimal glue code and sensible cost controls (spin up endpoint for demos, tear down after).
* **Learning outcome:** Practice the essentials of **MLOps on AWS**—data cleaning, containerized training, endpoint deployment, logging/metrics, and robust inference.

## What This Is Useful For

**Business impact**

* Score customers with a **churn probability** and trigger proactive actions (discounts, outreach, education).
* Prioritize retention campaigns by risk band (e.g., high/med/low) and **measure uplift** over time.

**Engineering value**

* A **reference blueprint** for tabular ML on AWS:

  * ETL in pandas (handle `TotalCharges` blanks, encode categoricals).
  * Train **SageMaker built-in XGBoost**; artifacts saved to **S3** automatically.
  * Deploy a **managed HTTPS endpoint**; invoke via `boto3` or a small client.
  * Persist `feature_order.json` so inference vectors match training exactly.
* Easy to extend to **API Gateway + Lambda** for public demos, **Serverless Inference** for pay-per-request, or **SageMaker Pipelines** for CI/CD.

##  Conclusion

* Delivered a working **end-to-end** churn pipeline on AWS with real-time predictions.
* **Data & model snapshot from this run:**

  * Raw rows (before cleaning): **7043**
  * Features after ETL (one-hot): **30**
  * Split sizes (train / val / test): **4500 / 1125 / 1407**
  * Train positive rate (churn=1): **0.2658**
  * **Endpoint metrics (XGBoost):** ROC AUC **0.6706**, PR AUC **0.4707**
  * (Reference, offline baseline LogisticRegression): ROC AUC **0.8358**, PR AUC **0.6210**
* The endpoint metrics are **serviceable for a demo** and prove the deployment path. The gap vs. the offline baseline highlights clear next steps:

  * Hyperparameter tuning (e.g., `max_depth`, `eta`, `min_child_weight`, `subsample`, `colsample_bytree`, `scale_pos_weight`).
  * Threshold calibration (optimize for precision/recall depending on business goal).
  * Feature engineering (tenure buckets, interaction terms), and class-imbalance handling.
* Overall, the project **meets its aim**: a concise, reproducible cloud ML workflow that’s easy to explain to stakeholders and simple to scale or extend.

---

##  What the Project Does (Overview)
1. **ETL (Extract–Transform–Load)**
   - Reads `Telco-Customer-Churn.csv` (local file in Studio).
   - Drops `customerID` (identifier, not predictive).
   - Fixes `TotalCharges` (blanks → numeric; drop rows still NaN).
   - Maps `Churn` to 1/0.
   - One‑hot encodes categorical features and **persists the exact column order** in `artifacts/feature_order.json` for inference stability.
   - Splits data into **train / validation / test** and uploads processed CSVs to **Amazon S3**.

2. **Model Training (SageMaker built‑in XGBoost)**
   - Trains a binary classifier (`binary:logistic`) on the processed CSV (label in first column, no header).
   - Stores trained artifact **`model.tar.gz` in S3** automatically.

3. **Model Deployment (Real‑time Endpoint)**
   - Deploys the trained model as a **SageMaker Endpoint** (managed HTTPS).
   - Uses `csv` for payloads; returns **churn probability** per row.

4. **Prediction & Inference**
   - Invokes the endpoint from the notebook (or `scripts/inference_client.py`).
   - For raw Telco inputs (strings), reconstructs one‑hot vector using `feature_order.json` to match training.

---

##  At‑a‑Glance Numbers (fill from *your* run)
> Run these in Studio to print your real numbers, then paste them here.

```python
import json, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, classification_report

# 1) Dataset size after cleaning
df = pd.read_csv("Telco-Customer-Churn.csv")
print("Raw rows:", len(df))

# 2) Features after ETL (post one-hot)
final_df = pd.read_csv("data/train.csv", header=None)  # created by notebook
n_features = final_df.shape[1] - 1
print("Model features:", n_features)

# 3) Split sizes
train = pd.read_csv("data/train.csv", header=None)
val   = pd.read_csv("data/val.csv", header=None)
test  = pd.read_csv("data/test.csv", header=None)
print("Train/Val/Test:", len(train), len(val), len(test))

# 4) Class balance in training set
y_tr = train.iloc[:,0]
print("Train positive rate (churn=1):", y_tr.mean())

# 5) Offline metrics using endpoint (small batch for speed)
import boto3
rt = boto3.client("sagemaker-runtime")
X = test.iloc[:,1:].values[:1000]
rows = ["{}".format(",".join(map(str, r))) for r in X]
payload = "\n".join(rows)
resp = rt.invoke_endpoint(EndpointName="<YOUR_ENDPOINT_NAME>", ContentType="text/csv", Body=payload)
y_prob = np.array([float(x) for x in resp["Body"].read().decode().strip().split("\n")])

y_true = test.iloc[:len(y_prob),0].values
print("ROC AUC:", roc_auc_score(y_true, y_prob))
print("PR  AUC:", average_precision_score(y_true, y_prob))

# Thresholded metrics at 0.5
y_pred = (y_prob >= 0.5).astype(int)
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, digits=4))
```

**Table:**
| Metric                           | Value                                |
| -------------------------------- | ------------------------------------ |
| Raw rows (before cleaning)       | **7043**                             |
| Features after ETL (one-hot)     | **30**                               |
| Split sizes (train / val / test) | **4500 / 1125 / 1407**               |
| Train positive rate (churn=1)    | **0.2657777777777778**               |
| ROC AUC (test subset)            | **0.6705758498224252** *(endpoint)*  |
| PR AUC (test subset)             | **0.47071358132379654** *(endpoint)* |
| Endpoint instance type           | **ml.m5.large**                      |



---

##  Architecture

```mermaid
flowchart LR
    A[Local CSV<br/>Telco-Customer-Churn.csv] --> B[ETL (Pandas)]
    B --> C[(S3 processed: train/val/test.csv)]
    C --> D[SageMaker Training<br/>XGBoost (built‑in)]
    D --> E[(S3: model.tar.gz)]
    E --> F[SageMaker Endpoint<br/>HTTPS]
    G[Client (boto3/SDK)] --> F
    F --> H[Predictions<br/>Churn probability]
```

---

##  What I Built (Key Implementation Details)
- **Notebook‑first workflow** in **SageMaker Studio** — easy to review and reproduce.
- **Robust ETL** for Telco:
  - Drop identifier (`customerID`), **coerce** `TotalCharges` to numeric and drop remaining NaNs.
  - Map `Churn` to 1/0; **one‑hot encode** string categoricals with `drop_first=True`.
  - Persist **`artifacts/feature_order.json`** so the client script can re‑create the exact feature vector order at inference time.
- **XGBoost training** (built‑in container) with sensible defaults (e.g., `max_depth=5`, `eta=0.2`, `num_round=300`, subsampling).
- **Deployment** to a named endpoint (e.g., `telco-churn-xgb-endpoint`) with `text/csv` I/O.
- **Client** (`scripts/inference_client.py`) that accepts a **raw JSON** Telco row, reconstructs features, and prints a probability.

---

##  How to Reproduce (Quickstart)
1. Open **SageMaker Studio** (Python 3 kernel).  
2. Upload `Telco-Customer-Churn.csv`.  
3. Run the notebook top‑to‑bottom to produce `data/{train,val,test}.csv`, `artifacts/feature_order.json`, and a **deployed endpoint**.  
4. Test predictions from the notebook **or** CLI:
   ```bash
   pip install -r requirements.txt
   python scripts/inference_client.py      --endpoint <YOUR_ENDPOINT_NAME>      --feature-order artifacts/feature_order.json      --raw data/sample_raw.json
   ```

---

##  Cost Notes (for demos)
- **Real‑time endpoint** (ml.m5.large) ≈ **$0.115/hr** while running. Delete after demos.
- **Serverless Inference** is cheaper for sporadic calls (pay per request‑seconds).
- **S3 storage** is pennies (dataset + model artifacts are small).

---

##  Issues Faced & How I Solved Them
1. **415 ModelError: could not convert string to float: 'False'**
   - **Why:** Manual CSV payload had **boolean/text** values after one‑hot (e.g., `'False'`), which XGBoost cannot parse.
   - **Fix:** Coerce features to numeric before invoking (`astype(float)`), or send **list‑of‑lists** via SDK serializer. Persist and reuse `feature_order.json` to guarantee identical columns.

2. **`TotalCharges` parsing failures**
   - **Why:** Column contains blanks/spaces; `float()` fails.
   - **Fix:** `pd.to_numeric(..., errors="coerce")` then `dropna(subset=["TotalCharges"])` during ETL.

3. **Feature mismatch between train and inference**
   - **Why:** One‑hot columns depend on categories seen at training time.
   - **Fix:** Save training **feature order** and **reindex** inference DataFrames with missing columns filled with 0.

4. **Cost while idle**
   - **Why:** Real‑time endpoints bill per hour.
   - **Fix:** Delete endpoint after demo, or deploy to **Serverless Inference** for pay‑per‑request.

5. **Endpoint permissions / region mix‑ups**
   - **Fix:** Ensure Studio and endpoint are in the same **AWS region**; the execution role includes SageMaker/S3 permissions.

---

##  Repo Layout (recommended)
```
.
├─ notebooks/
│  └─ Sagemaker_project.ipynb
├─ artifacts/
│  └─ feature_order.json
├─ scripts/
│  └─ inference_client.py
├─ docs/
│  ├─ MODEL_CARD.md
│  ├─ DATA_CARD.md
│  └─ architecture.mmd
├─ data/
│  └─ sample_raw.json
├─ requirements.txt
├─ .gitignore
└─ README.md
```

---

##  Cleanup
To avoid costs after demos:
```bash
aws sagemaker delete-endpoint --endpoint-name <YOUR_ENDPOINT_NAME>
```

---

##  Credits
- Dataset: **Kaggle — Telco Customer Churn**
- Stack: **AWS SageMaker, S3, CloudWatch**, Python (**pandas, scikit‑learn, boto3**), **XGBoost**.
