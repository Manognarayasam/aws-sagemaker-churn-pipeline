
# DATA CARD — Telco Customer Churn

**Source**: Kaggle Telco Customer Churn dataset. Follow original license/terms on Kaggle.

**Schema Notes**:
- `customerID` unique identifier — dropped for modeling.
- `TotalCharges` has blanks — coerced to numeric and dropped if NaN.
- Many categorical columns — one‑hot encoded with `drop_first=True`.

**Splitting**:
- Stratified train/val/test as implemented in the notebook.

**Usage**:
- Do not commit full raw data to the repo.
- Provide small `data/sample_raw.json` for demo inference.
