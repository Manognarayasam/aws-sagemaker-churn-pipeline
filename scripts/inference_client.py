
import argparse, json
import boto3
import pandas as pd

def prepare_single_row(raw_row: dict, feature_order_path: str) -> str:
    with open(feature_order_path) as f:
        feat_order = json.load(f)

    tmp = pd.DataFrame([raw_row]).copy()

    if "TotalCharges" in tmp.columns:
        tmp["TotalCharges"] = pd.to_numeric(tmp["TotalCharges"], errors="coerce")
    if "SeniorCitizen" in tmp.columns:
        tmp["SeniorCitizen"] = tmp["SeniorCitizen"].astype(int)

    cat_cols = tmp.select_dtypes(include=["object"]).columns.tolist()
    tmp = pd.get_dummies(tmp, columns=cat_cols, drop_first=True)
    tmp = tmp.reindex(columns=feat_order, fill_value=0)

    return ",".join(map(str, tmp.iloc[0].tolist()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--feature-order", required=True)
    ap.add_argument("--raw", required=True)
    args = ap.parse_args()

    with open(args.raw) as f:
        raw_row = json.load(f)

    csv_row = prepare_single_row(raw_row, args.feature_order)

    rt = boto3.client("sagemaker-runtime")
    resp = rt.invoke_endpoint(
        EndpointName=args.endpoint,
        ContentType="text/csv",
        Body=csv_row.encode("utf-8"),
    )
    body = resp["Body"].read().decode("utf-8").strip()
    try:
        prob = float(body.split(",")[0])
    except Exception:
        prob = body
    print(f"Predicted churn probability: {prob}")

if __name__ == "__main__":
    main()
