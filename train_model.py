"""
train_model.py
--------------
Trains the Logistic Regression churn model and saves model.pkl.
Run from the repo root:
    python train_model.py --data data/rfm_modeling_snapshot.csv --out model.pkl
"""

import argparse
import json
import os
import pickle
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

# ── Config ────────────────────────────────────────────────────────────────────
CAT_COLS  = ["city_tier", "age_group", "acquisition_channel",
             "loyalty_tier", "preferred_category", "marketing_consent"]
EXCLUDE   = ["customer_id", "snapshot_date", "churn_next_60d", "split"]
THRESHOLD = 0.40


def train(data_path: str, out_path: str):
    print(f"[1/5] Loading data from {data_path}")
    rfm = pd.read_csv(data_path, parse_dates=["snapshot_date"])

    num_cols = [c for c in rfm.columns if c not in CAT_COLS + EXCLUDE]
    features = CAT_COLS + num_cols

    print("[2/5] Preprocessing")
    df = rfm.copy()
    df["loyalty_tier"]    = df["loyalty_tier"].fillna("Not Enrolled")
    df["avg_rating_180d"] = df["avg_rating_180d"].fillna(df["avg_rating_180d"].median())

    encoders = {}
    for c in CAT_COLS:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "validation"]
    test_df  = df[df["split"] == "test"]

    X_tr,  y_tr  = train_df[features], train_df["churn_next_60d"]
    X_val, y_val = val_df[features],   val_df["churn_next_60d"]
    X_te,  y_te  = test_df[features],  test_df["churn_next_60d"]

    print("[3/5] Training Logistic Regression (C=0.1)")
    model = LogisticRegression(max_iter=500, C=0.1, random_state=42)
    model.fit(X_tr, y_tr)

    print("[4/5] Evaluating")
    for split_name, X, y in [("validation", X_val, y_val), ("test", X_te, y_te)]:
        prob = model.predict_proba(X)[:, 1]
        pred = (prob >= THRESHOLD).astype(int)
        print(f"  {split_name:<12} AUC={roc_auc_score(y, prob):.4f}  "
              f"F1={f1_score(y, pred):.4f}  "
              f"P={precision_score(y, pred):.4f}  "
              f"R={recall_score(y, pred):.4f}")

    print(f"[5/5] Saving bundle to {out_path}")
    bundle = {
        "model":     model,
        "encoders":  encoders,
        "features":  features,
        "threshold": THRESHOLD,
        "cat_cols":  CAT_COLS,
        "num_cols":  num_cols,
    }
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Done. model.pkl saved ({os.path.getsize(out_path):,} bytes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/rfm_modeling_snapshot.csv")
    parser.add_argument("--out",  default="model.pkl")
    args = parser.parse_args()
    train(args.data, args.out)
