"""
app/main.py
-----------
FastAPI Churn Scoring Service — Part 4
Endpoints: GET /health  |  POST /predict  |  POST /batch_predict
"""

import os
import pickle
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

# ─── Load model bundle ────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(os.path.dirname(__file__), "..", "model.pkl"))

try:
    with open(MODEL_PATH, "rb") as f:
        _bundle = pickle.load(f)
    _model     = _bundle["model"]
    _encoders  = _bundle["encoders"]
    _features  = _bundle["features"]
    _cat_cols  = _bundle["cat_cols"]
    _threshold = _bundle["threshold"]
    _MODEL_OK  = True
except Exception as e:
    _MODEL_OK = False
    _LOAD_ERR = str(e)

# ─── Valid categorical values (from training encoders) ────────────────────────
VALID = {
    "city_tier":            ["Tier 1", "Tier 2", "Tier 3"],
    "age_group":            ["18-24", "25-34", "35-44", "45+"],
    "acquisition_channel":  ["Google Search", "Influencer", "Instagram",
                              "Marketplace", "Organic", "Referral"],
    "loyalty_tier":         ["Gold", "Not Enrolled", "Platinum", "Silver"],
    "preferred_category":   ["Baby Care", "Fragrance", "Hair Care",
                              "Makeup", "Skin Care", "Wellness"],
    "marketing_consent":    ["No", "Yes"],
}

# ─── Pydantic schemas ─────────────────────────────────────────────────────────

class CustomerFeatures(BaseModel):
    # Categorical
    city_tier:           str = Field(..., example="Tier 1")
    age_group:           str = Field(..., example="25-34")
    acquisition_channel: str = Field(..., example="Google Search")
    loyalty_tier:        str = Field(..., example="Not Enrolled")
    preferred_category:  str = Field(..., example="Skin Care")
    marketing_consent:   str = Field(..., example="Yes")

    # Numeric — RFM
    recency_days:              int   = Field(..., ge=0,  example=45)
    frequency_180d:            int   = Field(..., ge=0,  example=3)
    monetary_180d:             float = Field(..., ge=0.0, example=1800.0)
    return_rate_180d:          float = Field(..., ge=0.0, le=1.0, example=0.1)
    avg_discount_pct_180d:     float = Field(..., ge=0.0, le=1.0, example=0.15)
    avg_rating_180d:           float = Field(..., ge=1.0, le=5.0, example=4.0)
    category_diversity_180d:   int   = Field(..., ge=1,  example=2)

    # Numeric — Support
    ticket_count_90d:          int   = Field(..., ge=0,  example=1)
    negative_ticket_rate_90d:  float = Field(..., ge=0.0, le=1.0, example=0.5)
    avg_resolution_hours_90d:  float = Field(..., ge=0.0, example=12.0)

    # Numeric — Lifecycle
    days_since_signup:         int   = Field(..., ge=0,  example=300)

    # Numeric — Web/App (30d)
    sessions_30d:         int = Field(..., ge=0, example=4)
    product_views_30d:    int = Field(..., ge=0, example=10)
    cart_adds_30d:        int = Field(..., ge=0, example=2)
    wishlist_adds_30d:    int = Field(..., ge=0, example=1)
    abandoned_carts_30d:  int = Field(..., ge=0, example=1)
    email_opens_30d:      int = Field(..., ge=0, example=3)
    campaign_clicks_30d:  int = Field(..., ge=0, example=1)
    last_visit_days_ago:  int = Field(..., ge=0, example=5)

    @field_validator("city_tier")
    @classmethod
    def validate_city_tier(cls, v):
        if v not in VALID["city_tier"]:
            raise ValueError(f"city_tier must be one of {VALID['city_tier']}")
        return v

    @field_validator("age_group")
    @classmethod
    def validate_age_group(cls, v):
        if v not in VALID["age_group"]:
            raise ValueError(f"age_group must be one of {VALID['age_group']}")
        return v

    @field_validator("acquisition_channel")
    @classmethod
    def validate_acquisition_channel(cls, v):
        if v not in VALID["acquisition_channel"]:
            raise ValueError(f"acquisition_channel must be one of {VALID['acquisition_channel']}")
        return v

    @field_validator("loyalty_tier")
    @classmethod
    def validate_loyalty_tier(cls, v):
        if v not in VALID["loyalty_tier"]:
            raise ValueError(f"loyalty_tier must be one of {VALID['loyalty_tier']}. Use 'Not Enrolled' for null.")
        return v

    @field_validator("preferred_category")
    @classmethod
    def validate_preferred_category(cls, v):
        if v not in VALID["preferred_category"]:
            raise ValueError(f"preferred_category must be one of {VALID['preferred_category']}")
        return v

    @field_validator("marketing_consent")
    @classmethod
    def validate_marketing_consent(cls, v):
        if v not in VALID["marketing_consent"]:
            raise ValueError(f"marketing_consent must be one of {VALID['marketing_consent']}")
        return v


class PredictionResponse(BaseModel):
    customer_id:      Optional[str] = None
    churn_probability: float
    predicted_class:  int
    risk_level:       str
    risk_explanation: str


class BatchRequest(BaseModel):
    customers: List[CustomerFeatures]
    customer_ids: Optional[List[str]] = None


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    total:       int
    high_risk:   int


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _risk_label(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    elif prob >= 0.40:
        return "Medium"
    return "Low"


def _risk_explanation(features_dict: dict, prob: float) -> str:
    """Rule-based natural-language explanation using the top model drivers."""
    reasons = []
    if features_dict["recency_days"] >= 90:
        reasons.append(f"no purchase in {features_dict['recency_days']} days")
    if features_dict["sessions_30d"] <= 1:
        reasons.append("very low web activity in the last 30 days")
    if features_dict["abandoned_carts_30d"] >= 2:
        reasons.append(f"{features_dict['abandoned_carts_30d']} abandoned carts recently")
    if features_dict["negative_ticket_rate_90d"] >= 0.5:
        reasons.append("majority of support tickets were negative")
    if features_dict["return_rate_180d"] >= 0.3:
        reasons.append(f"high return rate ({features_dict['return_rate_180d']:.0%})")
    if features_dict["monetary_180d"] == 0:
        reasons.append("zero spend in the last 180 days")
    if features_dict["frequency_180d"] <= 1:
        reasons.append("only 1 or fewer orders in the last 180 days")

    if not reasons:
        if prob < 0.40:
            return "Customer shows healthy engagement, recent activity, and positive support history."
        else:
            return "Moderate disengagement signals across RFM and web activity."

    return "Elevated churn risk driven by: " + "; ".join(reasons) + "."


def _score_one(feat: CustomerFeatures, customer_id: Optional[str] = None) -> PredictionResponse:
    row = pd.DataFrame([feat.model_dump()])
    for c in _cat_cols:
        row[c] = _encoders[c].transform(row[c].astype(str))
    prob = float(_model.predict_proba(row[_features])[0, 1])
    pred = int(prob >= _threshold)
    return PredictionResponse(
        customer_id=customer_id,
        churn_probability=round(prob, 4),
        predicted_class=pred,
        risk_level=_risk_label(prob),
        risk_explanation=_risk_explanation(feat.model_dump(), prob),
    )


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="D2C Churn Scoring API",
    description=(
        "Predicts 60-day churn probability for D2C customers. "
        "Model: Logistic Regression | Snapshot: 2025-09-30 | Threshold: 0.40"
    ),
    version="1.0.0",
)


@app.get("/health", tags=["Health"])
def health():
    """Returns API status and model load confirmation."""
    if not _MODEL_OK:
        raise HTTPException(status_code=503, detail=f"Model failed to load: {_LOAD_ERR}")
    return {
        "status": "ok",
        "model":  "LogisticRegression",
        "threshold": _threshold,
        "features": len(_features),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: CustomerFeatures, customer_id: Optional[str] = None):
    """
    Score a single customer.
    Returns churn_probability, predicted_class (0/1), risk_level, and a plain-English explanation.
    """
    if not _MODEL_OK:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return _score_one(payload, customer_id)


@app.post("/batch_predict", response_model=BatchResponse, tags=["Prediction"])
def batch_predict(payload: BatchRequest):
    """
    Score multiple customers in one call.
    Optionally pass customer_ids list to tag each prediction.
    Returns all predictions plus a high_risk count summary.
    """
    if not _MODEL_OK:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    ids = payload.customer_ids or [None] * len(payload.customers)
    if payload.customer_ids and len(payload.customer_ids) != len(payload.customers):
        raise HTTPException(
            status_code=422,
            detail="customer_ids length must match customers length."
        )

    preds = [_score_one(feat, cid) for feat, cid in zip(payload.customers, ids)]
    high_risk = sum(1 for p in preds if p.risk_level == "High")

    return BatchResponse(predictions=preds, total=len(preds), high_risk=high_risk)
