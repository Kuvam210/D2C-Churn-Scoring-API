"""
tests/test_api.py
-----------------
API test suite for the D2C Churn Scoring Service.
Run: pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient

# Add parent dir to path so the import resolves whether running from root or tests/
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.main import app

client = TestClient(app)

# ─── Reusable payloads ────────────────────────────────────────────────────────

LOW_RISK_CUSTOMER = {
    "city_tier": "Tier 1",
    "age_group": "25-34",
    "acquisition_channel": "Referral",
    "loyalty_tier": "Gold",
    "preferred_category": "Skin Care",
    "marketing_consent": "Yes",
    "recency_days": 10,
    "frequency_180d": 5,
    "monetary_180d": 3500.0,
    "return_rate_180d": 0.0,
    "avg_discount_pct_180d": 0.10,
    "avg_rating_180d": 4.5,
    "category_diversity_180d": 3,
    "ticket_count_90d": 0,
    "negative_ticket_rate_90d": 0.0,
    "avg_resolution_hours_90d": 0.0,
    "days_since_signup": 400,
    "sessions_30d": 12,
    "product_views_30d": 30,
    "cart_adds_30d": 5,
    "wishlist_adds_30d": 3,
    "abandoned_carts_30d": 0,
    "email_opens_30d": 8,
    "campaign_clicks_30d": 3,
    "last_visit_days_ago": 2,
}

HIGH_RISK_CUSTOMER = {
    "city_tier": "Tier 3",
    "age_group": "45+",
    "acquisition_channel": "Marketplace",
    "loyalty_tier": "Not Enrolled",
    "preferred_category": "Baby Care",
    "marketing_consent": "No",
    "recency_days": 180,
    "frequency_180d": 0,
    "monetary_180d": 0.0,
    "return_rate_180d": 0.5,
    "avg_discount_pct_180d": 0.40,
    "avg_rating_180d": 2.0,
    "category_diversity_180d": 1,
    "ticket_count_90d": 3,
    "negative_ticket_rate_90d": 1.0,
    "avg_resolution_hours_90d": 60.0,
    "days_since_signup": 90,
    "sessions_30d": 0,
    "product_views_30d": 0,
    "cart_adds_30d": 0,
    "wishlist_adds_30d": 0,
    "abandoned_carts_30d": 0,
    "email_opens_30d": 0,
    "campaign_clicks_30d": 0,
    "last_visit_days_ago": 180,
}


# ─── Test 1: Health check ─────────────────────────────────────────────────────

def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "threshold" in body
    assert body["threshold"] == 0.40


# ─── Test 2: Single predict — low-risk customer ───────────────────────────────

def test_predict_low_risk_customer():
    response = client.post("/predict", json=LOW_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()

    assert "churn_probability" in body
    assert "predicted_class" in body
    assert "risk_level" in body
    assert "risk_explanation" in body

    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["predicted_class"] in [0, 1]
    assert body["risk_level"] in ["Low", "Medium", "High"]
    # Low-risk customer should have class 0 or at most medium risk
    assert body["churn_probability"] < 0.60, (
        f"Expected low probability for engaged customer, got {body['churn_probability']}"
    )


# ─── Test 3: Single predict — high-risk customer ─────────────────────────────

def test_predict_high_risk_customer():
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()

    assert body["predicted_class"] == 1, (
        f"Expected class=1 for dormant customer, got {body['predicted_class']}"
    )
    assert body["churn_probability"] >= 0.40
    assert body["risk_level"] in ["Medium", "High"]
    assert len(body["risk_explanation"]) > 10


# ─── Test 4: Predict with customer_id query param ────────────────────────────

def test_predict_with_customer_id():
    response = client.post("/predict?customer_id=CUST00001", json=LOW_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == "CUST00001"


# ─── Test 5: Batch predict — two customers ────────────────────────────────────

def test_batch_predict_two_customers():
    payload = {
        "customers": [LOW_RISK_CUSTOMER, HIGH_RISK_CUSTOMER],
        "customer_ids": ["CUST_LOW", "CUST_HIGH"],
    }
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body["total"] == 2
    assert len(body["predictions"]) == 2
    assert "high_risk" in body
    assert body["high_risk"] >= 0

    # Check IDs are preserved
    ids = [p["customer_id"] for p in body["predictions"]]
    assert "CUST_LOW" in ids
    assert "CUST_HIGH" in ids


# ─── Test 6: Batch predict — no customer_ids (optional field) ────────────────

def test_batch_predict_no_ids():
    payload = {"customers": [LOW_RISK_CUSTOMER]}
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["predictions"][0]["customer_id"] is None


# ─── Test 7: Batch predict — mismatched ids length ───────────────────────────

def test_batch_predict_mismatched_ids_raises_422():
    payload = {
        "customers": [LOW_RISK_CUSTOMER, HIGH_RISK_CUSTOMER],
        "customer_ids": ["CUST_ONLY_ONE"],  # length mismatch
    }
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 422


# ─── Test 8: Invalid categorical value raises 422 ────────────────────────────

def test_predict_invalid_city_tier():
    bad_payload = {**LOW_RISK_CUSTOMER, "city_tier": "Tier 99"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any("city_tier" in str(d) for d in detail)


# ─── Test 9: Out-of-range numeric value raises 422 ───────────────────────────

def test_predict_negative_recency_raises_422():
    bad_payload = {**LOW_RISK_CUSTOMER, "recency_days": -5}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


# ─── Test 10: Out-of-range rate value raises 422 ─────────────────────────────

def test_predict_return_rate_above_one_raises_422():
    bad_payload = {**LOW_RISK_CUSTOMER, "return_rate_180d": 1.5}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


# ─── Test 11: Missing required field raises 422 ──────────────────────────────

def test_predict_missing_field_raises_422():
    incomplete = {k: v for k, v in LOW_RISK_CUSTOMER.items() if k != "recency_days"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


# ─── Test 12: Response structure has all required fields ─────────────────────

def test_predict_response_schema():
    response = client.post("/predict", json=LOW_RISK_CUSTOMER)
    body = response.json()
    for field in ["churn_probability", "predicted_class", "risk_level", "risk_explanation"]:
        assert field in body, f"Missing field: {field}"
    assert isinstance(body["churn_probability"], float)
    assert isinstance(body["predicted_class"], int)
    assert isinstance(body["risk_explanation"], str)
