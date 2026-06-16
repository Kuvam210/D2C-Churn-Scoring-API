# Part 4 — FastAPI Churn Scoring Service

> **Capstone project · D2C Customer Retention · Snapshot date: 2025-09-30**

A production-ready REST API that wraps the Part 3 Logistic Regression churn model and exposes it over HTTP. Supports single-customer scoring, batch scoring, and a health check — built with FastAPI, Pydantic V2 validation, and Dockerised for deployment.

---

## Repository structure

```
repo_part4_churn_api/
├── main.py               # FastAPI app — all endpoints
├── train_model.py        # standalone retraining script
├── test_api.py           # 12 pytest integration tests
├── model.pkl             # trained LR bundle from Part 3
├── Dockerfile            # containerisation
├── requirements.txt
├── monitoring_plan.md    # drift detection + retraining policy
└── README.md
```

---

## Quickstart — local

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the server
uvicorn main:app --reload

# 3. Open in browser
# http://127.0.0.1:8000/docs    ← Swagger UI, test endpoints interactively
# http://127.0.0.1:8000/health  ← confirm model loaded correctly
```

---

## Quickstart — Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api

# API available at http://localhost:8000
```

---

## Endpoints

### `GET /health`

Confirms the API is running and the model loaded correctly.

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "model": "LogisticRegression",
  "threshold": 0.4,
  "features": 25
}
```

---

### `POST /predict`

Score a single customer. Optionally tag the result with a `customer_id` query param.

```bash
curl -X POST "http://127.0.0.1:8000/predict?customer_id=CUST00123" \
     -H "Content-Type: application/json" \
     -d '{
           "city_tier": "Tier 2",
           "age_group": "25-34",
           "acquisition_channel": "Google Search",
           "loyalty_tier": "Not Enrolled",
           "preferred_category": "Skin Care",
           "marketing_consent": "Yes",
           "recency_days": 75,
           "frequency_180d": 2,
           "monetary_180d": 1200.0,
           "return_rate_180d": 0.1,
           "avg_discount_pct_180d": 0.15,
           "avg_rating_180d": 4.0,
           "category_diversity_180d": 2,
           "ticket_count_90d": 1,
           "negative_ticket_rate_90d": 0.0,
           "avg_resolution_hours_90d": 8.0,
           "days_since_signup": 320,
           "sessions_30d": 3,
           "product_views_30d": 8,
           "cart_adds_30d": 2,
           "wishlist_adds_30d": 1,
           "abandoned_carts_30d": 0,
           "email_opens_30d": 4,
           "campaign_clicks_30d": 1,
           "last_visit_days_ago": 6
         }'
```

**Response:**

```json
{
  "customer_id": "CUST00123",
  "churn_probability": 0.3821,
  "predicted_class": 0,
  "risk_level": "Low",
  "risk_explanation": "Customer shows healthy engagement, recent activity, and positive support history."
}
```

---

### `POST /batch_predict`

Score multiple customers in one call. Returns all predictions plus a `high_risk` count summary.

```bash
curl -X POST "http://127.0.0.1:8000/batch_predict" \
     -H "Content-Type: application/json" \
     -d '{
           "customer_ids": ["CUST00123", "CUST00456"],
           "customers": [ { ...customer1... }, { ...customer2... } ]
         }'
```

**Response:**

```json
{
  "predictions": [
    {
      "customer_id": "CUST00123",
      "churn_probability": 0.3821,
      "predicted_class": 0,
      "risk_level": "Low",
      "risk_explanation": "Customer shows healthy engagement..."
    },
    {
      "customer_id": "CUST00456",
      "churn_probability": 0.7643,
      "predicted_class": 1,
      "risk_level": "High",
      "risk_explanation": "Elevated churn risk driven by: no purchase in 95 days; majority of support tickets were negative."
    }
  ],
  "total": 2,
  "high_risk": 1
}
```

---

## Input validation

All fields are validated by Pydantic before the model is called. Invalid requests return `HTTP 422` with a clear error message — the model is never invoked with bad data.

| Field | Type | Constraint | Valid values |
|---|---|---|---|
| `city_tier` | str | exact match | `Tier 1`, `Tier 2`, `Tier 3` |
| `age_group` | str | exact match | `18-24`, `25-34`, `35-44`, `45+` |
| `acquisition_channel` | str | exact match | `Google Search`, `Influencer`, `Instagram`, `Marketplace`, `Organic`, `Referral` |
| `loyalty_tier` | str | exact match | `Gold`, `Silver`, `Platinum`, `Not Enrolled` |
| `preferred_category` | str | exact match | `Baby Care`, `Fragrance`, `Hair Care`, `Makeup`, `Skin Care`, `Wellness` |
| `marketing_consent` | str | exact match | `Yes`, `No` |
| `recency_days` | int | ≥ 0 | — |
| `monetary_180d` | float | ≥ 0.0 | — |
| `return_rate_180d` | float | 0.0 – 1.0 | — |
| `avg_rating_180d` | float | 1.0 – 5.0 | — |
| `negative_ticket_rate_90d` | float | 0.0 – 1.0 | — |

---

## Risk levels

| Level | Churn probability | Recommended action |
|---|---|---|
| 🟢 Low | < 0.40 | No action needed |
| 🟡 Medium | 0.40 – 0.70 | Soft retention nudge (email, loyalty points) |
| 🔴 High | ≥ 0.70 | Priority outreach — discount offer or personal follow-up |

The `risk_explanation` field in every response gives a plain-English breakdown of the specific signals driving the score (e.g. high recency, abandoned carts, negative support tickets).

---

## Running tests

```bash
# Start the server first
uvicorn main:app --reload

# In a separate terminal
pytest test_api.py -v
```

12 integration tests covering: health check, low/high-risk predictions, customer ID tagging, batch with/without IDs, mismatched ID length, invalid categorical values, out-of-range numerics, missing fields, and full response schema validation. All 12 pass.

---

## Retraining the model

If you have a new snapshot of `rfm_modeling_snapshot.csv`, retrain and replace `model.pkl` without touching the API:

```bash
# Place rfm_modeling_snapshot.csv next to train_model.py or in a data/ subfolder
python train_model.py

# Output: model.pkl saved next to the script
# Restart uvicorn to load the new model
```

---

## model.pkl — what's inside

The model bundle loaded by the API contains everything needed to score a customer with no external dependencies:

```python
import pickle

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

# bundle["model"]      → fitted LogisticRegression (sklearn)
# bundle["encoders"]   → dict of LabelEncoder per categorical column
# bundle["features"]   → ordered list of 25 feature names
# bundle["threshold"]  → 0.40
# bundle["cat_cols"]   → list of categorical column names
# bundle["num_cols"]   → list of numeric column names
```

Model performance (from Part 3):

| Metric | Test set |
|---|---|
| ROC-AUC | 0.8932 |
| PR-AUC | 0.8843 |
| F1 (t=0.40) | 0.8315 |
| Precision | 0.7872 |
| Recall | 0.8810 |

---

## Monitoring & retraining policy

See `monitoring_plan.md` for the full plan. Key triggers:

- Retrain if test **AUC drops below 0.82**
- Retrain if **PSI > 0.20** on `recency_days` or `monetary_180d` (data drift)
- **Mandatory quarterly retraining** regardless of metrics
- Do not auto-trigger campaigns for `monetary_180d > Rs. 3,000` without human review

---

## Requirements

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.1
scikit-learn==1.4.2
pandas==2.2.2
numpy==1.26.4
pytest==8.2.0
httpx==0.27.0
```
