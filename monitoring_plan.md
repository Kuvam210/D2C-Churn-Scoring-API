# Monitoring Plan — D2C Churn Scoring API

**Model:** Logistic Regression | **Version:** 1.0.0 | **Snapshot date:** 2025-09-30

---

## 1. Data Drift Monitoring

Track whether the distribution of incoming feature values shifts relative to the training distribution.

| Feature | Method | Alert Threshold | Frequency |
|---|---|---|---|
| `recency_days` | Population Stability Index (PSI) | PSI > 0.20 | Weekly |
| `monetary_180d` | PSI + mean shift | PSI > 0.20 or mean shift > 20% | Weekly |
| `sessions_30d` | PSI | PSI > 0.20 | Weekly |
| `loyalty_tier` (categorical) | Chi-squared test on proportion | p < 0.05 | Monthly |
| `acquisition_channel` | Proportion drift | Any category shifts by > 10pp | Monthly |

**Action on alert:** Trigger a model retraining review. Do not auto-retrain without human sign-off.

---

## 2. Prediction Distribution Monitoring

Ensure the model is not drifting toward all-high or all-low predictions.

| Metric | Baseline (test set) | Alert Threshold |
|---|---|---|
| Mean churn probability | 0.47 | < 0.35 or > 0.60 |
| % predictions with prob > 0.70 | ~28% | < 15% or > 45% |
| % predicted class = 1 (at t=0.40) | ~52% | < 35% or > 70% |

**Log every prediction** with timestamp, customer_id (if provided), probability, and class. Aggregate weekly.

---

## 3. Business Outcome Tracking

Compare model predictions to actual observed churn 60 days after scoring.

| KPI | Definition | Target |
|---|---|---|
| Retention rate of flagged customers | % of predicted churners who made a purchase post-campaign | > 25% improvement over control |
| Campaign ROI per segment | Revenue retained / campaign cost | > 3x |
| False negative cost | High-value customers (monetary > Rs.2000) who churned but were not flagged | < 10% of high-value base |
| True positive rate (recall) on live data | Should match test set recall (0.88) | > 0.80 |

**Reporting cadence:** Campaign outcome report every 60 days (one churn window).

---

## 4. API Error Monitoring

Log and alert on operational failures.

| Signal | Alert Condition | Action |
|---|---|---|
| HTTP 5xx rate | > 1% of requests | Page on-call; check model.pkl availability |
| HTTP 422 rate | > 15% of requests | Investigate upstream CRM payload changes |
| Response latency (p95) | > 500ms | Check server load; consider horizontal scaling |
| Model load failure | Any startup failure | Block deployment; restore previous image |

**Recommended tools:** Prometheus + Grafana for metrics; Sentry for exception tracking.

---

## 5. Retraining Triggers

Retrain the model when ANY of the following conditions are met:

1. **Performance degradation:** Live recall drops below 0.80 on a monthly holdout cohort.
2. **Feature drift:** PSI > 0.20 on `recency_days` or `monetary_180d` for two consecutive weeks.
3. **Calendar trigger:** Mandatory quarterly retraining regardless of metrics (Jan, Apr, Jul, Oct).
4. **Business change:** New product category launched, loyalty programme restructured, or major acquisition channel shift.
5. **Label definition change:** If the churn window definition changes from 60 days, all historical labels must be recomputed before retraining.

**Retraining checklist:**
- [ ] Confirm snapshot date updated in `train_model.py`
- [ ] Rerun `python train_model.py --data data/rfm_new_snapshot.csv --out model.pkl`
- [ ] Re-execute `churn_model.ipynb` to regenerate `metrics.json`
- [ ] Compare new metrics.json against baseline — reject if test AUC < 0.85
- [ ] Update model version in `app/main.py` title field
- [ ] Redeploy Docker image

---

## 6. Responsible Use Note

This API provides a **risk score**, not a verdict.

**The retention team SHOULD:**
- Use scores to prioritise which customers to contact first.
- Apply human judgment before sending high-cost campaigns.
- Review all Gold/Platinum customers flagged as low-risk manually (known model blind spot).
- Use `risk_explanation` as a starting point for personalising outreach, not a script.

**The retention team SHOULD NOT:**
- Automatically send campaigns without any human review step.
- Use a low churn score to deny a customer a promotion they would otherwise receive.
- Share individual churn scores with the customer (scores are internal operational tools).
- Treat the model as infallible — high-value customers who churn suddenly (e.g., CUST00727 pattern) will not always be flagged.
- Use the API output for any purpose outside customer retention (no credit, pricing, or service denial decisions).

**Fairness monitoring:**
Review churn-flag rates broken down by `city_tier` and `age_group` every quarter.
If any subgroup is flagged at a rate more than 15 percentage points above the portfolio average, investigate for potential disparate impact before continuing campaigns.
