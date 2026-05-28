# 🏥 Healthcare Fraud Detection System
### End-to-End Machine Learning Pipeline for Medicare Provider Fraud Analysis

---

## 🔗 Live Links

| Resource | Link |
|---|---|
| 🌐 Streamlit Web App | *Add your Streamlit URL after deployment* |
| 📊 Power BI Dashboard | *Add your Power BI Service URL after publishing* |

---

## 📌 Project Overview

Medicare fraud costs the US healthcare system billions of dollars annually. Fraudulent providers submit inflated, duplicate, or phantom claims — and by the time fraud is detected, the money is already paid out.

This project builds a complete end-to-end machine learning system that identifies fraudulent Medicare providers **before claims are paid** — using inpatient claims, outpatient claims, and beneficiary data across 893,603 records.

The final XGBoost model achieves **96.91% accuracy** and **0.9958 ROC-AUC** with a fraud precision of **1.00** — meaning every provider flagged as fraudulent is confirmed fraud with zero false accusations.

---

## 🎯 Problem Statement

Using Medicare claims data, build a classification model that identifies whether a healthcare provider is fraudulent or legitimate — enabling proactive fraud prevention before payment is released.

**Target Variable:** `PotentialFraud` — Yes (Fraudulent) / No (Legitimate)

---

## 📊 Dataset Overview

| Dataset | Files | Total Rows | Description |
|---|---|---|---|
| Provider Labels | Train + Test merged | 6,763 | Fraud label per provider — target variable |
| Beneficiary | Train + Test merged | 202,524 | Patient demographics, chronic conditions, coverage |
| Inpatient Claims | Train + Test merged | 50,025 | Hospital admission claims |
| Outpatient Claims | Train + Test merged | 643,578 | Clinic and outpatient visit claims |

**Total records processed: 893,603 across 8 raw CSV files**

---

## 🔑 Key Results

| Metric | XGBoost | Random Forest |
|---|---|---|
| Test Accuracy | **96.91%** | 91.81% |
| ROC-AUC | **0.9958** | 0.9719 |
| Fraud Precision | **1.00** | 0.99 |
| Fraud Recall | **0.95** | 0.87 |
| Fraud F1-Score | **0.97** | 0.92 |

**Selected Model: XGBoost**
- Fraud Precision of 1.00 — zero false fraud accusations
- Fraud Recall of 0.95 — catches 95 out of every 100 fraudulent providers
- No overfitting — train vs test accuracy within 3%

---

## 🛠️ Technology Stack

| Tool | Purpose |
|---|---|
| Python | Data processing, feature engineering, model training |
| SQL — Snowflake | 11-section EDA audit, referential integrity checks, fraud signal queries |
| Databricks | Cloud-based ML pipeline execution |
| XGBoost | Primary fraud detection model |
| Random Forest | Benchmark model |
| imbalanced-learn (SMOTE) | Handling class imbalance |
| scikit-learn | ML pipeline, metrics, train-test split |
| Streamlit | Interactive web application |
| Power BI | 3 interactive business dashboards |
| Pandas / NumPy | Data manipulation |

---

## 🗂️ Project Structure

```
Healthcare-Fraud-Detection/
│
├── data/                          
│   ├── Train_Provider_Labels.csv
│   ├── Test_Provider_Labels.csv
│   ├── Train_Beneficiary.csv
│   ├── Test_Beneficiary.csv
│   ├── Train_Inpatient.csv
│   ├── Test_Inpatient.csv
│   ├── Train_Outpatient.csv
│   └── Test_Outpatient.csv
│
├── powerbi_data/                  
│   ├── D1_fraud_provider_summary.csv
│   ├── D1_claim_type_summary.csv
│   ├── D2_claim_by_fraud_label.csv
│   ├── D2_monthly_claim_trend.csv
│   ├── D2_los_by_fraud_label.csv
│   ├── D2_state_heatmap.csv
│   ├── D3_alive_deceased.csv
│   ├── D3_gender_distribution.csv
│   ├── D3_chronic_conditions.csv
│   ├── D3_reimbursement_summary.csv
│   └── D3_renal_disease.csv
│
├── sql/
│   └── healthcare_fraud_eda.sql   
│
├── notebooks/
│   └── healthcare_fraud_databricks.ipynb
│
├── presentation/
│   └── Healthcare_Fraud_Detection.pptx
│
├── app.py                         
├── requirements.txt               
└── README.md                      
```

---

## ⚙️ Feature Engineering

10 new features engineered from raw columns:

| Feature | Logic | Fraud Signal |
|---|---|---|
| TotalChronicConditions | Count of chronic conditions per patient | Fraud providers over-diagnose patients |
| Age | Patient age as of 2009-12-31 | Elderly patients are primary fraud targets |
| IsDeceased | 1 if Date of Death is present | Claims after death = direct fraud signal |
| ClaimDuration | ClaimEndDt minus ClaimStartDt in days | Inflated claim periods = overbilling |
| AdmissionDuration | DischargeDt minus AdmissionDt in days | Artificially long stays = more billing |
| CoverageRatio | (PartA + PartB months) / 24 | Fraud targets fully covered patients |
| ProviderAvgReimbursement | Mean claim per provider — train only | High avg = systematic overbilling |
| ProviderClaimCount | Total claims per provider — train only | Volume anomaly = phantom billing |
| ProviderFraudRate | Historical fraud rate per provider — train only | Strongest single predictor |
| ProviderAvgChronicCond | Avg chronic conditions per provider — train only | Diagnosis inflation at provider level |

> All 4 provider-level features calculated from training data only then joined to test — no data leakage.

---

## 🔍 EDA Highlights (Snowflake SQL)

- Zero duplicates across all 4 tables
- 100% referential integrity — all claims matched to valid providers and beneficiaries
- Zero invalid date ranges, zero negative claim amounts
- Fraud rate: **9.35%** among labeled providers (506 out of 5,410)
- Top provider filed **604 inpatient claims** — 3x the average
- Avg inpatient claim: **$10,091** vs outpatient: **$287** — 35x difference
- Average length of stay: **5.69 days** (range 0–35 days)

---

## 📈 Power BI Dashboards

| Dashboard | Audience | Purpose |
|---|---|---|
| Executive Fraud Overview | Senior Management | High-level fraud exposure across 6,763 providers |
| Claims Risk & Financial Analysis | Fraud Analysts | Claim patterns, billing anomalies, monthly trends |
| Beneficiary & Patient Profile | Policy Teams | Patient demographics and chronic condition analysis |

---

## 🌐 Streamlit Web Application

| Tab | Functionality |
|---|---|
| Overview | KPI cards, fraud distribution chart, dataset summary |
| Single Prediction | Enter claim details and get real-time fraud probability |
| Batch Upload | Upload inpatient CSV, predict fraud for all rows, download results |
| Model Performance | Classification report, confusion matrix, feature importance chart |

---

## 🚀 How to Run Locally

```bash
git clone https://github.com/yourusername/Healthcare-Fraud-Detection.git
cd Healthcare-Fraud-Detection
pip install -r requirements.txt
streamlit run app.py
```

Place all 8 CSV files in the same folder as app.py before running.

---

## 💡 Key Insights

1. Fraudulent providers bill significantly higher per claim — overbilling is the primary fraud mechanism
2. Top provider filed 604 inpatient claims — 3x the average — volume concentration is a confirmed fraud pattern
3. Fraudulent providers report more chronic conditions per patient — systematic diagnosis inflation
4. Claims filed after patient death are confirmed in the data — irrefutable fraud signal
5. XGBoost Fraud Precision = 1.00 — every provider flagged is genuinely fraudulent
6. 1,353 unlabeled test providers can now be scored for proactive investigation
