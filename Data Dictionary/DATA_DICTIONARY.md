# Healthcare Fraud Detection — Data Dictionary

## Tables Overview

| Table | Rows | Columns | Primary Key | Description |
|---|---|---|---|---|
| PROVIDER_LABELS | 6,763 | 2 | Provider | Fraud label per Medicare provider — target variable |
| BENEFICIARY | 202,524 | 25 | BeneID | Patient demographics, chronic conditions, coverage months |
| INPATIENT | 50,025 | 30 | ClaimID | Hospital inpatient admission claims |
| OUTPATIENT | 643,578 | 27 | ClaimID | Outpatient clinic visit claims |

---

## Table Relationships

| Foreign Key | References | Join Type |
|---|---|---|
| INPATIENT.Provider | PROVIDER_LABELS.Provider | Many to One |
| OUTPATIENT.Provider | PROVIDER_LABELS.Provider | Many to One |
| INPATIENT.BeneID | BENEFICIARY.BeneID | Many to One |
| OUTPATIENT.BeneID | BENEFICIARY.BeneID | Many to One |

---

## 1. PROVIDER_LABELS

**Purpose:** Contains one row per Medicare provider with fraud label. This is the target variable table used for model training.

| Column | Data Type | Nullable | Values | Description |
|---|---|---|---|---|
| Provider | VARCHAR | NO | PRV##### | Unique provider ID — Primary Key |
| PotentialFraud | VARCHAR | YES | Yes / No / NULL | Fraud label — Yes = fraudulent, No = legitimate, NULL = test set (1,353 unlabeled providers) |

**Notes:**
- Train set: 5,410 providers with labels (Yes or No)
- Test set: 1,353 providers with NULL label — model predicts these
- Fraud rate in labeled data: 9.35% (506 Yes out of 5,410)

---

## 2. BENEFICIARY

**Purpose:** Contains one row per Medicare beneficiary (patient). Includes demographics, chronic condition flags, and annual reimbursement amounts.

### Demographic Columns

| Column | Data Type | Nullable | Values | Description |
|---|---|---|---|---|
| BeneID | VARCHAR | NO | BENE##### | Unique beneficiary ID — Primary Key |
| DOB | DATE | NO | YYYY-MM-DD | Date of birth — used to calculate patient age |
| DOD | DATE | YES | YYYY-MM-DD / NULL | Date of death — NULL means patient is alive. NULL count = 200,529 (99.01%) |
| Gender | INTEGER | NO | 1 / 2 | Patient gender — 1 = Male, 2 = Female |
| Race | INTEGER | NO | 1 to 5 | Patient race code — encoded numeric value |
| RenalDiseaseIndicator | INTEGER | NO | 0 / 1 | Whether patient has renal disease — 0 = No, 1 = Yes |
| State | INTEGER | NO | Numeric code | US state code where patient resides |
| County | INTEGER | NO | Numeric code | County code within state |

### Coverage Columns

| Column | Data Type | Nullable | Values | Description |
|---|---|---|---|---|
| NoOfMonths_PartACov | INTEGER | NO | 0 to 12 | Number of months patient had Medicare Part A (hospital) coverage in the year |
| NoOfMonths_PartBCov | INTEGER | NO | 0 to 12 | Number of months patient had Medicare Part B (outpatient) coverage in the year |

### Chronic Condition Columns
**All chronic condition columns follow the same encoding: 1 = Condition NOT present, 2 = Condition IS present**

| Column | Data Type | Nullable | Condition |
|---|---|---|---|
| ChronicCond_Alzheimer | INTEGER | NO | Alzheimer's disease |
| ChronicCond_Heartfailure | INTEGER | NO | Heart failure |
| ChronicCond_KidneyDisease | INTEGER | NO | Chronic kidney disease |
| ChronicCond_Cancer | INTEGER | NO | Cancer |
| ChronicCond_ObstrPulmonary | INTEGER | NO | Chronic obstructive pulmonary disease |
| ChronicCond_Depression | INTEGER | NO | Depression |
| ChronicCond_Diabetes | INTEGER | NO | Diabetes |
| ChronicCond_IschemicHeart | INTEGER | NO | Ischemic heart disease |
| ChronicCond_Osteoporasis | INTEGER | NO | Osteoporosis |
| ChronicCond_rheumatoidarthritis | INTEGER | NO | Rheumatoid arthritis |
| ChronicCond_stroke | INTEGER | NO | Stroke |

### Annual Reimbursement Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| IPAnnualReimbursementAmt | INTEGER | NO | Total inpatient reimbursement amount paid by insurance for patient in that year |
| IPAnnualDeductibleAmt | INTEGER | NO | Total inpatient deductible paid by patient in that year |
| OPAnnualReimbursementAmt | INTEGER | NO | Total outpatient reimbursement amount paid by insurance for patient in that year |
| OPAnnualDeductibleAmt | INTEGER | NO | Total outpatient deductible paid by patient in that year |

---

## 3. INPATIENT

**Purpose:** Contains one row per inpatient (hospital admission) claim. Linked to both PROVIDER_LABELS and BENEFICIARY.

### Claim Identifier Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| BeneID | VARCHAR | NO | Patient ID — Foreign Key to BENEFICIARY |
| ClaimID | VARCHAR | NO | Unique claim identifier — Primary Key |
| Provider | VARCHAR | NO | Provider ID — Foreign Key to PROVIDER_LABELS |

### Claim Date Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| ClaimStartDt | DATE | NO | Date claim period started |
| ClaimEndDt | DATE | NO | Date claim period ended |
| AdmissionDt | DATE | NO | Date patient was admitted to hospital |
| DischargeDt | DATE | NO | Date patient was discharged from hospital |

### Financial Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| InscClaimAmtReimbursed | INTEGER | NO | Total amount reimbursed by insurance for this claim. Range: $0 to $125,000. Avg: $10,091 |
| DeductibleAmtPaid | INTEGER | YES | Amount paid by patient as deductible. NULL filled with 0 |

### Physician Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| AttendingPhysician | VARCHAR | YES | ID of attending physician. NULL in 1,712 rows — filled with UNKNOWN |
| OperatingPhysician | VARCHAR | YES | ID of operating physician. Frequently NULL for non-surgical cases |
| OtherPhysician | VARCHAR | YES | ID of any other physician involved in care |

### Diagnosis and Procedure Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| ClmAdmitDiagnosisCode | VARCHAR | YES | ICD diagnosis code at time of admission |
| DiagnosisGroupCode | VARCHAR | YES | Grouped diagnosis category code |
| ClmDiagnosisCode_1 | VARCHAR | NO | Primary diagnosis code — ICD format |
| ClmDiagnosisCode_2 to _10 | VARCHAR | YES | Secondary diagnosis codes — up to 10 total. Higher numbers increasingly sparse |
| ClmProcedureCode_1 to _6 | VARCHAR | YES | Medical procedure codes — up to 6 total. Frequently NULL as not all claims have procedures |

---

## 4. OUTPATIENT

**Purpose:** Contains one row per outpatient (clinic visit) claim. Similar structure to INPATIENT but without admission and discharge dates.

### Claim Identifier Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| BeneID | VARCHAR | NO | Patient ID — Foreign Key to BENEFICIARY |
| ClaimID | VARCHAR | NO | Unique claim identifier — Primary Key |
| Provider | VARCHAR | NO | Provider ID — Foreign Key to PROVIDER_LABELS |

### Claim Date Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| ClaimStartDt | DATE | NO | Date claim period started |
| ClaimEndDt | DATE | NO | Date claim period ended |

**Note:** Outpatient does NOT have AdmissionDt or DischargeDt — outpatient visits do not involve hospital admission.

### Financial Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| InscClaimAmtReimbursed | INTEGER | NO | Total amount reimbursed by insurance. Range: $0 to $102,500. Avg: $287 |
| DeductibleAmtPaid | INTEGER | NO | Amount paid by patient as deductible |

### Physician Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| AttendingPhysician | VARCHAR | YES | ID of attending physician |
| OperatingPhysician | VARCHAR | YES | ID of operating physician — NULL in 531,357 rows (82.6%) as most outpatient visits have no surgery |
| OtherPhysician | VARCHAR | YES | ID of any other physician |

### Diagnosis and Procedure Columns

| Column | Data Type | Nullable | Description |
|---|---|---|---|
| ClmAdmitDiagnosisCode | VARCHAR | YES | Admission diagnosis code — NULL in 512,348 rows (79.6%). Structural NULL — outpatient visits rarely require admit diagnosis |
| ClmDiagnosisCode_1 | VARCHAR | NO | Primary diagnosis code — ICD format |
| ClmDiagnosisCode_2 to _10 | VARCHAR | YES | Secondary diagnosis codes — up to 10 total |
| ClmProcedureCode_1 to _6 | VARCHAR | YES | Procedure codes — NULL in 99.9% of rows as outpatient rarely has procedure codes |

---

## Engineered Features (Created During Modeling)

These columns do not exist in raw data — they are created during feature engineering in Python.

| Feature | Source Columns | Formula | Purpose |
|---|---|---|---|
| TotalChronicConditions | All ChronicCond columns | Count of columns where value = 2 | Total active chronic conditions per patient |
| Age | DOB | (2009-12-31 minus DOB) / 365.25 | Patient age in years |
| IsDeceased | DOD | 1 if DOD not null else 0 | Binary flag — patient alive or deceased |
| ClaimDuration | ClaimStartDt, ClaimEndDt | ClaimEndDt minus ClaimStartDt in days | Length of claim period |
| AdmissionDuration | AdmissionDt, DischargeDt | DischargeDt minus AdmissionDt in days | Actual length of hospital stay |
| CoverageRatio | NoOfMonths_PartACov, NoOfMonths_PartBCov | (PartA + PartB) / 24 | Combined coverage ratio 0 to 1 |
| ProviderAvgReimbursement | InscClaimAmtReimbursed | Mean claim per provider — train only | Provider-level billing pattern |
| ProviderClaimCount | ClaimID | Count of claims per provider — train only | Provider claim volume |
| ProviderFraudRate | target (0/1) | Mean fraud label per provider — train only | Historical fraud rate per provider |
| ProviderAvgChronicCond | TotalChronicConditions | Mean chronic conditions per provider — train only | Provider-level diagnosis pattern |

---

## Data Quality Summary

| Check | Result |
|---|---|
| Duplicate Provider IDs | 0 |
| Duplicate ClaimIDs — Inpatient | 0 |
| Duplicate ClaimIDs — Outpatient | 0 |
| Duplicate BeneIDs — Beneficiary | 0 |
| Negative claim amounts | 0 |
| Invalid date ranges (end before start) | 0 |
| Discharge before admission | 0 |
| Inpatient claims unmatched to provider | 0 |
| Outpatient claims unmatched to provider | 0 |
| Inpatient claims unmatched to beneficiary | 0 |
| Outpatient claims unmatched to beneficiary | 0 |
| Invalid gender values | 0 |
| Invalid chronic condition values | 0 |
| Invalid coverage month values | 0 |
