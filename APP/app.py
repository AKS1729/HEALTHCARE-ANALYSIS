import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# DATA ROUTE
DATA_DIR = Path(r"C:\Users\singh\Desktop\Internship\project_2\Healthcare_data_sets")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Fraud Detector",
    page_icon="🏥",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border-left: 4px solid #1F3864;
        margin-bottom: 0.5rem;
    }
    .fraud-badge {
        background: #f44336; color: white;
        padding: 4px 12px; border-radius: 20px;
        font-weight: bold; font-size: 14px;
    }
    .legit-badge {
        background: #4CAF50; color: white;
        padding: 4px 12px; border-radius: 20px;
        font-weight: bold; font-size: 14px;
    }
    h1 { color: #1F3864; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 500; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING & MERGING (Train + Test)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Loading & merging datasets...")
def load_data():
    # Provider labels — train has fraud label, test does not
    train_prov = pd.read_csv(DATA_DIR / "Train_Provider_Labels.csv")
    test_prov = pd.read_csv(DATA_DIR / "Test_Provider_Labels.csv")
    test_prov["PotentialFraud"] = np.nan
    provider_df = pd.concat([train_prov, test_prov], ignore_index=True)

    # Beneficiary
    train_bene = pd.read_csv(DATA_DIR / "Train_Beneficiary.csv")
    test_bene = pd.read_csv(DATA_DIR / "Test_Beneficiary.csv")
    beneficiary_df = pd.concat([train_bene, test_bene], ignore_index=True)
    beneficiary_df = beneficiary_df.drop_duplicates(subset="BeneID", keep="first")

    # Inpatient
    train_ip = pd.read_csv(DATA_DIR / "Train_Inpatient.csv")
    test_ip = pd.read_csv(DATA_DIR / "Test_Inpatient.csv")
    inpatient_df = pd.concat([train_ip, test_ip], ignore_index=True)
    inpatient_df["DeductibleAmtPaid"] = inpatient_df["DeductibleAmtPaid"].fillna(0)
    inpatient_df["AttendingPhysician"] = inpatient_df["AttendingPhysician"].fillna("UNKNOWN")
    inpatient_df["OperatingPhysician"] = inpatient_df["OperatingPhysician"].fillna("UNKNOWN")

    # Outpatient
    train_op = pd.read_csv(DATA_DIR / "Train_Outpatient.csv")
    test_op = pd.read_csv(DATA_DIR / "Test_Outpatient.csv")
    outpatient_df = pd.concat([train_op, test_op], ignore_index=True)

    return provider_df, beneficiary_df, inpatient_df, outpatient_df


@st.cache_data(show_spinner="Building features...")
def build_features(_provider_df, _beneficiary_df, _inpatient_df):
    df = _inpatient_df.merge(_provider_df, on="Provider", how="inner")
    df = df.merge(_beneficiary_df, on="BeneID", how="left")

    # Date parsing
    for col in ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt", "DOB", "DOD"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Feature engineering
    chronic_cols = [c for c in df.columns if c.startswith("ChronicCond_")]
    df["TotalChronicConditions"] = df[chronic_cols].apply(
        lambda r: sum(1 for v in r if v == 2), axis=1
    )

    ref_date = pd.Timestamp("2009-12-31")
    df["Age"] = ((ref_date - df["DOB"]).dt.days / 365.25).fillna(0).astype(int)
    df["IsDeceased"] = df["DOD"].notna().astype(int)
    df["ClaimDuration"] = (df["ClaimEndDt"] - df["ClaimStartDt"]).dt.days.fillna(0)
    df["AdmissionDuration"] = (df["DischargeDt"] - df["AdmissionDt"]).dt.days.fillna(0)
    df["CoverageRatio"] = (df["NoOfMonths_PartACov"] + df["NoOfMonths_PartBCov"]) / 24

    return df


@st.cache_resource(show_spinner="Training XGBoost & Random Forest...")
def train_models(_df):
    labeled = _df[_df["PotentialFraud"].isin(["Yes", "No"])].copy()
    labeled["target"] = (labeled["PotentialFraud"] == "Yes").astype(int)

    feature_cols = [
        "InscClaimAmtReimbursed", "DeductibleAmtPaid",
        "NoOfMonths_PartACov", "NoOfMonths_PartBCov",
        "IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt",
        "OPAnnualReimbursementAmt", "OPAnnualDeductibleAmt",
        "TotalChronicConditions", "Age", "IsDeceased",
        "ClaimDuration", "AdmissionDuration", "CoverageRatio",
        "Gender", "Race",
    ]

    feature_cols = [c for c in feature_cols if c in labeled.columns]

    X = labeled[feature_cols].fillna(0)
    y = labeled["target"]

    train_idx, test_idx = train_test_split(
        labeled.index,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_data = labeled.loc[train_idx]

    prov_stats = train_data.groupby("Provider").agg(
        ProviderAvgReimbursement=("InscClaimAmtReimbursed", "mean"),
        ProviderClaimCount=("ClaimID", "count"),
        ProviderAvgChronicCond=("TotalChronicConditions", "mean"),
        ProviderFraudRate=("target", "mean"),
    ).reset_index()

    labeled = labeled.merge(prov_stats, on="Provider", how="left")

    for c in [
        "ProviderAvgReimbursement",
        "ProviderClaimCount",
        "ProviderAvgChronicCond",
        "ProviderFraudRate"
    ]:
        labeled[c] = labeled[c].fillna(labeled[c].median())

    feature_cols += [
        "ProviderAvgReimbursement",
        "ProviderClaimCount",
        "ProviderAvgChronicCond",
        "ProviderFraudRate"
    ]

    feature_cols = [c for c in feature_cols if c in labeled.columns]

    X = labeled[feature_cols].fillna(0)
    y = labeled["target"]

    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )
    xgb.fit(X_train_sm, y_train_sm)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    rf.fit(X_train_sm, y_train_sm)

    xgb_pred = xgb.predict(X_test)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]

    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]

    results = {
        "xgb": {
            "model": xgb,
            "pred": xgb_pred,
            "proba": xgb_proba,
            "acc": accuracy_score(y_test, xgb_pred),
            "auc": roc_auc_score(y_test, xgb_proba),
            "report": classification_report(
                y_test,
                xgb_pred,
                target_names=["Legitimate", "Fraudulent"],
                output_dict=True
            ),
            "cm": confusion_matrix(y_test, xgb_pred),
        },
        "rf": {
            "model": rf,
            "pred": rf_pred,
            "proba": rf_proba,
            "acc": accuracy_score(y_test, rf_pred),
            "auc": roc_auc_score(y_test, rf_proba),
            "report": classification_report(
                y_test,
                rf_pred,
                target_names=["Legitimate", "Fraudulent"],
                output_dict=True
            ),
            "cm": confusion_matrix(y_test, rf_pred),
        },
        "feature_cols": feature_cols,
        "prov_stats": prov_stats,
        "y_test": y_test,
        "X_test": X_test,
    }

    return results


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
provider_df, beneficiary_df, inpatient_df, outpatient_df = load_data()
df = build_features(provider_df, beneficiary_df, inpatient_df)
results = train_models(df)

labeled_df = df[df["PotentialFraud"].isin(["Yes", "No"])]
fraud_counts = provider_df["PotentialFraud"].value_counts()


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("🏥 Healthcare Fraud Detection System")
st.caption("Medicare provider fraud analysis — Train + Test data merged | XGBoost & Random Forest")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🔍 Single Prediction",
    "📂 Batch Upload",
    "🤖 Model Performance"
])


# ─────────────────────────────────────────────
# TAB 1: OVERVIEW
# ─────────────────────────────────────────────
with tab1:
    c1, c2, c3, c4 = st.columns(4)

    total_prov = len(provider_df)
    fraud_pct = round(
        fraud_counts.get("Yes", 0) / fraud_counts[["Yes", "No"]].sum() * 100,
        2
    )

    c1.metric("Total Providers", f"{total_prov:,}")
    c2.metric("Fraudulent", f"{fraud_counts.get('Yes', 0):,}", f"{fraud_pct}%")
    c3.metric("XGBoost Accuracy", f"{results['xgb']['acc'] * 100:.2f}%")
    c4.metric("XGBoost ROC-AUC", f"{results['xgb']['auc']:.4f}")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Fraud vs Legitimate Providers")

        fig, ax = plt.subplots(figsize=(5, 3.5))
        bars = ax.bar(
            ["Legitimate", "Fraudulent"],
            [fraud_counts.get("No", 0), fraud_counts.get("Yes", 0)],
            color=["#1F3864", "#F4A622"],
            edgecolor="white",
            width=0.5
        )

        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 30,
                f"{int(b.get_height()):,}",
                ha="center",
                fontweight="bold",
                fontsize=11
            )

        ax.set_ylabel("Provider Count")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

    with col_b:
        st.subheader("Avg Claim Amount")

        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        sources = ["Inpatient", "Outpatient"]

        avgs = [
            round(inpatient_df["InscClaimAmtReimbursed"].mean(), 2),
            round(outpatient_df["InscClaimAmtReimbursed"].mean(), 2),
        ]

        bars2 = ax2.bar(
            sources,
            avgs,
            color=["#1F3864", "#2196F3"],
            edgecolor="white",
            width=0.4
        )

        for b in bars2:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 50,
                f"${b.get_height():,.0f}",
                ha="center",
                fontweight="bold",
                fontsize=11
            )

        ax2.set_ylabel("Avg Reimbursement ($)")
        ax2.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig2)

    st.subheader("Dataset Summary")

    summary = pd.DataFrame({
        "Dataset": ["Provider Labels", "Beneficiary", "Inpatient", "Outpatient"],
        "Train Rows": [
            len(pd.read_csv(DATA_DIR / "Train_Provider_Labels.csv")),
            len(pd.read_csv(DATA_DIR / "Train_Beneficiary.csv")),
            len(pd.read_csv(DATA_DIR / "Train_Inpatient.csv")),
            len(pd.read_csv(DATA_DIR / "Train_Outpatient.csv")),
        ],
        "Test Rows": [
            len(pd.read_csv(DATA_DIR / "Test_Provider_Labels.csv")),
            len(pd.read_csv(DATA_DIR / "Test_Beneficiary.csv")),
            len(pd.read_csv(DATA_DIR / "Test_Inpatient.csv")),
            len(pd.read_csv(DATA_DIR / "Test_Outpatient.csv")),
        ],
    })

    summary["Total"] = summary["Train Rows"] + summary["Test Rows"]
    st.dataframe(summary, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# TAB 2: SINGLE PREDICTION
# ─────────────────────────────────────────────
with tab2:
    st.subheader("Predict Fraud for a Single Claim")
    st.info("Enter claim and beneficiary details below. The app uses your XGBoost model to predict fraud probability.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            claim_amt = st.number_input("Claim Amount Reimbursed ($)", 0, 200000, 5000, 500)
            deductible = st.number_input("Deductible Paid ($)", 0, 10000, 1068, 100)
            claim_dur = st.number_input("Claim Duration (days)", 0, 60, 1)
            admit_dur = st.number_input("Admission Duration (days)", 0, 60, 5)

        with c2:
            age = st.number_input("Patient Age", 0, 120, 70)
            gender = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
            race = st.selectbox("Race", [1, 2, 3, 4, 5], index=0)
            is_deceased = st.selectbox("Is Patient Deceased?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

        with c3:
            chronic = st.slider("Total Chronic Conditions", 0, 11, 3)
            part_a = st.slider("Part A Coverage Months", 0, 12, 12)
            part_b = st.slider("Part B Coverage Months", 0, 12, 12)
            ip_reimb = st.number_input("IP Annual Reimbursement ($)", 0, 500000, 10000, 1000)
            op_reimb = st.number_input("OP Annual Reimbursement ($)", 0, 100000, 3000, 500)

        submitted = st.form_submit_button("🔍 Predict Fraud", use_container_width=True)

    if submitted:
        feature_cols = results["feature_cols"]
        input_dict = {c: 0 for c in feature_cols}

        input_dict.update({
            "InscClaimAmtReimbursed": claim_amt,
            "DeductibleAmtPaid": deductible,
            "NoOfMonths_PartACov": part_a,
            "NoOfMonths_PartBCov": part_b,
            "IPAnnualReimbursementAmt": ip_reimb,
            "OPAnnualReimbursementAmt": op_reimb,
            "IPAnnualDeductibleAmt": 0,
            "OPAnnualDeductibleAmt": 0,
            "TotalChronicConditions": chronic,
            "Age": age,
            "IsDeceased": is_deceased,
            "ClaimDuration": claim_dur,
            "AdmissionDuration": admit_dur,
            "CoverageRatio": (part_a + part_b) / 24,
            "Gender": gender,
            "Race": race,
        })

        for c in [
            "ProviderAvgReimbursement",
            "ProviderClaimCount",
            "ProviderAvgChronicCond",
            "ProviderFraudRate"
        ]:
            if c in feature_cols:
                col_data = results["X_test"][c]
                input_dict[c] = float(col_data.median())

        X_input = pd.DataFrame([input_dict])[feature_cols]

        xgb_prob = results["xgb"]["model"].predict_proba(X_input)[0][1]
        rf_prob = results["rf"]["model"].predict_proba(X_input)[0][1]
        avg_prob = (xgb_prob + rf_prob) / 2

        r1, r2, r3 = st.columns(3)

        r1.metric("XGBoost Fraud Probability", f"{xgb_prob * 100:.1f}%")
        r2.metric("Random Forest Fraud Probability", f"{rf_prob * 100:.1f}%")
        r3.metric("Ensemble Probability", f"{avg_prob * 100:.1f}%")

        if avg_prob >= 0.5:
            st.markdown(
                f'<div style="margin-top:1rem"><span class="fraud-badge">🚨 HIGH FRAUD RISK — {avg_prob * 100:.1f}% probability</span></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div style="margin-top:1rem"><span class="legit-badge">✅ LOW FRAUD RISK — {avg_prob * 100:.1f}% probability</span></div>',
                unsafe_allow_html=True
            )

        fig, ax = plt.subplots(figsize=(6, 1.2))

        ax.barh(
            ["Fraud Probability"],
            [avg_prob],
            color="#f44336" if avg_prob >= 0.5 else "#4CAF50",
            height=0.5
        )

        ax.barh(
            ["Fraud Probability"],
            [1 - avg_prob],
            left=[avg_prob],
            color="#e0e0e0",
            height=0.5
        )

        ax.set_xlim(0, 1)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Threshold 0.5")
        ax.set_xlabel("Probability")
        ax.spines[["top", "right", "left"]].set_visible(False)
        st.pyplot(fig)


# ─────────────────────────────────────────────
# TAB 3: BATCH UPLOAD
# ─────────────────────────────────────────────
with tab3:
    st.subheader("Batch Fraud Prediction — Upload Inpatient CSV")
    st.markdown("Upload an inpatient claims CSV with the same columns as the training data.")

    uploaded = st.file_uploader("Upload Inpatient CSV", type=["csv"])

    if uploaded:
        batch = pd.read_csv(uploaded)

        st.write(f"Loaded {len(batch):,} rows | {batch.shape[1]} columns")

        batch = batch.merge(beneficiary_df, on="BeneID", how="left")
        batch = batch.merge(results["prov_stats"], on="Provider", how="left")

        for col in ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt", "DOB", "DOD"]:
            if col in batch.columns:
                batch[col] = pd.to_datetime(batch[col], errors="coerce")

        chronic_cols = [c for c in batch.columns if c.startswith("ChronicCond_")]

        batch["TotalChronicConditions"] = batch[chronic_cols].apply(
            lambda r: sum(1 for v in r if v == 2), axis=1
        ) if chronic_cols else 0

        ref_date = pd.Timestamp("2009-12-31")

        if "DOB" in batch.columns:
            batch["Age"] = ((ref_date - batch["DOB"]).dt.days / 365.25).fillna(0).astype(int)
        else:
            batch["Age"] = 0

        batch["IsDeceased"] = batch["DOD"].notna().astype(int) if "DOD" in batch.columns else 0

        batch["ClaimDuration"] = (
            batch["ClaimEndDt"] - batch["ClaimStartDt"]
        ).dt.days.fillna(0) if "ClaimEndDt" in batch.columns else 0

        batch["AdmissionDuration"] = (
            batch["DischargeDt"] - batch["AdmissionDt"]
        ).dt.days.fillna(0) if "DischargeDt" in batch.columns else 0

        batch["CoverageRatio"] = (
            batch.get("NoOfMonths_PartACov", 12) +
            batch.get("NoOfMonths_PartBCov", 12)
        ) / 24

        for c in [
            "ProviderAvgReimbursement",
            "ProviderClaimCount",
            "ProviderAvgChronicCond",
            "ProviderFraudRate"
        ]:
            if c not in batch.columns:
                batch[c] = 0

        feature_cols = results["feature_cols"]
        X_batch = batch.reindex(columns=feature_cols, fill_value=0)

        batch["FraudProbability_XGB"] = results["xgb"]["model"].predict_proba(X_batch)[:, 1].round(4)
        batch["FraudProbability_RF"] = results["rf"]["model"].predict_proba(X_batch)[:, 1].round(4)

        batch["EnsembleProbability"] = (
            (batch["FraudProbability_XGB"] + batch["FraudProbability_RF"]) / 2
        ).round(4)

        batch["FraudPrediction"] = batch["EnsembleProbability"].apply(
            lambda x: "Fraudulent" if x >= 0.5 else "Legitimate"
        )

        st.dataframe(
            batch[
                [
                    "BeneID",
                    "Provider",
                    "InscClaimAmtReimbursed",
                    "FraudProbability_XGB",
                    "FraudProbability_RF",
                    "EnsembleProbability",
                    "FraudPrediction"
                ]
            ].head(100),
            use_container_width=True,
            hide_index=True
        )

        fraud_in_batch = (batch["FraudPrediction"] == "Fraudulent").sum()

        st.metric(
            "Flagged as Fraudulent",
            f"{fraud_in_batch:,} / {len(batch):,}",
            f"{fraud_in_batch / len(batch) * 100:.1f}%"
        )

        csv_out = batch[
            [
                "BeneID",
                "Provider",
                "InscClaimAmtReimbursed",
                "FraudProbability_XGB",
                "FraudProbability_RF",
                "EnsembleProbability",
                "FraudPrediction"
            ]
        ].to_csv(index=False)

        st.download_button(
            "⬇ Download Predictions CSV",
            csv_out,
            "fraud_predictions.csv",
            "text/csv"
        )


# ─────────────────────────────────────────────
# TAB 4: MODEL PERFORMANCE
# ─────────────────────────────────────────────
with tab4:
    st.subheader("Model Performance Comparison")

    col1, col2 = st.columns(2)

    for col, key, name, color in [
        (col1, "xgb", "XGBoost", "#1F3864"),
        (col2, "rf", "Random Forest", "#F4A622"),
    ]:
        with col:
            st.markdown(f"#### {name}")

            r = results[key]

            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{r['acc'] * 100:.2f}%")
            m2.metric("ROC-AUC", f"{r['auc']:.4f}")

            rep = r["report"]

            rep_df = pd.DataFrame({
                "Class": ["Legitimate", "Fraudulent", "Macro Avg"],
                "Precision": [
                    rep["Legitimate"]["precision"],
                    rep["Fraudulent"]["precision"],
                    rep["macro avg"]["precision"]
                ],
                "Recall": [
                    rep["Legitimate"]["recall"],
                    rep["Fraudulent"]["recall"],
                    rep["macro avg"]["recall"]
                ],
                "F1-Score": [
                    rep["Legitimate"]["f1-score"],
                    rep["Fraudulent"]["f1-score"],
                    rep["macro avg"]["f1-score"]
                ],
            }).round(4)

            st.dataframe(rep_df, hide_index=True, use_container_width=True)

            cm = r["cm"]

            fig, ax = plt.subplots(figsize=(3.5, 3))
            im = ax.imshow(cm, cmap="Blues")

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])

            ax.set_xticklabels(["Legit", "Fraud"])
            ax.set_yticklabels(["Legit", "Fraud"])

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"{name} — Confusion Matrix")

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=14,
                        fontweight="bold"
                    )

            fig.tight_layout()
            st.pyplot(fig)

    st.divider()
    st.subheader("Feature Importance — XGBoost")

    imp = pd.Series(
        results["xgb"]["model"].feature_importances_,
        index=results["feature_cols"]
    ).sort_values(ascending=True).tail(15)

    fig3, ax3 = plt.subplots(figsize=(7, 5))

    ax3.barh(imp.index, imp.values, color="#1F3864")
    ax3.set_xlabel("Importance Score")
    ax3.spines[["top", "right"]].set_visible(False)

    st.pyplot(fig3)