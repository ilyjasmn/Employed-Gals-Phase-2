"""Credit Score Classifier - Streamlit app (Team Project)."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
LABELS = ["Poor", "Standard", "Good"]
COLORS = {"Poor": "red", "Standard": "orange", "Good": "green"}
CAT_COLS = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]

st.set_page_config(page_title="Credit Score Classifier", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_meta():
    return json.loads((HERE / "meta.json").read_text())


model, meta = load_model(), load_meta()
NUM_COLS = list(meta["num"].keys())

# Results from our Colab notebook (validation set, 20,000 rows)
COMPARISON = pd.DataFrame({
    "Model": ["Multinomial Logistic Regression", "XGBoost"],
    "Accuracy": [0.6604, 0.7504],
    "Poor Precision": [0.6572, 0.7611],
    "Poor Recall": [0.5530, 0.7077],
    "Poor F1": [0.6006, 0.7334],
    "Poor -> Good Errors": [537, 337],
    "Poor -> Good Error Rate": [0.0926, 0.0581],
})

st.title("💳 Credit Score Classifier")
st.caption("Predicts a customer's credit score bracket (Poor / Standard / Good) "
           "from their monthly financial snapshot using XGBoost.")

tab_predict, tab_compare, tab_features, tab_about = st.tabs(
    ["🔮 Predict", "📊 Model Comparison", "⭐ What Matters Most", "ℹ️ About"])


# ---------------------------------------------------------------- Predict
# Plain-English labels (no underscores) and short help text for every field
FRIENDLY = {
    "Age": "Age (years)",
    "Occupation": "Occupation",
    "Annual_Income": "Annual income ($)",
    "Monthly_Inhand_Salary": "Monthly take-home salary ($)",
    "Monthly_Balance": "Money left at end of month ($)",
    "Amount_invested_monthly": "Amount invested per month ($)",
    "Credit_Mix": "Credit mix",
    "Outstanding_Debt": "Outstanding debt ($)",
    "Interest_Rate": "Interest rate (%)",
    "Credit_Utilization_Ratio": "Credit utilization (%)",
    "Credit_History_Age": "Credit history length (months)",
    "Total_EMI_per_month": "Monthly loan payments ($)",
    "Num_Bank_Accounts": "Number of bank accounts",
    "Num_Credit_Card": "Number of credit cards",
    "Num_of_Loan": "Number of loans",
    "Num_Credit_Inquiries": "Number of credit inquiries",
    "Delay_from_due_date": "Average days late on payments",
    "Num_of_Delayed_Payment": "Number of late payments",
    "Changed_Credit_Limit": "Change in credit limit (%)",
    "Payment_of_Min_Amount": "Pays only the minimum amount?",
    "Payment_Behaviour": "Spending and payment habits",
}
HELP = {
    "Monthly_Balance": "Money left in the account after the month's spending.",
    "Credit_Mix": "How good the customer's mix of credit types is (cards, loans, etc.).",
    "Outstanding_Debt": "Total debt the customer still owes. Enter 0 if none.",
    "Credit_Utilization_Ratio": "Share of the available credit the customer is using.",
    "Total_EMI_per_month": "Total monthly loan installments (EMI).",
    "Num_Credit_Inquiries": "How many times a lender has checked the customer's credit.",
    "Delay_from_due_date": "Average number of days payments are made after the due date. Negative means early.",
    "Num_of_Delayed_Payment": "How many payments were made late.",
    "Changed_Credit_Limit": "Percent change in the credit limit. Negative means it was lowered.",
    "Payment_of_Min_Amount": "Whether the customer usually pays only the minimum amount due.",
    "Payment_Behaviour": "How much the customer spends and how large their payments are.",
}
# Fields that can legitimately be 0 (the data's smallest value isn't a real floor)
ZERO_OK = {"Annual_Income", "Monthly_Inhand_Salary", "Outstanding_Debt", "Interest_Rate",
           "Credit_Utilization_Ratio", "Credit_History_Age", "Total_EMI_per_month",
           "Amount_invested_monthly"}


def pretty(text):
    return str(text).replace("_", " ")


def option_label(col, opt):
    """Readable text for dropdown choices."""
    if col == "Payment_of_Min_Amount":
        return {"NM": "Not mentioned"}.get(opt, opt)
    if col == "Payment_Behaviour":
        parts = opt.split("_")  # e.g. High_spent_Small_value_payments
        if len(parts) == 5:
            return f"{parts[0]} spending, {parts[2].lower()} payments"
    return pretty(opt)


def number_input(col):
    m = meta["num"][col]
    lo, hi = m["min"], m["max"]
    if col in ZERO_OK:
        lo = 0.0
    if col == "Monthly_Balance":
        lo = -1000.0           # balance can be negative
    if col == "Credit_Utilization_Ratio":
        hi = 100.0
    label, help_ = FRIENDLY[col], HELP.get(col)
    if m["is_int"]:
        return st.number_input(label, int(lo), int(hi), int(round(m["median"])), step=1, help=help_)
    return st.number_input(label, float(lo), float(hi), float(round(m["median"], 2)),
                           step=1.0, help=help_)


def select(col):
    opts = meta["cat"][col]["options"]
    return st.selectbox(FRIENDLY[col], opts, index=opts.index(meta["cat"][col]["default"]),
                        format_func=lambda o: option_label(col, o), help=HELP.get(col))


with tab_predict:
    st.subheader("Enter a customer's details")
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        row = {}
        with c1:
            st.markdown("**About the customer**")
            row["Age"] = number_input("Age")
            row["Occupation"] = select("Occupation")
            row["Annual_Income"] = number_input("Annual_Income")
            row["Monthly_Inhand_Salary"] = number_input("Monthly_Inhand_Salary")
            row["Monthly_Balance"] = number_input("Monthly_Balance")
            row["Amount_invested_monthly"] = number_input("Amount_invested_monthly")
        with c2:
            st.markdown("**Credit and debt**")
            row["Credit_Mix"] = select("Credit_Mix")
            row["Outstanding_Debt"] = number_input("Outstanding_Debt")
            row["Interest_Rate"] = number_input("Interest_Rate")
            row["Credit_Utilization_Ratio"] = number_input("Credit_Utilization_Ratio")
            row["Credit_History_Age"] = number_input("Credit_History_Age")
            row["Total_EMI_per_month"] = number_input("Total_EMI_per_month")
        with c3:
            st.markdown("**Accounts and payment habits**")
            row["Num_Bank_Accounts"] = number_input("Num_Bank_Accounts")
            row["Num_Credit_Card"] = number_input("Num_Credit_Card")
            row["Num_of_Loan"] = number_input("Num_of_Loan")
            row["Num_Credit_Inquiries"] = number_input("Num_Credit_Inquiries")
            row["Delay_from_due_date"] = number_input("Delay_from_due_date")
            row["Num_of_Delayed_Payment"] = number_input("Num_of_Delayed_Payment")
            row["Changed_Credit_Limit"] = number_input("Changed_Credit_Limit")
            row["Payment_of_Min_Amount"] = select("Payment_of_Min_Amount")
            row["Payment_Behaviour"] = select("Payment_Behaviour")
        submitted = st.form_submit_button("Predict credit score", type="primary")

    if submitted:
        X = pd.DataFrame([row])[NUM_COLS + CAT_COLS]
        proba = model.predict_proba(X)[0]
        label = LABELS[int(proba.argmax())]
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            st.markdown("#### Predicted credit score")
            st.markdown(f"## :{COLORS[label]}[{label}]")
            st.caption(f"Confidence: {proba.max():.0%}")
        with right:
            st.markdown("#### Probability for each class")
            st.bar_chart(pd.Series(proba, index=LABELS, name="Probability"))
        if label == "Poor":
            st.warning("High-risk customer: consider closer manual review before approving a loan.")
        st.caption("Educational demo only. Not financial advice or a real credit decision.")

# ------------------------------------------------------------ Comparison
with tab_compare:
    st.subheader("Logistic Regression vs XGBoost")
    st.caption("From our notebook, on the same 20,000-row validation set.")
    st.dataframe(
        COMPARISON.style.format({
            "Accuracy": "{:.1%}", "Poor Precision": "{:.1%}", "Poor Recall": "{:.1%}",
            "Poor F1": "{:.1%}", "Poor -> Good Error Rate": "{:.1%}"}),
        hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("**Accuracy and Poor recall (higher is better)**")
        st.bar_chart(COMPARISON.set_index("Model")[["Accuracy", "Poor Recall"]])
    with b:
        st.markdown("**Poor misclassified as Good (lower is better)**")
        st.bar_chart(COMPARISON.set_index("Model")[["Poor -> Good Error Rate"]])
    st.info("XGBoost wins on every metric. Our main concern is Poor customers predicted as Good, "
            "which fell from 537 to 337 errors.")

# ----------------------------------------------------- Feature importance
with tab_features:
    st.subheader("What drives the predictions?")
    names = model.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    grouped = {}
    for n, v in imp.items():
        kind, rest = n.split("__", 1)
        base = next((c for c in CAT_COLS if rest.startswith(c)), rest) if kind == "cat" else rest
        grouped[base] = grouped.get(base, 0) + v
    grouped = {k.replace("_", " "): v for k, v in grouped.items()}
    top = pd.Series(grouped).sort_values(ascending=False).head(10)
    st.bar_chart(top.sort_values())
    st.caption("XGBoost feature importance. One-hot columns (e.g. Credit Mix Good / Standard / Bad) "
               "are combined into one feature. Importance shows how much a feature matters, "
               "not which direction it pushes the score.")

# ----------------------------------------------------------------- About
with tab_about:
    st.subheader("About this project")
    st.markdown("""
**Goal:** classify a customer's credit score bracket to reduce manual credit assessment
effort and support data-driven loan decisions.

**Problem type:** supervised multiclass classification (Poor / Standard / Good).

**Pipeline**
1. Clean invalid symbols and impossible values
2. Fill missing values from the same customer's other months
3. One-hot encode categorical features
4. Train XGBoost (300 trees, depth 6, learning rate 0.05)

**Our main concern:** Poor customers wrongly predicted as Good.
""")
    v = meta["validation"]
    st.markdown(
        f"**This app's model, tested on customers it never saw:** accuracy {v['accuracy']:.1%}, "
        f"Poor recall {v['poor_recall']:.1%}, Poor to Good error rate {v['poor_to_good_rate']:.1%}.")
    st.caption("The notebook numbers on the comparison tab come from a random row split, so the same "
               "customer's months can appear in both training and validation. Splitting by customer, "
               "as done here, gives a slightly lower and more realistic score.")

    st.markdown("#### Credits")
    st.markdown("""
- **Team Employed Gals:** Radha Bhaskarwar, Ava Fox, Jasmin Porto, Sophia Miga, Madeleine Mathews, Alexandra Zannerio
- **Streamlit app:** Jasmin Porto
- **Course:** CIS 412, Arizona State University
- **Data:** [Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) dataset (`train.csv` / `test.csv`) by [Rohan Paris](https://www.kaggle.com/parisrohan) on Kaggle
- **Built with:** [Streamlit](https://streamlit.io), [XGBoost](https://xgboost.readthedocs.io), [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org)
""")

st.divider()
st.caption("Team Employed Gals · Streamlit app by Jasmin Porto · "
           "Data: Credit Score Classification by Rohan Paris (Kaggle) · "
           "See the About tab for the full credits.")
