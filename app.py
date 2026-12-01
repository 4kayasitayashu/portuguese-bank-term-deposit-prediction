import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Portuguese Bank Term Deposit Predictor", layout="wide"
)

CSV_CANDIDATES = [
    "Data/bank-additional/bank-additional-full.csv",
    "bank-additional-full.csv",
]
MODEL_PATH = "model.pkl"


def find_csv():
  for path in CSV_CANDIDATES:
    if os.path.exists(path):
      return path
  return None


@st.cache_resource
def load_or_train_model():
  if os.path.exists(MODEL_PATH):
    return joblib.load(MODEL_PATH)

  csv_path = find_csv()
  if csv_path is None:
    st.error(
        "Dataset `bank-additional-full.csv` not found. Place it in the project"
        " folder or `Data/bank-additional/`."
    )
    st.stop()

  df = pd.read_csv(csv_path, sep=";").drop_duplicates()
  X = df.drop(columns=["y", "duration"])
  y = df["y"].map({"yes": 1, "no": 0})

  X_train, _, y_train, _ = train_test_split(
      X, y, test_size=0.20, random_state=42, stratify=y
  )

  num_cols = X_train.select_dtypes(
      include=["int64", "float64"]
  ).columns.tolist()
  cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

  preprocessor = ColumnTransformer([
      ("num", StandardScaler(), num_cols),
      ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
  ])

  pipeline = Pipeline([
      ("preprocessor", preprocessor),
      (
          "classifier",
          LogisticRegression(
              class_weight="balanced", max_iter=1000, random_state=42
          ),
      ),
  ])

  pipeline.fit(X_train, y_train)
  joblib.dump(pipeline, MODEL_PATH)
  return pipeline


st.title("Portuguese Bank Term Deposit Subscription Predictor")
st.caption(
    "Predicts term deposit subscription likelihood without post-call"
    " `duration` leakage."
)

pipeline = load_or_train_model()

csv_path = find_csv()
df_ref = pd.read_csv(csv_path, sep=";").drop_duplicates() if csv_path else None

st.subheader("Enter Customer & Campaign Details")

col1, col2, col3 = st.columns(3)

with col1:
  age = st.number_input("Age", min_value=17, max_value=100, value=35)
  job = st.selectbox(
      "Job",
      sorted(df_ref["job"].unique())
      if df_ref is not None
      else [
          "admin.",
          "technician",
          "blue-collar",
          "management",
          "retired",
          "student",
      ],
  )
  marital = st.selectbox(
      "Marital Status",
      sorted(df_ref["marital"].unique())
      if df_ref is not None
      else ["married", "single", "divorced", "unknown"],
  )
  education = st.selectbox(
      "Education",
      sorted(df_ref["education"].unique())
      if df_ref is not None
      else [
          "university.degree",
          "high.school",
          "basic.9y",
          "professional.course",
      ],
  )
  default = st.selectbox("Has Credit in Default?", ["no", "unknown", "yes"])
  housing = st.selectbox("Has Housing Loan?", ["yes", "no", "unknown"])
  loan = st.selectbox("Has Personal Loan?", ["no", "yes", "unknown"])

with col2:
  contact = st.selectbox("Contact Communication Type", ["cellular", "telephone"])
  month = st.selectbox(
      "Last Contact Month",
      [
          "jan",
          "feb",
          "mar",
          "apr",
          "may",
          "jun",
          "jul",
          "aug",
          "sep",
          "oct",
          "nov",
          "dec",
      ],
      index=4,
  )
  day_of_week = st.selectbox(
      "Last Contact Day of Week", ["mon", "tue", "wed", "thu", "fri"]
  )
  campaign = st.number_input(
      "Number of Contacts in This Campaign", min_value=1, max_value=60, value=2
  )
  pdays = st.number_input(
      "Days Since Last Contact (999 = not previously contacted)",
      min_value=0,
      max_value=999,
      value=999,
  )
  previous = st.number_input(
      "Number of Contacts Before This Campaign",
      min_value=0,
      max_value=20,
      value=0,
  )
  poutcome = st.selectbox(
      "Previous Campaign Outcome", ["nonexistent", "failure", "success"]
  )

with col3:
  emp_var_rate = st.number_input(
      "Employment Variation Rate (emp.var.rate)", value=1.1, step=0.1
  )
  cons_price_idx = st.number_input(
      "Consumer Price Index (cons.price.idx)", value=93.994, step=0.001
  )
  cons_conf_idx = st.number_input(
      "Consumer Confidence Index (cons.conf.idx)", value=-36.4, step=0.1
  )
  euribor3m = st.number_input(
      "Euribor 3 Month Rate (euribor3m)", value=4.857, step=0.001
  )
  nr_employed = st.number_input(
      "Number of Employees (nr.employed)", value=5191.0, step=1.0
  )

if st.button("Predict Subscription", type="primary"):
  input_df = pd.DataFrame([{
      "age": age,
      "job": job,
      "marital": marital,
      "education": education,
      "default": default,
      "housing": housing,
      "loan": loan,
      "contact": contact,
      "month": month,
      "day_of_week": day_of_week,
      "campaign": campaign,
      "pdays": pdays,
      "previous": previous,
      "poutcome": poutcome,
      "emp.var.rate": emp_var_rate,
      "cons.price.idx": cons_price_idx,
      "cons.conf.idx": cons_conf_idx,
      "euribor3m": euribor3m,
      "nr.employed": nr_employed,
  }])

  pred = pipeline.predict(input_df)[0]
  prob = pipeline.predict_proba(input_df)[0][1]

  st.divider()
  if pred == 1:
    st.success(
        f"**Likely to Subscribe (Yes)** — Estimated Probability: **{prob:.2%}**"
    )
  else:
    st.warning(
        f"**Unlikely to Subscribe (No)** — Estimated Probability: **{prob:.2%}**"
    )