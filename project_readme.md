# Portuguese Bank Term Deposit Prediction

An end-to-end Exploratory Data Analysis (EDA), Machine Learning modeling, and interactive web application project to predict whether a bank client will subscribe to a term deposit (`y`), built on the Portuguese Bank Marketing dataset (`bank-additional-full.csv`).

---

## Project Overview

Direct marketing campaigns (phone calls) are widely used by banking institutions to promote term deposits. However, repeated calls to unlikely prospects waste marketing budget and create customer fatigue.

This project analyzes historical campaign records (`41,188` raw rows; `41,176` deduplicated rows) and builds leakage-free classification models to predict customer subscription propensity **before** a call is placed.

### Key Methodological Highlights
* **Zero Data Leakage:** The `duration` column (call duration in seconds) is strictly excluded from model training because it is only known *after* a call finishes.
* **Class Imbalance Handling:** Only **11.27%** of customers subscribed (`yes`). Models use `class_weight="balanced"` and stratified train/test splitting (`80/20`) to prioritize recall on potential subscribers.
* **End-to-End Pipeline:** Combines `StandardScaler` for numerical attributes and `OneHotEncoder(handle_unknown="ignore")` for categorical attributes inside a single `scikit-learn` `Pipeline` saved as `model.pkl`.

---

## Repository Structure

```text
portuguese-bank-term-deposit-prediction/
├── Data/
│   └── bank-additional/
│       └── bank-additional-full.csv   # Dataset (semicolon-separated)
├── portuguese_bank_analysis.ipynb     # Full EDA, model comparison & model.pkl export
├── app.py                             # Interactive Streamlit prediction & analytics web app
├── model.pkl                          # Trained preprocessing + Logistic Regression pipeline
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation & working process
```

*(Note: Both `app.py` and `portuguese_bank_analysis.ipynb` automatically check `Data/bank-additional/bank-additional-full.csv` as well as the root directory `bank-additional-full.csv`.)*

---

## Working Process (Step-by-Step)

### Step 1: Data Loading & Cleaning
* Loaded `41,188` records across `21` columns (`20` features + target `y`).
* Verified zero `NaN` values and removed `12` exact duplicate rows (`41,176` remaining).
* Audited `"unknown"` categorical placeholders and `pdays = 999` (indicating clients never previously contacted).

### Step 2: Exploratory Data Analysis (EDA)
* **Demographics:** Students and retired individuals showed noticeably higher subscription rates compared to blue-collar or service roles. Single customers and university degree holders also converted at above-average rates.
* **Campaign Channels & Timing:** Cellular outreach outperformed traditional telephone contact. Campaigns run in March, September, October, and December achieved higher conversion rates.
* **Contact Fatigue & History:** Conversion rates declined steadily as the number of contacts during the current campaign (`campaign`) increased, whereas a successful outcome in a previous campaign (`poutcome = success`) strongly boosted subscription likelihood.

### Step 3: Feature Engineering & Preprocessing
* Mapped target `y` (`yes` $\rightarrow$ `1`, `no` $\rightarrow$ `0`) and dropped `duration` to prevent data leakage.
* Split data into **80% training (`32,940` rows)** and **20% testing (`8,236` rows)** with `stratify=y`.
* Built a `ColumnTransformer` applying:
  * `StandardScaler()` to 10 numerical/macroeconomic features (`age`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`).
  * `OneHotEncoder(handle_unknown="ignore")` to 10 categorical features (`job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`).

### Step 4: Model Training & Evaluation
Compared five classifiers on the test set:
1. **Baseline (`DummyClassifier`)** — Most-frequent class benchmark.
2. **Logistic Regression (`class_weight="balanced"`)** — Selected for deployment due to strong subscriber recall (~64.55%), solid ROC-AUC, and transparent coefficient interpretability.
3. **Decision Tree (`class_weight="balanced"`)**
4. **Random Forest (`n_estimators=200`, `class_weight="balanced"`)**
5. **K-Nearest Neighbors (`n_neighbors=5`)**

### Step 5: Model Serialization (`model.pkl`) & Deployment (`app.py`)
* Bundled the fitted `preprocessor` and `LogisticRegression` classifier into a single `scikit-learn` `Pipeline` and exported it via `joblib` to `model.pkl`.
* Built `app.py` with Streamlit so users can input customer/campaign details, view real-time subscription probability, explore top model drivers, and inspect dataset insights.

---

## How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/4kayasitayashu/portuguese-bank-term-deposit-prediction.git
cd portuguese-bank-term-deposit-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate `model.pkl` (Optional — Auto-generated by `app.py` if missing)
Run all cells in `portuguese_bank_analysis.ipynb` to reproduce the EDA charts, evaluation metrics, and save `model.pkl` to the root directory.

### 4. Launch the Web Application
```bash
streamlit run app.py
```
If `model.pkl` is not yet in the folder when you start `app.py`, the app will automatically train the pipeline on `bank-additional-full.csv`, save `model.pkl`, and launch the prediction dashboard.

---

## How to Push to GitHub

Run the following commands inside your local project folder:

```bash
git init
git add .
git commit -m "Add notebook, README, Streamlit app, and model serialization"
git branch -M main
git remote add origin https://github.com/4kayasitayashu/portuguese-bank-term-deposit-prediction.git
git push -u origin main
```