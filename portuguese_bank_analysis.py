# %% [markdown]
# # Portuguese Bank Marketing Prediction
# ## 1. Loading the Dataset

# %%
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv(
    "Data/bank-additional/bank-additional-full.csv",
    sep=";"
)

# Display first five records
print(df.head())

# %% 
# Check dataset dimensions

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])


# %% [markdown]
# ## 2. Initial Data Exploration

# %%
# Check dataset information
df.info()

# %%
# Check missing values in each column
print(df.isnull().sum())

# %%
# Check duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# %%
# Check target distribution
print(df["y"].value_counts())

# %%
# Check target distribution in percentages
print(df["y"].value_counts(normalize=True) * 100)


# %% [markdown]
# ## 3. Data Cleaning

# %%
# Remove duplicate records
df = df.drop_duplicates()

print("Dataset shape after removing duplicates:", df.shape)

# %%
# Check unknown values in categorical columns
categorical_columns = df.select_dtypes(include="object").columns

for col in categorical_columns:
    unknown_count = (df[col] == "unknown").sum()
    if unknown_count > 0:
        print(f"{col}: {unknown_count} unknown values")

# %%
# Check the special value in pdays
print("pdays = 999:", (df["pdays"] == 999).sum())


# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)

# %%
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# %%
# Chart 1: Target variable distribution

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y")

plt.title("Distribution of Term Deposit Subscriptions")
plt.xlabel("Subscription")
plt.ylabel("Number of Customers")
plt.show()

# %%
# Chart 2: Customer age distribution

plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)

plt.title("Distribution of Customer Age")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()

# %%
# Chart 3: Subscription by job

plt.figure(figsize=(12, 6))
sns.countplot(data=df, x="job", hue="y")

plt.title("Term Deposit Subscription by Job")
plt.xlabel("Job")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)
plt.legend(title="Subscribed")
plt.tight_layout()
plt.show()

# %%
# Chart 4: Subscription by marital status

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="marital", hue="y")

plt.title("Term Deposit Subscription by Marital Status")
plt.xlabel("Marital Status")
plt.ylabel("Number of Customers")
plt.show()


# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)


# %%
# Chart 1: Subscription distribution

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y")

plt.title("Term Deposit Subscription Distribution")
plt.xlabel("Subscription")
plt.ylabel("Number of Customers")
plt.show()

# %%
# Chart 2: Age distribution

plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()

# %%
# Chart 3: Subscription by job

plt.figure(figsize=(12, 6))
sns.countplot(data=df, x="job", hue="y")

plt.title("Subscription by Job")
plt.xlabel("Job")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %%
# Chart 4: Subscription by marital status

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="marital", hue="y")

plt.title("Subscription by Marital Status")
plt.xlabel("Marital Status")
plt.ylabel("Number of Customers")
plt.show()

# %% [markdown]
# ## 5. Subscription Rate Analysis

# %%
# Calculate subscription rate by job
job_subscription = (
    df.groupby("job")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print(job_subscription)

# %%
# Visualize subscription rate by job
plt.figure(figsize=(12, 6))

sns.barplot(
    x=job_subscription.index,
    y=job_subscription.values
)

plt.title("Subscription Rate by Job")
plt.xlabel("Job")
plt.ylabel("Subscription Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
# %%

# %% [markdown]
# ## 6. Detailed Exploratory Data Analysis
# ### Subscription patterns across customer and campaign characteristics

# %%
# Subscription rate by education
education_subscription = (
    df.groupby("education")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print("Subscription Rate by Education:")
print(education_subscription)

plt.figure(figsize=(10, 5))
sns.barplot(x=education_subscription.index, y=education_subscription.values)
plt.title("Subscription Rate by Education")
plt.xlabel("Education")
plt.ylabel("Subscription Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# %%
# Subscription rate by marital status
marital_subscription = (
    df.groupby("marital")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print("Subscription Rate by Marital Status:")
print(marital_subscription)

plt.figure(figsize=(8, 5))
sns.barplot(x=marital_subscription.index, y=marital_subscription.values)
plt.title("Subscription Rate by Marital Status")
plt.xlabel("Marital Status")
plt.ylabel("Subscription Rate (%)")
plt.show()

# %%
# Subscription rate by contact method
contact_subscription = (
    df.groupby("contact")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print("Subscription Rate by Contact Method:")
print(contact_subscription)

plt.figure(figsize=(8, 5))
sns.barplot(x=contact_subscription.index, y=contact_subscription.values)
plt.title("Subscription Rate by Contact Method")
plt.xlabel("Contact Method")
plt.ylabel("Subscription Rate (%)")
plt.show()

# %%
# Subscription rate by previous campaign outcome
poutcome_subscription = (
    df.groupby("poutcome")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print("Subscription Rate by Previous Campaign Outcome:")
print(poutcome_subscription)

plt.figure(figsize=(8, 5))
sns.barplot(x=poutcome_subscription.index, y=poutcome_subscription.values)
plt.title("Subscription Rate by Previous Campaign Outcome")
plt.xlabel("Previous Campaign Outcome")
plt.ylabel("Subscription Rate (%)")
plt.show()

# %%
# Subscription rate by number of contacts during current campaign
campaign_subscription = (
    df.groupby("campaign")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
)

print("Subscription Rate by Number of Contacts:")
print(campaign_subscription.head(15))

plt.figure(figsize=(10, 5))
sns.barplot(x=campaign_subscription.head(15).index,
            y=campaign_subscription.head(15).values)
plt.title("Subscription Rate by Number of Contacts")
plt.xlabel("Number of Contacts")
plt.ylabel("Subscription Rate (%)")
plt.show()

# %%
# Subscription rate by month
month_subscription = (
    df.groupby("month")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
)

print("Subscription Rate by Month:")
print(month_subscription)

plt.figure(figsize=(10, 5))
sns.barplot(x=month_subscription.index, y=month_subscription.values)
plt.title("Subscription Rate by Month")
plt.xlabel("Month")
plt.ylabel("Subscription Rate (%)")
plt.show()

# %%
# Overall subscription rate for reference
overall_subscription_rate = (df["y"] == "yes").mean() * 100

print("Overall Subscription Rate:", round(overall_subscription_rate, 2), "%")



# %% [markdown]
# ## 7. Overall EDA Findings and Business Insights
#
# ### Key Findings
#
# 1. The overall subscription rate is approximately 11.27%.
# 2. Student and retired customers show relatively high subscription rates.
# 3. University degree holders show a higher subscription rate than most
#    other education groups.
# 4. Single customers show a higher subscription rate than married and
#    divorced customers.
# 5. Cellular contact has a higher subscription rate than telephone contact.
# 6. Customers with a successful previous campaign outcome have a
#    particularly high subscription rate.
# 7. Subscription rates generally decline as the number of campaign
#    contacts increases.
# 8. Subscription rates vary substantially across campaign months.
#
# ### Business Recommendations
#
# - Consider prioritizing customer segments with historically higher
#   subscription rates.
# - Evaluate cellular contact as a preferred communication channel.
# - Consider previous successful campaign outcomes when planning
#   future customer targeting.
# - Avoid excessive repeated calls and evaluate the effectiveness
#   of follow-up campaigns.
# - Investigate campaign timing to identify potentially effective
#   marketing periods.
#
# Note: These findings describe historical associations and do not
# establish causal relationships. Sample sizes and business costs
# should also be considered before implementing recommendations.



# %% [markdown]
# ## 8. Customer Group Size and Subscription Counts

# %%
# Education group sizes and subscription counts
education_summary = df.groupby("education")["y"].agg(
    total_customers="count",
    subscribed=lambda x: (x == "yes").sum()
)

education_summary["subscription_rate"] = (
    education_summary["subscribed"] /
    education_summary["total_customers"] * 100
)

print("Education Group Summary:")
print(education_summary.sort_values(
    by="subscription_rate", ascending=False
))

# %%
# Job group sizes and subscription counts
job_summary = df.groupby("job")["y"].agg(
    total_customers="count",
    subscribed=lambda x: (x == "yes").sum()
)

job_summary["subscription_rate"] = (
    job_summary["subscribed"] /
    job_summary["total_customers"] * 100
)

print("Job Group Summary:")
print(job_summary.sort_values(
    by="subscription_rate", ascending=False
))

# %%
# Monthly customer counts and subscription counts
month_summary = df.groupby("month")["y"].agg(
    total_customers="count",
    subscribed=lambda x: (x == "yes").sum()
)

month_summary["subscription_rate"] = (
    month_summary["subscribed"] /
    month_summary["total_customers"] * 100
)

print("Monthly Campaign Summary:")
print(month_summary.sort_values(
    by="subscription_rate", ascending=False
))







# %% [markdown]
# ## 9. Final EDA Conclusions
#
# 1. The dataset contains 41,176 records after removing duplicates.
# 2. The overall term deposit subscription rate is approximately 11.27%.
# 3. Student and retired customers show relatively high subscription rates.
# 4. University degree holders have a 13.72% subscription rate
#    across a substantial customer group.
# 5. Cellular contact has a higher subscription rate than telephone contact.
# 6. Previous successful campaign outcomes are strongly associated
#    with future subscription.
# 7. Subscription rates generally decrease as repeated campaign
#    contacts increase.
# 8. March, September, October and December show higher subscription
#    rates, although their sample sizes differ.
#
# ### Important Limitations
#
# - Some customer categories have small sample sizes.
# - Historical associations do not establish causation.
# - The target variable is imbalanced.
# - Unknown category values require careful preprocessing.
# - Call duration must be excluded from the realistic predictive model
#   because it is only known after a call.


# %% [markdown]
# ## 10. Preparing Data for Machine Learning
#
# We will predict whether a customer subscribes to a term deposit.
# The target variable is y.
#
# We exclude duration because it is only known after the call.
# Using it would cause data leakage.

# %%
# Create a copy of the cleaned dataset
model_df = df.copy()

# Convert the target variable into numbers:
# yes = 1, no = 0
model_df["y"] = model_df["y"].map({"yes": 1, "no": 0})

# Separate target and input features
X = model_df.drop(columns=["y", "duration"])
y = model_df["y"]

# Display the results
print("Input features shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget distribution in percentage:")
print((y.value_counts(normalize=True) * 100).round(2))

print("\nFeatures excluded from the model:")
print(["y (target variable)", "duration (data leakage)"])







# %% [markdown]
# ## 11. Splitting Data into Training and Testing Sets
#
# We divide the dataset into:
# 80% training data
# 20% testing data
#
# Stratification maintains the target class proportions
# in both datasets.

# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset dimensions
print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

# Check target distribution
print("\nTraining Target Distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting Target Distribution:")
print(y_test.value_counts(normalize=True) * 100)



# %% [markdown]
# ## 12. Identifying Numerical and Categorical Features
#
# Numerical features contain numeric values.
# Categorical features contain labels or categories.
#
# We will preprocess these two types separately.

# %%
# Identify numerical columns
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical columns
categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("Numerical Features:")
print(numeric_features)

print("\nTotal Numerical Features:", len(numeric_features))

print("\nCategorical Features:")
print(categorical_features)

print("\nTotal Categorical Features:", len(categorical_features))

print("\nTotal Features Identified:",
      len(numeric_features) + len(categorical_features))






# %% [markdown]
# ## 13. Data Preprocessing
#
# Numerical features are scaled using StandardScaler.
# Categorical features are converted into numerical values
# using OneHotEncoder.
#
# ColumnTransformer applies the correct preprocessing
# to each type of feature.

# %%
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Numerical preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Combine numerical and categorical preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using the same fitted preprocessor
X_test_processed = preprocessor.transform(X_test)

# Display processed data dimensions
print("Original Training Shape:", X_train.shape)
print("Processed Training Shape:", X_train_processed.shape)

print("\nOriginal Testing Shape:", X_test.shape)
print("Processed Testing Shape:", X_test_processed.shape)

print("\nPreprocessing completed successfully!")





# %% [markdown]
# ## 14. Training Machine Learning Models
#
# We train and compare multiple classification algorithms.
# Class weighting is used where supported to address
# the imbalance between subscribers and non-subscribers.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Define models
models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    )
}

# Store model evaluation results
results = []

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train_processed, y_train)

    # Predict customer subscription
    y_pred = model.predict(X_test_processed)

    # Calculate prediction probabilities
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_processed)[:, 1]
    else:
        y_prob = None

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    roc_auc = (
        roc_auc_score(y_test, y_prob)
        if y_prob is not None else np.nan
    )

    pr_auc = (
        average_precision_score(y_test, y_prob)
        if y_prob is not None else np.nan
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "PR AUC": pr_auc
    })

    print(f"{name} completed.")

# Display model comparison
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON RESULTS:")
print(results_df.round(4).to_string(index=False))



# %% [markdown]
# ## 15. Confusion Matrix - Logistic Regression
#
# We evaluate the Logistic Regression model in detail.
# The confusion matrix shows correct and incorrect predictions.

# %%
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Get the trained Logistic Regression model
logistic_model = models["Logistic Regression"]

# Generate predictions
y_pred_logistic = logistic_model.predict(X_test_processed)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred_logistic)

print("Confusion Matrix:")
print(cm)

# Display classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred_logistic,
        target_names=["No Subscription", "Subscription"]
    )
)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted No", "Predicted Yes"],
    yticklabels=["Actual No", "Actual Yes"]
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 16. Confusion Matrix Interpretation
#
# The confusion matrix helps us understand how well the Logistic Regression
# model identifies customers who subscribe to a term deposit.
#
# The model correctly identified 599 customers who subscribed.
# However, it missed 329 actual subscribers.
#
# It also predicted that 1,069 customers would subscribe when they
# actually did not.
#
# The recall for the subscription class is 64.55%, which means the model
# successfully identifies approximately 65% of actual subscribers.
#
# The precision is 35.91%, which means approximately 36% of customers
# predicted as subscribers actually subscribed.
#
# ### Business Interpretation
#
# The model can help the bank identify potential customers for marketing
# campaigns. However, some customers predicted as likely subscribers
# will not subscribe.
#
# The bank should consider the cost of contacting customers, the cost
# of missed opportunities, and available marketing resources when
# deciding how to use these predictions.
#
# The model should support marketing decisions rather than replace
# human judgment.



# %% [markdown]
# ## 18. Logistic Regression Feature Importance
#
# Logistic Regression coefficients help us understand which features
# are associated with a higher or lower predicted probability of
# term deposit subscription.
#
# Positive coefficients indicate a higher predicted likelihood.
# Negative coefficients indicate a lower predicted likelihood.
#
# These relationships do not necessarily represent causal effects.

# %%
# Get the trained Logistic Regression model
logistic_model = models["Logistic Regression"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Extract model coefficients
coefficients = logistic_model.coef_[0]

# Create a DataFrame of feature names and coefficients
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# Sort features by coefficient
feature_importance["Absolute Coefficient"] = (
    feature_importance["Coefficient"].abs()
)

feature_importance = feature_importance.sort_values(
    by="Absolute Coefficient",
    ascending=False
)

# Display the top 15 influential features
print("Top 15 Features by Absolute Logistic Regression Coefficient:")
print(feature_importance.head(15))

# Plot the top 15 features
top_features = feature_importance.head(15).sort_values(
    by="Coefficient"
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x="Coefficient",
    y="Feature",
    hue="Coefficient",
    palette="coolwarm",
    legend=False
)

plt.title("Top 15 Features Influencing Logistic Regression Predictions")
plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
# %%
