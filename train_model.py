import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. CSV path check (supports both root folder and Data/bank-additional/ subfolder)
csv_paths = [
    "Data/bank-additional/bank-additional-full.csv",
    "bank-additional-full.csv",
]
csv_path = next((p for p in csv_paths if os.path.exists(p)), None)
if csv_path is None:
  raise FileNotFoundError(
      "bank-additional-full.csv not found in project folder or"
      " Data/bank-additional/"
  )

df = pd.read_csv(csv_path, sep=";").drop_duplicates()

# 2. Target & leakage removal ('duration' excluded)
X = df.drop(columns=["y", "duration"])
y = df["y"].map({"yes": 1, "no": 0})

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Preprocessing + Logistic Regression pipeline
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()
categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            ),
        ),
    ]
)

model_pipeline.fit(X_train, y_train)

# 5. Save pipeline as model.pkl
joblib.dump(model_pipeline, "model.pkl")
print("Success! model.pkl has been saved.")
```[cite: 1]

#### Option B: Apne existing notebook/script ke end mein ye 2 lines add karein
Agar aap `preprocessor` aur `logistic_model` pehle hi train kar chuke hain, toh end mein ye add kar dein:

```python
import joblib

joblib.dump(
    {"preprocessor": preprocessor, "model": logistic_model}, "model.pkl"
)
print("Saved model.pkl!")