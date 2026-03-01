import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# ------------------------------
# Generate Synthetic Dataset
# ------------------------------

np.random.seed(42)
n = 10000

data = pd.DataFrame({
    "amount": np.random.uniform(10, 5000, n),
    "international": np.random.randint(0, 2, n),
    "night": np.random.randint(0, 2, n),
    "multi_txn": np.random.randint(0, 2, n),
    "device_change": np.random.randint(0, 2, n),
    "distance": np.random.uniform(0, 5000, n)
})

# Fraud rule logic
data["fraud"] = (
    (data["amount"] > 2000).astype(int) +
    data["international"] +
    data["night"] +
    data["multi_txn"] +
    data["device_change"] +
    (data["distance"] > 1000).astype(int)
)

data["fraud"] = (data["fraud"] >= 3).astype(int)

X = data.drop("fraud", axis=1)
y = data["fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, "realistic_rf_model.pkl")

print("Model trained and saved successfully!")