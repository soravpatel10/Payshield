import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, average_precision_score

def prepare(file):
    d = pd.read_csv(file)
    lat1, lon1 = np.radians(d["lat"]), np.radians(d["long"])
    lat2, lon2 = np.radians(d["merch_lat"]), np.radians(d["merch_long"])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    X = pd.DataFrame({
        "amount": d["amt"],
        "hour": pd.to_datetime(d["trans_date_trans_time"]).dt.hour,
        "distance": 12742 * np.arcsin(np.sqrt(a))})
    X = X.join(pd.get_dummies(d["category"], prefix="cat", dtype=int))
    return X, d["is_fraud"]

print("Reading data...")
X_train, y_train = prepare("fraudTrain.csv")
X_test, y_test = prepare("fraudTest.csv")
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print("Training...")
model = HistGradientBoostingClassifier(learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
print("Precision:", round(precision_score(y_test, pred) * 100, 1))
print("Recall:", round(recall_score(y_test, pred) * 100, 1))
print("PR-AUC:", round(average_precision_score(y_test, prob), 3))

joblib.dump((model, list(X_train.columns)), "model.joblib")
print("Model saved")