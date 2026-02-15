import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from catboost import CatBoostClassifier, CatBoostRegressor
import joblib

df = pd.read_csv("synthetic_dataset_v3.csv")

features = [
    "vib_rms_x", "vib_rms_y", "vib_rms_z",
    "kurtosis", "temperature", "rpm"
]

X = df[features]
y = df["failure"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = CatBoostClassifier(
    iterations=600,
    learning_rate=0.05,
    depth=6,
    eval_metric="F1",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=100
)

clf.fit(X_train, y_train, eval_set=(X_val, y_val))
clf.save_model("catboost_failure_binary.cbm")

print("Бинарная модель обучена")

y_rul = df["RUL"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y_rul, test_size=0.2, random_state=42
)

rul_model = CatBoostRegressor(
    iterations=700,
    learning_rate=0.05,
    depth=6,
    loss_function="MAE",
    random_seed=42,
    verbose=100
)

rul_model.fit(X_train, y_train, eval_set=(X_val, y_val))
rul_model.save_model("catboost_rul_v3.cbm")

print("RUL модель обучена")

df_failures = df[df["failure"] == 1]

X_fail = df_failures[features]
y_fail = df_failures["failure_type"]

X_train, X_val, y_train, y_val = train_test_split(
    X_fail, y_fail, test_size=0.2, random_state=42, stratify=y_fail
)

failure_type_model = CatBoostClassifier(
    iterations=600,
    learning_rate=0.05,
    depth=6,
    loss_function="MultiClass",
    random_seed=42,
    verbose=100
)

failure_type_model.fit(X_train, y_train, eval_set=(X_val, y_val))
failure_type_model.save_model("catboost_failure_type.cbm")

print("Модель типа отказа обучена")

df_normal = df[df["RUL"] > 120]
X_normal = df_normal[features]

anom_model = IsolationForest(
    n_estimators=300,
    contamination=0.02,
    random_state=42
)

anom_model.fit(X_normal)
joblib.dump(anom_model, "isolation_anomaly_v3.pkl")

print("Аномальная модель обучена")