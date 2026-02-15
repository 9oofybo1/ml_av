import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier, CatBoostRegressor

from inference_logger import ModelRegistry, InferenceLogger
from explainability import CatBoostShapExplainer


binary_model = CatBoostClassifier()
binary_model.load_model("catboost_failure_binary.cbm")

rul_model = CatBoostRegressor()
rul_model.load_model("catboost_rul_v3.cbm")

failure_type_model = CatBoostClassifier()
failure_type_model.load_model("catboost_failure_type.cbm")

anom_model = joblib.load("isolation_anomaly_v3.pkl")

features = [
    "vib_rms_x", "vib_rms_y", "vib_rms_z",
    "kurtosis", "temperature", "rpm"
]

registry = ModelRegistry()

registry.register_model("failure_binary", "catboost_failure_binary.cbm", "1.0.0")
registry.register_model("rul_model", "catboost_rul_v3.cbm", "1.0.0")
registry.register_model("failure_type", "catboost_failure_type.cbm", "1.0.0")
registry.register_model("anomaly_model", "isolation_anomaly_v3.pkl", "1.0.0")

logger = InferenceLogger()

binary_explainer = CatBoostShapExplainer(binary_model)
rul_explainer = CatBoostShapExplainer(rul_model)
failure_type_explainer = CatBoostShapExplainer(failure_type_model)

life = 260
failure_type_real = np.random.choice([1, 2, 3])

print("Реальный тип отказа:", failure_type_real)
print("Запуск симуляции...\n")

critical_count = 0
warning_count = 0
normal_count = 0

for t in range(life):

    rul_real = life - t
    wear = 1 - rul_real / life
    degradation = 1 + wear ** 2

    vib_x = np.random.normal(1.0 * degradation, 0.05)
    vib_y = np.random.normal(1.0 * degradation, 0.05)
    vib_z = np.random.normal(1.0 * degradation, 0.05)
    kurt = np.random.normal(3.0 * degradation, 0.3)
    temp = np.random.normal(45 + 10 * wear, 1.5)
    rpm = np.random.normal(1500, 30)

    if rul_real < 20:
        if failure_type_real == 1:
            vib_x *= 1.5
            rpm += 80
        elif failure_type_real == 2:
            vib_z *= 1.6
            kurt *= 1.8
        elif failure_type_real == 3:
            temp += 15

    row = pd.DataFrame([{
        "vib_rms_x": vib_x,
        "vib_rms_y": vib_y,
        "vib_rms_z": vib_z,
        "kurtosis": kurt,
        "temperature": temp,
        "rpm": rpm
    }])

    failure_prob = binary_model.predict_proba(row)[0][1]
    predicted_rul = rul_model.predict(row)[0]
    anomaly_flag = anom_model.predict(row)[0] == -1

    if failure_prob > 0.5:
        predicted_failure_type = int(
            failure_type_model.predict(row)[0][0]
        )
    else:
        predicted_failure_type = 0

    rul_risk = max(0, 1 - predicted_rul / life)

    risk_score = (
        0.4 * failure_prob +
        0.3 * rul_risk +
        0.3 * int(anomaly_flag)
    )

    if risk_score > 0.7:
        risk_level = "CRITICAL"
        critical_count += 1
    elif risk_score > 0.4:
        risk_level = "WARNING"
        warning_count += 1
    else:
        risk_level = "NORMAL"
        normal_count += 1

    if risk_level != "NORMAL":

        binary_shap = binary_explainer.explain(row, top_n=10)
        rul_shap = rul_explainer.explain(row, top_n=10)

        if failure_prob > 0.5:
            failure_type_shap = failure_type_explainer.explain(row, top_n=10)
        else:
            failure_type_shap = []

    else:
        binary_shap = []
        rul_shap = []
        failure_type_shap = []

    logger.log(
        model_registry=registry,
        input_data=row.to_dict(orient="records")[0],
        predictions={
            "failure_probability": float(failure_prob),
            "predicted_rul": float(predicted_rul),
            "anomaly_flag": bool(anomaly_flag),
            "predicted_failure_type": predicted_failure_type,
            "risk_score": float(risk_score),
            "risk_level": risk_level,
            "real_rul": int(rul_real),
            "real_failure_type": int(failure_type_real),
            "binary_model_shap_top10": binary_shap,
            "rul_model_shap_top10": rul_shap,
            "failure_type_shap_top10": failure_type_shap
        }
    )

    print(
        f"t={t:3d} | "
        f"RUL_real={rul_real:3d} | "
        f"RUL_pred={int(predicted_rul):3d} | "
        f"Fail_prob={failure_prob:.2f} | "
        f"Anomaly={anomaly_flag} | "
        f"Risk={risk_score:.2f} | "
        f"{risk_level}"
    )

total = critical_count + warning_count + normal_count
