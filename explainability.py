import numpy as np
from catboost import Pool


class CatBoostShapExplainer:

    def __init__(self, model):
        self.model = model

    def explain(self, X_row, top_n=10):

        pool = Pool(X_row)

        shap_values = self.model.get_feature_importance(
            data=pool,
            type="ShapValues"
        )

        feature_names = X_row.columns.tolist()

        # =====================================================
        # Мультикласс
        # =====================================================
        if len(shap_values.shape) == 3:

            # Берём индекс класса с максимальной вероятностью
            probs = self.model.predict_proba(X_row)[0]
            class_index = int(np.argmax(probs))

            class_shap = shap_values[0][class_index][:-1]

        else:
            # регрессия или бинарная классификация
            class_shap = shap_values[0][:-1]

        contributions = []

        for name, value in zip(feature_names, class_shap):
            contributions.append({
                "feature": name,
                "shap_value": float(value),
                "impact": "increase" if value > 0 else "decrease"
            })

        contributions = sorted(
            contributions,
            key=lambda x: abs(x["shap_value"]),
            reverse=True
        )

        return contributions[:top_n]
