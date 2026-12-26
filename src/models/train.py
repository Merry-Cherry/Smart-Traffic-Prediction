import pandas as pd
import numpy as np
import json
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Charger features.csv
df = pd.read_csv("data/processed/features.csv")

# 2. Encoder la colonne holiday (catégorielle -> numérique booléenne)
if "holiday" in df.columns:
    df["is_holiday"] = df["holiday"].notna().astype(int)
    df = df.drop(columns=["holiday"])

# 3. Séparer X et y
target = "traffic_volume"
X = df.drop(columns=[target])
y = df[target]

# 4. Vérifier qu'il n'y a plus de colonnes non numériques
non_numeric = X.select_dtypes(include=["object", "string"]).columns.tolist()
if non_numeric:
    print("Colonnes non numériques restantes:", non_numeric)
    for col in non_numeric:
        X[col] = pd.factorize(X[col])[0]

# 5. Séparation train/test (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# 6. Construire le modèle Random Forest Regressor
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# 7. Entraîner
model.fit(X_train, y_train)

# 8. Prédire
y_pred = model.predict(X_test)

# 9. Calculer les métriques
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

metrics = {
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2)
}

print("Metrics:", metrics)

# 10. Sauvegarder le modèle
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/traffic_model.pkl")

# 11. Sauvegarder les métriques
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Model saved to models/traffic_model.pkl")
print("Metrics saved to metrics.json")