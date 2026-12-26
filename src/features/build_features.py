import pandas as pd
import os

# 1. Charger le dataset nettoyé
input_path = "data/processed/traffic_cleaned.csv"
df = pd.read_csv(input_path)

# 2. Extraire les features temporelles depuis date_time
df["date_time"] = pd.to_datetime(df["date_time"])
df["hour"] = df["date_time"].dt.hour
df["dayofweek"] = df["date_time"].dt.dayofweek
df["month"] = df["date_time"].dt.month
df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

# 3. Encoder les variables catégorielles (weather_main et éventuellement weather_description)
categorical_cols = ["weather_main"]
# Si weather_description existe, on peut l'ajouter, mais weather_main suffit généralement
if "weather_description" in df.columns:
    categorical_cols.append("weather_description")

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# 4. Supprimer les colonnes inutiles pour la prédiction
# date_time ne doit pas être utilisée directement comme feature numérique
drop_cols = ["date_time"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# 5. Séparer X et y
target = "traffic_volume"
X = df.drop(columns=[target])
y = df[target]

# 6. Réassembler et sauvegarder features.csv
features_df = pd.concat([X, y], axis=1)
os.makedirs("data/processed", exist_ok=True)
features_df.to_csv("data/processed/features.csv", index=False)

print("Features shape:", features_df.shape)
print("Target:", target)
print("Saved to data/processed/features.csv")