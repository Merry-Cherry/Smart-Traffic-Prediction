import pandas as pd
from pathlib import Path

# Chemins des fichiers
input_file = Path("data/raw/Metro_Interstate_Traffic_Volume.csv.gz")
output_file = Path("data/processed/traffic_cleaned.csv")

# Charger les donnees originales
df = pd.read_csv(input_file)

print("Dimensions initiales :", df.shape)

# 1. Remplacer les valeurs manquantes de holiday
df["holiday"] = df["holiday"].fillna("None")

# 2. Convertir date_time en format datetime
df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")

# 3. Supprimer les lignes dupliquees
df = df.drop_duplicates()

# 4. Traiter les temperatures egales a zero
df["temp"] = df["temp"].replace(0, float("nan"))
df["temp"] = df["temp"].fillna(df["temp"].median())

# 5. Creer le dossier de sortie si necessaire
output_file.parent.mkdir(parents=True, exist_ok=True)

# 6. Enregistrer les donnees nettoyees
df.to_csv(output_file, index=False)

print("Dimensions finales :", df.shape)
print("Valeurs manquantes restantes :")
print(df.isnull().sum())
print("Fichier nettoye enregistre :", output_file)
