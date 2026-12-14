# ==============================================
# 3. PRÉPARATION DU DATASET POUR LE ML
# Répartition : 70% train, 15% validation, 15% test
# Version SANS Height / Weight (évite la fuite de cible via l'IMC) ni Age
# ==============================================

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

df = pd.read_csv("data/processed/obesity_cleaned.csv")

# 1) Suppression des doublons (sinon la même ligne peut être en train ET en test)
n_avant = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Doublons supprimés : {n_avant - len(df)}")

# 2) Suppression de Height, Weight et Age :
#    - Height/Weight : la cible est calculée à partir de l'IMC
#    - Age : retiré des features d'entrée
df = df.drop(columns=["Height", "Weight", "Age"])

print("Colonnes utilisées :")
print(df.columns.tolist())

X = df.drop("NObeyesdad", axis=1)
y = df["NObeyesdad"]

# 3) Encodage de la cible avec un ORDRE EXPLICITE (ordre croissant d'IMC)
#    LabelEncoder trierait par ordre alphabétique : Obesity_* viendrait avant Overweight_*
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
class_to_idx = {c: i for i, c in enumerate(CLASS_ORDER)}
y_encoded = y.map(class_to_idx).to_numpy()
assert not np.isnan(y_encoded.astype(float)).any(), "Classe inconnue dans la cible"

# Sauvegarde de l'ordre : l'application doit utiliser CLASS_ORDER[indice_predit]
joblib.dump(CLASS_ORDER, "models/class_order.pkl")

print("\nClasses :")
print(class_to_idx)

numeric_features = ["FCVC", "NCP", "CH2O", "FAF", "TUE"]
categorical_features = [
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS",
]

# Les arbres n'ont pas besoin de standardisation, mais on la garde pour rester
# compatible avec d'éventuels modèles linéaires.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
    ]
)

# ==============================================
# Séparation 70% train, 15% validation, 15% test
# ==============================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_encoded, test_size=0.30, random_state=42, stratify=y_encoded
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Le préprocesseur est ajusté uniquement sur le train
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

joblib.dump(preprocessor, "models/preprocessor.pkl")

np.save("data/processed/X_train.npy", X_train_processed)
np.save("data/processed/X_val.npy", X_val_processed)
np.save("data/processed/X_test.npy", X_test_processed)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_val.npy", y_val)
np.save("data/processed/y_test.npy", y_test)

print("\nDimensions des datasets :")
print(f"Train      : {X_train_processed.shape}")
print(f"Validation : {X_val_processed.shape}")
print(f"Test       : {X_test_processed.shape}")
print("\nDonnées préparées et sauvegardées avec succès.")