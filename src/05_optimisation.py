# ==============================================
# 5. OPTIMISATION DE HistGradientBoosting
#    - recherche des meilleurs parametres sur le train (CV=5)
#    - comparaison avec le modele du script 04 (validation)
#    - remplacement de best_model_41.pkl seulement si amelioration
# ==============================================

from pathlib import Path
import json
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import RandomizedSearchCV

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"

# Passe a False si tu ne veux pas ecraser best_model_41.pkl
REMPLACER_SI_MEILLEUR = True

# Score de reference du script 04 (validation accuracy), lu dans le tableau
# comparatif : evite une valeur codee en dur obsolete (ex. apres retrait de Age)
comparaison = pd.read_csv(MODELS_DIR / "comparaison_modeles.csv")
BASELINE_VAL_ACC = float(
    comparaison.set_index("Modele").loc["HistGradientBoosting", "Val_accuracy"]
)


# 1) Chargement des donnees deja pretraitees
X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")


# 2) Parametres a tester
param_dist = {
    "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
    "max_iter": [100, 200, 300, 500],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [10, 20, 30, 50],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
}

search = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=42, early_stopping=False),
    param_distributions=param_dist,
    n_iter=40,
    cv=5,
    scoring="f1_macro",
    random_state=42,
    n_jobs=-1,
    verbose=1,
)

print("=== Recherche des meilleurs parametres (train, CV=5) ===")
search.fit(X_train, y_train)

print(f"\nMeilleurs parametres : {search.best_params_}")
print(f"Meilleur F1 macro CV  : {search.best_score_:.4f}")

# Sauvegarde des parametres
with open(MODELS_DIR / "best_params_hgb.json", "w", encoding="utf-8") as f:
    json.dump(search.best_params_, f, indent=2)


# 3) Evaluation sur la validation
best_model = search.best_estimator_
y_val_pred = best_model.predict(X_val)

val_acc = accuracy_score(y_val, y_val_pred)
val_f1 = f1_score(y_val, y_val_pred, average="macro")
val_kappa = cohen_kappa_score(y_val, y_val_pred, weights="quadratic")

print("\n=== Resultats sur validation ===")
print(f"Accuracy      : {val_acc:.4f}")
print(f"F1 macro      : {val_f1:.4f}")
print(f"Kappa quadra  : {val_kappa:.4f}")
print(f"Baseline 04   : {BASELINE_VAL_ACC:.4f}")

joblib.dump(best_model, MODELS_DIR / "model41_hgb_tuned.pkl")


# 4) Remplacement seulement si amelioration
if not REMPLACER_SI_MEILLEUR:
    print("\nRemplacement desactive : best_model_41.pkl inchange.")
elif val_acc <= BASELINE_VAL_ACC:
    print("\nPas d'amelioration : best_model_41.pkl inchange.")
else:
    print("\nAmelioration ! Reentrainement sur train + validation...")

    # Sauvegarde de l'ancien meilleur modele (une seule fois)
    best_path = MODELS_DIR / "best_model_41.pkl"
    backup_path = MODELS_DIR / "best_model_41_avant_tuning.pkl"
    if best_path.exists() and not backup_path.exists():
        shutil.copy2(best_path, backup_path)
        print(f"Ancien modele sauvegarde : {backup_path.name}")

    X_train_final = np.concatenate((X_train, X_val), axis=0)
    y_train_final = np.concatenate((y_train, y_val), axis=0)

    final_model = clone(best_model)
    final_model.fit(X_train_final, y_train_final)

    y_test_pred = final_model.predict(X_test)

    print("\n=== Evaluation finale sur le test ===")
    print(f"Test Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"F1 macro      : {f1_score(y_test, y_test_pred, average='macro'):.4f}")
    print(
        "Erreur <= 1 classe : "
        f"{np.mean(np.abs(y_test_pred - y_test) <= 1):.4f}"
    )
    print(
        "Kappa quadratique  : "
        f"{cohen_kappa_score(y_test, y_test_pred, weights='quadratic'):.4f}"
    )

    joblib.dump(final_model, best_path)
    print(f"\nNouveau modele sauvegarde : {best_path.name}")
    print("L'API utilisera automatiquement ce modele au prochain demarrage.")
