# ==============================================
# 4. ENTRAINEMENT ET EVALUATION DES MODELES
# 9 modeles de ML classique (pas de deep learning) :
# ceux du papier Genc & Arican 2025 (hors reseau de neurones) + boosting
# Donnees SANS Height / Weight
# ==============================================

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


# Chargement des donnees
X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Dimensions des donnees :")
print(f"Train      : {X_train.shape}")
print(f"Validation : {X_val.shape}")
print(f"Test       : {X_test.shape}")


# Definition des modeles
models = {
    # Modeles communs avec le papier
    "Random_Forest": RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1
    ),
    "Decision_Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", C=1.0, random_state=42),
    "Logistic_Regression": LogisticRegression(max_iter=3000),
    "Naive_Bayes": GaussianNB(),
    # Modeles supplementaires (boosting)
    "Gradient_Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
}


rows = []
trained_models = {}
val_scores = {}


# Entrainement et validation
for name, model in models.items():
    print(f"\n=== Entrainement de {name} ===")

    # Validation croisee uniquement sur les donnees d'entrainement
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"CV Accuracy : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    print(f"Validation Accuracy : {val_accuracy:.4f}")

    # Score test (modele entraine sur train seul) : pour le tableau comparatif
    # du rapport uniquement. La SELECTION se fait sur la validation.
    y_test_pred_m = model.predict(X_test)

    rows.append(
        {
            "Modele": name,
            "CV_accuracy": round(cv_scores.mean(), 4),
            "Val_accuracy": round(val_accuracy, 4),
            "Test_accuracy": round(accuracy_score(y_test, y_test_pred_m), 4),
            "Test_F1_macro": round(
                f1_score(y_test, y_test_pred_m, average="macro"), 4
            ),
        }
    )

    joblib.dump(model, MODELS_DIR / f"model41_{name.lower()}.pkl")
    val_scores[name] = val_accuracy
    trained_models[name] = model


# Tableau comparatif
comparaison = pd.DataFrame(rows).sort_values("Val_accuracy", ascending=False)
comparaison.to_csv(MODELS_DIR / "comparaison_modeles.csv", index=False)

print("\n=== Tableau comparatif (trie par validation) ===")
print(comparaison.to_string(index=False))


# Selection du meilleur modele avec l'ensemble validation
best_model_name = max(val_scores, key=val_scores.get)
print(f"\nMeilleur modele (validation) : {best_model_name}")
print(f"Validation Accuracy : {val_scores[best_model_name]:.4f}")


# Reentrainement du meilleur modele sur train + validation
X_train_final = np.concatenate((X_train, X_val), axis=0)
y_train_final = np.concatenate((y_train, y_val), axis=0)

final_model = clone(models[best_model_name])
final_model.fit(X_train_final, y_train_final)


# Evaluation finale sur le test
y_test_pred = final_model.predict(X_test)

print("\n=== Evaluation finale sur le test ===")
print(f"Test Accuracy      : {accuracy_score(y_test, y_test_pred):.4f}")
print(f"F1 macro           : {f1_score(y_test, y_test_pred, average='macro'):.4f}")
print(f"Erreur <= 1 classe : {np.mean(np.abs(y_test_pred - y_test) <= 1):.4f}")
print(
    "Kappa quadratique  : "
    f"{cohen_kappa_score(y_test, y_test_pred, weights='quadratic'):.4f}"
)

print("\nMatrice de confusion (lignes = reel, colonnes = predit) :")
print(confusion_matrix(y_test, y_test_pred))

print("\nRapport de classification :")
print(classification_report(y_test, y_test_pred))


best_model_path = MODELS_DIR / "best_model_41.pkl"
joblib.dump(final_model, best_model_path)
print(f"Meilleur modele sauvegarde dans : {best_model_path}")