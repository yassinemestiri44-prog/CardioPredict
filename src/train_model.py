import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path
# 1. Charger le dataset
df = pd.read_csv("data/heart_disease.csv")

# 2. Créer la variable cible
df["target"] = (df["num"] > 0).astype(int)

# 3. Séparer les variables explicatives et la cible
X = df.drop(columns=["num", "target"])
y = df["target"]

# 4. Séparer Training et Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Vérifier les dimensions
print("Préparation des données terminée !")

print("X_train :", X_train.shape)
print("X_test :", X_test.shape)

print("y_train :", y_train.shape)
print("y_test :", y_test.shape)
# 6. Identifier les colonnes
colonnes_numeriques = X_train.columns.drop(["ca", "thal"]).tolist()
colonnes_ca = ["ca"]
colonnes_thal = ["thal"]

print("Colonnes numériques :", colonnes_numeriques)
print("Colonnes ca :", colonnes_ca)
print("Colonnes thal :", colonnes_thal)
# 7. Créer les pipelines de prétraitement

pipeline_numerique = Pipeline(steps=[
    ("scaler", StandardScaler())
])

pipeline_ca = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

pipeline_thal = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

# 8. Regrouper les traitements
preprocessor = ColumnTransformer(transformers=[
    ("numerique", pipeline_numerique, colonnes_numeriques),
    ("ca", pipeline_ca, colonnes_ca),
    ("thal", pipeline_thal, colonnes_thal)
])

print("\nPréprocesseur créé avec succès !")
# 9. Créer le pipeline complet du modèle

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nModèle créé avec succès !")
# 10. Entraîner le modèle

model.fit(X_train, y_train)

print("\nEntraînement du modèle terminé !")
# 11. Faire des prédictions sur les données de test

y_pred = model.predict(X_test)

# 12. Calculer les performances

accuracy = accuracy_score(y_test, y_pred)

print("\n--- Évaluation du modèle ---")
print("Accuracy :", round(accuracy * 100, 2), "%")

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))
# 13. Sauvegarder le modèle

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/cardio_model.pkl")

print("\nModèle sauvegardé avec succès !")
