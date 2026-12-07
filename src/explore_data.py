import pandas as pd

# Charger le dataset
df = pd.read_csv("data/heart_disease.csv")

# Afficher les dimensions
print("Dimensions :", df.shape)

# Afficher les noms des colonnes
print("\nColonnes :")
print(df.columns)

# Afficher les informations générales
print("\nInformations du dataset :")
df.info()
# Compter les valeurs manquantes dans chaque colonne
print("\nValeurs manquantes :")
print(df.isnull().sum())

# Calculer le pourcentage de valeurs manquantes
print("\nPourcentage de valeurs manquantes :")
print((df.isnull().sum() / len(df)) * 100)
# Détecter les doublons
print("\nNombre de doublons :")
print(df.duplicated().sum())

# Afficher les lignes dupliquées
print("\nLignes dupliquées :")
print(df[df.duplicated()])
# Détection des valeurs aberrantes avec IQR

colonnes_numeriques = ["age", "trestbps", "chol", "thalach", "oldpeak"]

for colonne in colonnes_numeriques:

    Q1 = df[colonne].quantile(0.25)
    Q3 = df[colonne].quantile(0.75)

    IQR = Q3 - Q1

    limite_inf = Q1 - 1.5 * IQR
    limite_sup = Q3 + 1.5 * IQR

    outliers = df[
        (df[colonne] < limite_inf) |
        (df[colonne] > limite_sup)
    ]

    print(f"\nColonne : {colonne}")
    print("Nombre de valeurs aberrantes :", len(outliers))
    # Afficher les valeurs aberrantes détectées

for colonne in colonnes_numeriques:

    Q1 = df[colonne].quantile(0.25)
    Q3 = df[colonne].quantile(0.75)

    IQR = Q3 - Q1

    limite_inf = Q1 - 1.5 * IQR
    limite_sup = Q3 + 1.5 * IQR

    outliers = df[
        (df[colonne] < limite_inf) |
        (df[colonne] > limite_sup)
    ]

    print(f"\nValeurs aberrantes de {colonne} :")
    print(outliers[colonne].tolist())
    # Statistiques descriptives
print("\nStatistiques descriptives :")
print(df.describe())

# Afficher les lignes qui contiennent des valeurs manquantes
print("\nLignes avec des valeurs manquantes :")
print(df[df.isnull().any(axis=1)])
# Distribution de la variable cible
print("\nDistribution de la variable num :")
print(df["num"].value_counts().sort_index())

# Distribution de ca
print("\nDistribution de ca :")
print(df["ca"].value_counts(dropna=False).sort_index())

# Distribution de thal
print("\nDistribution de thal :")
print(df["thal"].value_counts(dropna=False).sort_index())

# Statistiques descriptives détaillées
print("\nStatistiques descriptives :")
print(df.describe().T)
# Transformation de la variable cible en classification binaire

df["target"] = (df["num"] > 0).astype(int)

print("\nDistribution de la nouvelle variable target :")
print(df["target"].value_counts())

print("\nPourcentage de chaque classe :")
print(df["target"].value_counts(normalize=True) * 100)
# Séparation des variables explicatives et de la cible

X = df.drop(columns=["num", "target"])
y = df["target"]

# Vérification
print("\nDimensions de X :", X.shape)
print("Dimensions de y :", y.shape)

print("\nColonnes utilisées pour X :")
print(X.columns.tolist())

print("\nPremières lignes de X :")
print(X.head())

print("\nPremières valeurs de y :")
print(y.head())
# Séparation des données en Training et Testing

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Vérification des dimensions

print("\nDimensions des données après séparation :")
print("X_train :", X_train.shape)
print("X_test :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test :", y_test.shape)
# Traitement des valeurs manquantes

from sklearn.impute import SimpleImputer

# Imputer pour la colonne ca
imputer_ca = SimpleImputer(strategy="median")

# Imputer pour la colonne thal
imputer_thal = SimpleImputer(strategy="most_frequent")

# Apprentissage sur les données Training uniquement
imputer_ca.fit(X_train[["ca"]])
imputer_thal.fit(X_train[["thal"]])

# Afficher les valeurs calculées
print("\nValeur utilisée pour remplacer les valeurs manquantes de ca :")
print(imputer_ca.statistics_)

print("\nValeur utilisée pour remplacer les valeurs manquantes de thal :")
print(imputer_thal.statistics_)
# Application des imputers

X_train["ca"] = imputer_ca.transform(X_train[["ca"]]).ravel()
X_test["ca"] = imputer_ca.transform(X_test[["ca"]]).ravel()

X_train["thal"] = imputer_thal.transform(X_train[["thal"]]).ravel()
X_test["thal"] = imputer_thal.transform(X_test[["thal"]]).ravel()

# Vérification des valeurs manquantes

print("\nValeurs manquantes dans X_train :")
print(X_train.isnull().sum())

print("\nValeurs manquantes dans X_test :")
print(X_test.isnull().sum())
# Normalisation des données

from sklearn.preprocessing import StandardScaler

# Création du scaler
scaler = StandardScaler()

# Apprentissage sur les données Training
scaler.fit(X_train)

# Transformation des données Training et Testing
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Vérification
print("\nDimensions après normalisation :")
print("X_train_scaled :", X_train_scaled.shape)
print("X_test_scaled :", X_test_scaled.shape)

print("\nMoyennes des variables après normalisation :")
print(X_train_scaled.mean(axis=0))

print("\nÉcarts-types après normalisation :")
print(X_train_scaled.std(axis=0))
# Normalisation des données

from sklearn.preprocessing import StandardScaler

# Création du scaler
scaler = StandardScaler()

# Apprentissage sur les données d'entraînement uniquement
scaler.fit(X_train)

# Transformation des données
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Vérification
print("\nDimensions après normalisation :")
print("X_train_scaled :", X_train_scaled.shape)
print("X_test_scaled :", X_test_scaled.shape)

print("\nMoyennes après normalisation :")
print(X_train_scaled.mean(axis=0))

print("\nÉcarts-types après normalisation :")
print(X_train_scaled.std(axis=0))
# Entraînement du premier modèle : Logistic Regression

from sklearn.linear_model import LogisticRegression

# Création du modèle
model = LogisticRegression(max_iter=1000)

# Entraînement avec les données d'entraînement
model.fit(X_train_scaled, y_train)

print("\nModèle entraîné avec succès !")
# Prédictions sur les données de test

y_pred = model.predict(X_test_scaled)

print("\nPremières prédictions :")
print(y_pred[:10])

print("\nValeurs réelles :")
print(y_test.iloc[:10].values)
# Évaluation du modèle

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Calcul des métriques
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n===== ÉVALUATION DU MODÈLE =====")

print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall :", round(recall * 100, 2), "%")
print("F1-score :", round(f1 * 100, 2), "%")

# Matrice de confusion
print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))

# Rapport détaillé
print("\nRapport de classification :")
print(classification_report(y_test, y_pred))
import pandas as pd

from sklearn.model_selection import train_test_split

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