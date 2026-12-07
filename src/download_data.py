from ucimlrepo import fetch_ucirepo
import pandas as pd

print("Début du téléchargement...")

# Télécharger le dataset Heart Disease
heart_disease = fetch_ucirepo(id=45)

# Récupérer les variables explicatives et la variable cible
X = heart_disease.data.features
y = heart_disease.data.targets

# Combiner les deux
df = pd.concat([X, y], axis=1)

# Afficher les premières lignes
print(df.head())

# Afficher les dimensions
print("Dimensions :", df.shape)
# Sauvegarder le dataset au format CSV
df.to_csv("data/heart_disease.csv", index=False)

print("Dataset sauvegardé avec succès !")