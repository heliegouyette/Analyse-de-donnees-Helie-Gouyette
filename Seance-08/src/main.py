#coding:utf8

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import scipy
import scipy.stats
import prince
import matplotlib.pyplot as plt
import os 

DOSSIER = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(DOSSIER, "img")
os.makedirs(IMG, exist_ok=True)

def ouvrirUnFichier(nom):
    chemin = os.path.join(DOSSIER, nom)
    with open(chemin, "r", encoding="utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu


# QUESTION 1 : ANALYSE EN COMPOSANTES PRINCIPALES
print("Question 1 : Analyse en composantes principales")


# Question 1a : Récupérer les données
print("Question 1a")

donnees = ouvrirUnFichier("data/SIPRI-1949-2025.csv")
print(donnees.head())


# Question 1b : Isoler les individus et les données numériques
print("Question 1b")

individus = donnees["Code ISO"]

numeriques = donnees.drop(columns=["Code ISO"])
numeriques = numeriques.drop(columns=["Country"])
numeriques = numeriques.drop(columns=["État"])
numeriques = numeriques.drop(columns=["Continent"])

print(numeriques.head())


# Question 1c : Centrer-réduire les données
print("Question 1c")

# Remplacement des NaN par 0
numeriques = numeriques.fillna(0)

# Centrer-réduire
scaler = StandardScaler()
donnees_centrees = scaler.fit_transform(numeriques)

print(donnees_centrees)


# Question 1d : ACP avec 77 facteurs
print("Question 1d")

pca = PCA(n_components=77)
pca.fit(donnees_centrees)

# Créer les noms des 77 facteurs
facteurs = []
for i in range(1, 78):
    facteurs.append("F" + str(i))

print(pca)
print(facteurs)


# Question 1e : Variance expliquée et valeurs propres
print("Question 1e")

# Variance expliquée
print("Variance expliquée :")
print(pca.explained_variance_)

# Variance expliquée en pourcentage
print("Variance expliquée en pourcentage :")
print(pca.explained_variance_ratio_ * 100)

# Valeurs propres
valeurs_propres = pca.explained_variance_

print("Valeurs propres :")
print(valeurs_propres)


# Question 1f : Afficher le résultat de l'ACP
print("Question 1f")

resultat_acp = pca.transform(donnees_centrees)

tableau_acp = pd.DataFrame(
    resultat_acp,
    index=individus,
    columns=facteurs
)

print(tableau_acp)


# Question 1g : Coordonnées et graphique des individus
print("Question 1g")

# Coordonnées des individus
coordonnees = pd.DataFrame(
    pca.transform(donnees_centrees),
    index=individus,
    columns=facteurs
)

print(coordonnees)

# Visualisation des individus
plt.figure(figsize=(12, 8))

plt.scatter(
    coordonnees["F1"],
    coordonnees["F2"]
)

# Ajouter les noms des États
for i in range(len(individus)):
    plt.text(
        coordonnees["F1"].iloc[i],
        coordonnees["F2"].iloc[i],
        str(individus.iloc[i]),
        fontsize=7
    )

plt.xlabel("Facteur 1")
plt.ylabel("Facteur 2")
plt.title("ACP - Mapping des individus")

plt.axhline(0, color="grey")
plt.axvline(0, color="grey")
plt.grid()

# Enregistrement du graphique
plt.savefig(os.path.join(IMG, "ACP_individus.png"))
plt.close()


# Question 1h : Contributions et cosinus carrés
print("Question 1h")

# Créer les noms des 77 colonnes de contributions
noms_contributions = []
for i in range(1, 78):
    noms_contributions.append("Contribution F" + str(i))

# Calcul des contributions des individus
contributions = (
    coordonnees.values ** 2
    / ((len(individus) - 1) * pca.explained_variance_)
) * 100

# DataFrame des contributions
contributions = pd.DataFrame(
    contributions,
    index=individus,
    columns=noms_contributions
)

print("Contributions des individus :")
print(contributions)

# Créer les noms des 77 colonnes des cosinus carrés
noms_cos2 = []
for i in range(1, 78):
    noms_cos2.append("Cos2 F" + str(i))

# Calcul des distances carrées
distances_carrees = np.sum(donnees_centrees ** 2, axis=1)

# Calcul des cosinus carrés
cos2 = np.divide(
    coordonnees.values ** 2,
    distances_carrees[:, np.newaxis],
    out=np.zeros_like(coordonnees.values),
    where=distances_carrees[:, np.newaxis] != 0
)

# DataFrame des cosinus carrés
cos2 = pd.DataFrame(
    cos2,
    index=individus,
    columns=noms_cos2
)

print("Qualité de projection des individus :")
print(cos2)

# Qualité de projection sur les deux premiers facteurs
qualite_plan = cos2["Cos2 F1"] + cos2["Cos2 F2"]

print("Qualité de projection sur F1 et F2 :")
print(qualite_plan)


# Question 1i : Coordonnées des variables et cercle de corrélation
print("Question 1i")

# Racine carrée des valeurs propres
racines = np.sqrt(pca.explained_variance_)

# Calcul des coordonnées des variables
coordonnees_variables = pca.components_.T * racines

# Ajustement des coordonnées pour les corrélations
coordonnees_variables = coordonnees_variables * np.sqrt(
    (len(individus) - 1) / len(individus)
)

# Création du DataFrame
variables = pd.DataFrame(
    coordonnees_variables,
    index=numeriques.columns,
    columns=facteurs
)

print("Coordonnées des variables :")
print(variables)

# Visualisation du cercle de corrélation
plt.figure(figsize=(10, 10))

# Création du cercle
cercle = plt.Circle(
    (0, 0),
    1,
    color="blue",
    fill=False
)

plt.gca().add_patch(cercle)

# Tracer les flèches des variables
for i in range(len(variables)):
    x = variables["F1"].iloc[i]
    y = variables["F2"].iloc[i]

    plt.arrow(
        0, 0, x, y,
        color="red",
        alpha=0.5,
        head_width=0.015,
        length_includes_head=True
    )

    plt.text(
        x, y,
        str(variables.index[i]),
        fontsize=7
    )

plt.axhline(0, color="grey")
plt.axvline(0, color="grey")

plt.xlim(-1.1, 1.1)
plt.ylim(-1.1, 1.1)

plt.xlabel("Facteur 1")
plt.ylabel("Facteur 2")
plt.title("ACP - Cercle de corrélation")

plt.axis("equal")
plt.grid()

# Enregistrement du cercle de corrélation
plt.savefig(
    os.path.join(IMG, "ACP_cercle_correlation.png")
)
plt.close()

print("Question 1 terminée !")




# Question 2 : Analyse des correspondances multiples
print("Question 2 : Analyse des correspondances multiples")


# Question 2a : Récupérer les données
print("Question 2a")

donnees_chiens = ouvrirUnFichier("data/chiens.csv")

print(donnees_chiens.head())


# Question 2b : Isoler les individus et les variables
print("Question 2b")

individus_chiens = donnees_chiens["Race"]

variables_chiens = donnees_chiens[
    ["Taille", "Poids", "Vitesse", "Intelligence",
     "Affection", "Agressivité", "Fonction", "Origine"]
]

print("Individus :")
print(individus_chiens)

print("Variables :")
print(variables_chiens)


# Question 2c : Tableau disjonctif complet
print("Question 2c")

tdc = pd.get_dummies(variables_chiens, dtype=int)

print("Tableau disjonctif complet :")
print(tdc)


# Question 2d : ACM avec 8 facteurs

print("Question 2d")

# Réaliser une ACM avec 8 facteurs
acm = prince.MCA(n_components=8)

# Calculer l'ACM
acm.fit(tdc)

print(acm)



# Question 2e : Valeurs propres
print("Question 2e")

valeurs_propres_acm = acm.eigenvalues_

print("Valeurs propres :")
print(valeurs_propres_acm)


# Question 2f : Coordonnées des lignes et colonnes
print("Question 2f")

# Coordonnées des lignes
coordonnees_lignes = acm.row_coordinates(tdc)
coordonnees_lignes.index = individus_chiens

print("Coordonnées des lignes :")
print(coordonnees_lignes)

# Coordonnées des colonnes
coordonnees_colonnes = acm.column_coordinates(tdc)

print("Coordonnées des colonnes :")
print(coordonnees_colonnes)


# Question 2g : Mapping des deux premiers facteurs
print("Question 2g")

# Créer les noms des 8 facteurs
noms_facteurs_acm = []
for i in range(1, 9):
    noms_facteurs_acm.append("F" + str(i))

coordonnees_lignes.columns = noms_facteurs_acm
coordonnees_colonnes.columns = noms_facteurs_acm

# Création du graphique
plt.figure(figsize=(12, 8))

# Points des lignes
plt.scatter(
    coordonnees_lignes["F1"],
    coordonnees_lignes["F2"],
    label="Races de chiens"
)

# Noms des lignes
for i in range(len(coordonnees_lignes)):
    plt.text(
        coordonnees_lignes["F1"].iloc[i],
        coordonnees_lignes["F2"].iloc[i],
        str(coordonnees_lignes.index[i]),
        fontsize=8
    )

# Points des colonnes
plt.scatter(
    coordonnees_colonnes["F1"],
    coordonnees_colonnes["F2"],
    label="Modalités"
)

# Noms des colonnes
for i in range(len(coordonnees_colonnes)):
    plt.text(
        coordonnees_colonnes["F1"].iloc[i],
        coordonnees_colonnes["F2"].iloc[i],
        str(coordonnees_colonnes.index[i]),
        fontsize=8
    )

plt.axhline(0, color="grey")
plt.axvline(0, color="grey")

plt.xlabel("Facteur 1")
plt.ylabel("Facteur 2")
plt.title("ACM - Mapping des deux premiers facteurs")

plt.legend()
plt.grid()

# Enregistrement du graphique
plt.savefig(os.path.join(IMG, "ACM_mapping.png"))
plt.close()


# Question 2h : Qualité de projection (cosinus carrés)
# Question 2h
print("Question 2h")

# Créer les noms des 8 facteurs
noms_cos2_acm = []
for i in range(1, 9):
    noms_cos2_acm.append("Cos2 F" + str(i))

# Qualité de projection des lignes
distances_lignes = np.sum(coordonnees_lignes.values ** 2, axis=1)

cos2_lignes = np.divide(
    coordonnees_lignes.values ** 2,
    distances_lignes[:, np.newaxis],
    out=np.zeros_like(coordonnees_lignes.values),
    where=distances_lignes[:, np.newaxis] != 0
)

cos2_lignes = pd.DataFrame(
    cos2_lignes,
    index=individus_chiens,
    columns=noms_cos2_acm
)

print("Cosinus carrés des lignes :")
print(cos2_lignes)


# Qualité de projection des colonnes
distances_colonnes = np.sum(coordonnees_colonnes.values ** 2, axis=1)

cos2_colonnes = np.divide(
    coordonnees_colonnes.values ** 2,
    distances_colonnes[:, np.newaxis],
    out=np.zeros_like(coordonnees_colonnes.values),
    where=distances_colonnes[:, np.newaxis] != 0
)

cos2_colonnes = pd.DataFrame(
    cos2_colonnes,
    index=coordonnees_colonnes.index,
    columns=noms_cos2_acm
)

print("Cosinus carrés des colonnes :")
print(cos2_colonnes)

print("Question 2 terminée !")

