#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu


# Question 1
print("Question 1")

#lecture du fichier

df = ouvrirUnFichier("data/pib-vs-energie.csv")

# Sélection des colonnes de l'année 2022
df = df[["PIB_2022", "Utilisation_d_energie_2022"]]


# Question 2
print("Question 2")

# supression des données censurées (valeurs manquantes)
df = df.dropna(
    subset=["PIB_2022", "Utilisation_d_energie_2022"]
)

# Conversion des colonnes en nombres si nécessaire
df["PIB_2022"] = pd.to_numeric(
    df["PIB_2022"], errors="coerce"
)

df["Utilisation_d_energie_2022"] = pd.to_numeric(
    df["Utilisation_d_energie_2022"], errors="coerce"
)

#Supression des éventuelles valeurs non numériques
df = df.dropna(
    subset=["PIB_2022", "Utilisation_d_energie_2022"]
)

print("Nombre de couples complets :", len(df))


# Question 3
print("Question 3")

# Variable explicative : consommation énérgétique
x = df["Utilisation_d_energie_2022"]

# Variable à expliquer : PIB
y = df["PIB_2022"]

# Calcul de la régression linéaire pour la méthode des moindres carrées 1
resultat = scipy.stats.linregress(x, y)

# Affichage des résultats / Calcul de la droite de régression 1
print("Pente :", resultat.slope)
print("ordonnée à l'origine :", resultat.intercept)

# Calcul de la régression linéaire pour la méthode des moindres carrées 2
y_estime = resultat.slope * x + resultat.intercept

print("Equation de la droite : PIB =",
      resultat.slope, "* consommation énergétique +",
      resultat.intercept)


# Question 4
print("Question 4")

# Calcul du coefficient de corrélation
correlation = df["PIB_2022"].corr(
    df["Utilisation_d_energie_2022"]
)

print("Coefficient de corrélation :", correlation)


# Question 5
print("Question 5")

import os

# Calcul du graphique
plt.figure(figsize=(10, 6))

plt.scatter(x, y, label="Territories")

# Trier les valeurs pour tracer correctement la droite
ordre = np.argsort(x.to_numpy())

plt.plot(
    x.iloc[ordre],
    y_estime.iloc[ordre],
    color="red",
    label="Droite de régression"
)

plt.xlabel("Consommation énergétique")
plt.ylabel("PIB en dollars courants")
plt.title("PIB et consommation énergétique en 2022")
plt.legend()
plt.grid()
plt.tight_layout()

# Enregistrer le graphique dans le dossier du script
dossier = os.path.dirname(os.path.abspath(__file__))

plt.savefig(
    os.path.join(dossier, "regression_pib_energie.png"),
    dpi=300
)

plt.show()
plt.close()

print("Graphique enregistré")
print("Terminé")