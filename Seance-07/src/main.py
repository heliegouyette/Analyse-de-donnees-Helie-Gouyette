#coding:utf8

import numpy as np
import pandas as pd
import scipy
import scipy.stats

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def tableauDeContingence(nom, donnees):
    indexValeurs = {}
    for element in range(0,len(nom)):
        indexValeurs.update({element: nom[element]})
    return pd.DataFrame(donnees).rename(index = indexValeurs)

def sommeDesColonnes(tableau):
    colonne = list(tableau.head(0))
    sommeColonne = []
    for element in colonne:
        sommeColonne.append(tableau[element].sum())
    return sommeColonne

def sommeDesLignes(tableau):
    colonne = list(tableau.head(0))
    sommeLigne = []
    for element1 in range(0,len(tableau)):
        ligne = []
        for element2 in range(0,len(colonne)):
            ligne.append(tableau.iloc[element1, element2])
        sommeLigne.append(np.sum(list(ligne)))
    return sommeLigne

# Source des données : https://www.data.gouv.fr/datasets/election-presidentielle-des-10-et-24-avril-2022-resultats-definitifs-du-1er-tour/
data = pd.DataFrame(ouvrirUnFichier("./data/resultats-elections-presidentielles-2022-1er-tour.csv"))
# print(data)

# "Code_du_département"
# "Libellé_du_département"
# "Inscrits"
# "Abstentions"
# "Votants"
# "Blancs"
# "Nuls"
# "Exprimés"
# "Nathalie_ARTHAUD"
# "Fabien_ROUSSEL"
# "Emmanuel_MACRON"
# "Jean_LASSALLE"
# "Marine_LE_PEN"
# "Éric_ZEMMOUR"
# "Jean_Luc_MÉLENCHON"
# "Anne_HIDALGO"
# "Yannick_JADOT"
# "Valérie_PÉCRESSE"
# "Philippe_POUTOU"
# "Nicolas_DUPONT_AIGNAN"

# Création du tableau de contingence
# Contrairement à l'usage, vous ne devez pas créer de tableau croisé dynamique, puisque le fichier est déjà un tableau de contingence
nomdescolonnes = ["Libellé_du_département", "Nathalie_ARTHAUD", "Fabien_ROUSSEL", "Emmanuel_MACRON", "Jean_LASSALLE", "Marine_LE_PEN", "Éric_ZEMMOUR", "Jean_Luc_MÉLENCHON", "Anne_HIDALGO", "Yannick_JADOT", "Valérie_PÉCRESSE", "Philippe_POUTOU", "Nicolas_DUPONT_AIGNAN"]
# print(nomdescolonnes)
dictionnaire = {}
for element in range(1, len(nomdescolonnes)):
    dictionnaire[nomdescolonnes[element]] = data[nomdescolonnes[element]]
tableauDeContingence = tableauDeContingence(data[nomdescolonnes[0]], dictionnaire)
# print(tableauDeContingence)

# Question 1
print("Question 1")

# Calculer les marges
margesLignes = sommeDesLignes(tableauDeContingence)
margesColonnes = sommeDesColonnes(tableauDeContingence)
print("Nombre de départements (lignes) :", len(margesLignes))
print("Nombre de candidats (colonnes) :", len(margesColonnes))
print("Marges des 5 premières lignes (voix par département) :", margesLignes[0:5])
print("Marges des colonnes (voix par candidat) :")
nomsCandidats = list(tableauDeContingence.columns)
for i in range(0, len(nomsCandidats)):
    print("   ", nomsCandidats[i], ":", margesColonnes[i])

# Question 2

print("Question 2")
totalLignes = sum(margesLignes)
totalColonnes = sum(margesColonnes)
print("Total des marges des lignes :", totalLignes)
print("Total des marges des colonnes :", totalColonnes)
if totalLignes == totalColonnes:
    print("Les deux totaux sont identiques : le tableau de contingence est cohérent.")
else:
    print("Attention : les deux totaux sont différents, il y a une erreur dans le tableau.")

# Question 3

print("Question 3")
# Faire le test du chi2 avec les outils Scipy.stats
chi2, pValeur, degresDeLiberte, effectifsTheoriques = scipy.stats.chi2_contingency(tableauDeContingence)
print("Khi-deux :", round(chi2, 2))
print("Degrés de liberté :", degresDeLiberte)
print("p-valeur :", pValeur)
if pValeur < 0.05:
    print("p < 0,05 : on rejette l'hypothèse d'indépendance. Il existe une liaison entre le département et le vote.")
else:
    print("p >= 0,05 : on ne peut pas rejeter l'indépendance. Pas de liaison démontrée.")

# Question 4

print("Question 4")
effectifTotal = totalLignes
phi2 = chi2 / effectifTotal
print("Effectif total N :", effectifTotal)
print("Intensité de liaison phi² de Pearson :", round(phi2, 4))

# Complément : V de Cramér (entre 0 et 1, plus facile à interpréter)

nombreLignes = len(margesLignes)
nombreColonnes = len(margesColonnes)
vCramer = np.sqrt(phi2 / min(nombreLignes - 1, nombreColonnes - 1))
print("V de Cramér :", round(vCramer, 4))

# Question bonus
print("Question bonus")
