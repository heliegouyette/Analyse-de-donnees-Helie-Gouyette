#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import scipy.stats
import math

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding='utf-8') as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

def conversionLog(liste):
    log = []
    for element in liste:
        log.append(math.log(element))
    return log

def ordreDecroissant(liste):
    liste.sort(reverse = True)
    return liste

def ordrePopulation(pop, etat):
    ordrepop = []
    for element in range(0, len(pop)):
        if np.isnan(pop[element]) == False:
            ordrepop.append([float(pop[element]), etat[element]])
    ordrepop = ordreDecroissant(ordrepop)
    for element in range(0, len(ordrepop)):
        ordrepop[element] = [element + 1, ordrepop[element][1]]
    return ordrepop

def classementPays(ordre1, ordre2):
    classement = []
    if len(ordre1) <= len(ordre2):
        for element1 in range(0, len(ordre2) - 1):
            for element2 in range(0, len(ordre1) - 1):
                if ordre2[element1][1] == ordre1[element2][1]:
                    classement.append([ordre1[element2][0], ordre2[element1][0], ordre1[element2][1]])
    else:
        for element1 in range(0, len(ordre1) - 1):
            for element2 in range(0, len(ordre2) - 1):
                if ordre2[element2][1] == ordre1[element1][1]:
                    classement.append([ordre1[element1][0], ordre2[element2][0], ordre1[element][1]])
    return classement

# Question 2
print("Question 2")
depenses = ouvrirUnFichier("data/SIPRI-1949-2025.csv")
print(depenses.head())

# Question 3
print("Question 3")
colonne2025 = list(depenses["2025"])
depenses2025 = []
for valeur in colonne2025:
    if np.isnan(valeur) == False and valeur != 0.0:
        depenses2025.append(valeur)
print("Nombre d'États retenus en 2025 :", len(depenses2025))

# "Code ISO" : code ISO du territoire
# "Country" : territory name
# "État" : nom du territoire
# "Continent" : Continent
# "1949","1950","1951","1952","1953","1954","1955","1956","1957","1958","1959","1960","1961","1962","1963","1964","1965","1966","1967","1968","1969","1970","1971","1972","1973","1974","1975","1976","1977","1978","1979","1980","1981","1982","1983","1984","1985","1986","1987","1988","1989","1990","1991","1992","1993","1994","1995","1996","1997","1998","1999","2000","2001","2002","2003","2004","2005","2006","2007","2008","2009","2010","2011","2012","2013","2014","2015","2016","2017","2018","2019","2020","2021","2022","2023","2024","2025" : 77 colonnes des différentes années

# Question 4
print("Question 4")
depenses2025 = ordreDecroissant(depenses2025)
print("Les 5 plus grandes dépenses militaires en 2025 :", depenses2025[0:5])
rangs = list(range(1, len(depenses2025) + 1))

# Question 5
print("Question 5")
plt.figure()
plt.plot(rangs, depenses2025, "o")
plt.title("Loi rang-taille des dépenses militaires (2025)")
plt.xlabel("Rang")
plt.ylabel("Dépenses militaires (millions USD)")
plt.savefig("rang-taille-2025.png")
plt.close()
print("Image enregistrée : rang-taille-2025.png")

# Question 6
print("Question 6")
logRangs = conversionLog(rangs)
logDepenses = conversionLog(depenses2025)
plt.figure()
plt.plot(logRangs, logDepenses, "o")
plt.title("Loi rang-taille des dépenses militaires (2025), échelle log-log")
plt.xlabel("log(Rang)")
plt.ylabel("log(Dépenses militaires)")
plt.savefig("rang-taille-2025-log.png")
plt.close()
print("Image enregistrée : rang-taille-2025-log.png")

# Question 7
print("Question 7")
# Oui, il est possible de faire un test sur les rangs, mais pas sur un seul classement isolé.
# Les rangs sont des données ordinales : ils indiquent un ordre (1er, 2e, 3e...), pas une quantité.
# Les tests classiques (Student, Shapiro-Wilk...) supposent des variables quantitatives et souvent
# une loi normale : ils ne conviennent pas aux rangs.
# On utilise donc des tests non paramétriques, qui ne font aucune hypothèse sur la distribution :
# - le coefficient de corrélation des rangs de Spearman ;
# - le coefficient de concordance des rangs de Kendall (tau) ;
# - ou les tests de Wilcoxon, Mann-Whitney, Kruskal-Wallis pour comparer des groupes.
# Ces tests comparent DEUX classements des mêmes individus (par exemple deux années, ou deux
# variables) et indiquent, avec une p-valeur, si les classements sont liés ou indépendants.
# Un classement seul ne peut pas être testé : la liste des rangs 1, 2, 3... 148 est toujours la même.
# Pour la loi rang-taille, on peut en revanche vérifier l'ajustement en échelle log-log : si les
# points sont alignés, une régression linéaire (pente, coefficient de détermination R²) confirme
# que la distribution suit une loi de Zipf.
# C'est ce que nous ferons aux questions 12 à 14 avec spearmanr() et kendalltau().

# Question 9
print("Question 9")
etats = ouvrirUnFichier("data/Le-Monde-HS-Etats-du-monde-2007-2026.csv")
print(etats.head())

# Question 10
print("Question 10")
# Les cases vides sont notées "-" dans le fichier : on les convertit en NaN
listeEtats = list(etats["État"])
pop2007 = list(pd.to_numeric(etats["Pop 2007"], errors="coerce"))
pop2026 = list(pd.to_numeric(etats["Pop 2026"], errors="coerce"))
densite2007 = list(pd.to_numeric(etats["Densité 2007"], errors="coerce"))
densite2026 = list(pd.to_numeric(etats["Densité 2026"], errors="coerce"))
print("Nombre d'États :", len(listeEtats))

# Question 11
print("Question 11")
ordrePop2007 = ordrePopulation(pop2007, listeEtats)
ordrePop2026 = ordrePopulation(pop2026, listeEtats)
ordreDensite2007 = ordrePopulation(densite2007, listeEtats)
ordreDensite2026 = ordrePopulation(densite2026, listeEtats)
print("Les 3 États les plus peuplés en 2007 :", ordrePop2007[0:3])
print("Les 3 États les plus peuplés en 2026 :", ordrePop2026[0:3])
print("Les 3 États les plus denses en 2007 :", ordreDensite2007[0:3])
print("Les 3 États les plus denses en 2026 :", ordreDensite2026[0:3])

# Question 12
print("Question 12")
classement2007 = classementPays(ordrePop2007, ordreDensite2007)
classement2007.sort()
classement2026 = classementPays(ordrePop2026, ordreDensite2026)
classement2026.sort()
print("Classement 2007 [rang population, rang densité, État] :", classement2007[0:5])
print("Classement 2026 [rang population, rang densité, État] :", classement2026[0:5])

# Question 13
print("Question 13")
rangPop2007 = []
rangDensite2007 = []
for ligne in classement2007:
    rangPop2007.append(ligne[0])
    rangDensite2007.append(ligne[1])

rangPop2026 = []
rangDensite2026 = []
for ligne in classement2026:
    rangPop2026.append(ligne[0])
    rangDensite2026.append(ligne[1])

print("2007 - rangs population (début) :", rangPop2007[0:5])
print("2007 - rangs densité (début) :", rangDensite2007[0:5])

# Question 14
print("Question 14")
spearman2007, pSpearman2007 = scipy.stats.spearmanr(rangPop2007, rangDensite2007)
kendall2007, pKendall2007 = scipy.stats.kendalltau(rangPop2007, rangDensite2007)
spearman2026, pSpearman2026 = scipy.stats.spearmanr(rangPop2026, rangDensite2026)
kendall2026, pKendall2026 = scipy.stats.kendalltau(rangPop2026, rangDensite2026)
print("2007 : Spearman =", round(spearman2007, 3), "(p =", round(pSpearman2007, 4), ") ; Kendall =", round(kendall2007, 3), "(p =", round(pKendall2007, 4), ")")
print("2026 : Spearman =", round(spearman2026, 3), "(p =", round(pSpearman2026, 4), ") ; Kendall =", round(kendall2026, 3), "(p =", round(pKendall2026, 4), ")")
