#coding:utf8

import pandas as pd
import math
import scipy
import scipy.stats


# C'est la partie la plus importante dans l'analyse de données. D'une part, elle n'est pas simple à comprendre tant mathématiquement que pratiquement. D'autre, elle constitue une application des probabilités. L'idée consiste à comparer une distribution de probabilité (théorique) avec des observations concrètes. De fait, il faut bien connaître les distributions vues dans la séance précédente afin de bien pratiquer cette comparaison. Les probabilités permettent de définir une probabilité critique à partir de laquelle les résultats ne sont pas conformes à la théorie probabiliste.
# Il n'est pas facile de proposer des analyses de données uniquement dans un cadre univarié. Vous utiliserez la statistique inférentielle principalement dans le cadre d'analyses multivariées. La statistique univariée est une statistique descriptive. Bien que les tests y soient possibles, comprendre leur intérêt et leur puissance d'analyse dans un tel cadre peut être déroutant.
# Peu importe dans quelle théorie vous êtes, l'idée de la statistique inférentielle est de vérifier si ce que vous avez trouvé par une méthode de calcul est intelligent ou stupide. Est-ce que l'on peut valider le résultat obtenu ou est-ce que l'incertitude qu'il présente ne permet pas de conclure ? Peu importe également l'outil, à chaque mesure statistique, on vous proposera un test pour vous aider à prendre une décision sur vos résultats. Il faut juste être capable de le lire.

# Par convention, on place les fonctions locales au début du code après les bibliothèques.
def ouvrirUnFichier(nom):
    with open(nom, "r", encoding="utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1 : Théorie de l'échantillonnage (intervalles de fluctuation)
# L'échantillonnage se base sur la répétitivité.
print("Question 1")
print("Résultat sur le calcul d'un intervalle de fluctuation")
echantillons = ouvrirUnFichier("data/Echantillonnage-100-Echantillons.csv")
print(echantillons)
moyennePour = round(echantillons["Pour"].mean())
moyenneContre = round(echantillons["Contre"].mean())
moyenneSansOpinion = round(echantillons["Sans opinion"].mean())
print("Moyennes des échantillons :", moyennePour, moyenneContre, moyenneSansOpinion)
# Fréquences des échantillons
sommeMoyennes = moyennePour + moyenneContre + moyenneSansOpinion
frequencePour = round(moyennePour / sommeMoyennes, 2)
frequenceContre = round(moyenneContre / sommeMoyennes, 2)
frequenceSansOpinion = round(moyenneSansOpinion / sommeMoyennes, 2)
print("Fréquences des échantillons :", frequencePour, frequenceContre, frequenceSansOpinion)


# Fréquences de la population mère
populationPour = 852
populationContre = 911
populationSansOpinion = 422
totalPopulation = populationPour + populationContre + populationSansOpinion
frequencePopPour = round(populationPour / totalPopulation, 2)
frequencePopContre = round(populationContre / totalPopulation, 2)
frequencePopSansOpinion = round(populationSansOpinion / totalPopulation, 2)
print("Fréquences de la population mère :", frequencePopPour, frequencePopContre, frequencePopSansOpinion)
# Intervalles de fluctuation à 95 %
zC = 1.96
n = sommeMoyennes
margePour = zC * math.sqrt(frequencePopPour * (1 - frequencePopPour) / n)
margeContre = zC * math.sqrt(frequencePopContre * (1 - frequencePopContre) / n)
margeSansOpinion = zC * math.sqrt(frequencePopSansOpinion * (1 - frequencePopSansOpinion) / n)
print("Intervalle de fluctuation Pour :", round(frequencePopPour - margePour, 3), "-", round(frequencePopPour + margePour, 3))
print("Intervalle de fluctuation Contre :", round(frequencePopContre - margeContre, 3), "-", round(frequencePopContre + margeContre, 3))
print("Intervalle de fluctuation Sans opinion :", round(frequencePopSansOpinion - margeSansOpinion, 3), "-", round(frequencePopSansOpinion + margeSansOpinion, 3))


# Question 2 : Théorie de l'estimation (intervalles de confiance)
#L'estimation se base sur l'effectif.
print("Question 2")
print("Résultat sur le calcul d'un intervalle de confiance")
# Premier échantillon (ligne 0), converti en liste Python
premierEchantillon = list(echantillons.iloc[0])
print("Premier échantillon (Pour, Contre, Sans opinion) :", premierEchantillon)

# Taille de l'échantillon = somme de la ligne
taille = sum(premierEchantillon)
print("Taille de l'échantillon :", taille)

# Fréquences dans cet échantillon
fPour = premierEchantillon[0] / taille
fContre = premierEchantillon[1] / taille
fSansOpinion = premierEchantillon[2] / taille
print("Fréquences de l'échantillon :", round(fPour, 2), round(fContre, 2), round(fSansOpinion, 2))

# Intervalles de confiance à 95 %
margeP = zC * math.sqrt(fPour * (1 - fPour) / taille)
margeC = zC * math.sqrt(fContre * (1 - fContre) / taille)
margeS = zC * math.sqrt(fSansOpinion * (1 - fSansOpinion) / taille)
print("Intervalle de confiance Pour :", round(fPour - margeP, 3), "-", round(fPour + margeP, 3))
print("Intervalle de confiance Contre :", round(fContre - margeC, 3), "-", round(fContre + margeC, 3))
print("Intervalle de confiance Sans opinion :", round(fSansOpinion - margeS, 3), "-", round(fSansOpinion + margeS, 3))

# Question 3 : Théorie de la décision (tests d'hypothèse)
# La décision se base sur la notion de risques alpha et bêta.
# Comme à la séance précédente, l'ensemble des tests se trouve au lien : https://docs.scipy.org/doc/scipy/reference/stats.html
print("Question 3")
print("Théorie de la décision")
test1 = ouvrirUnFichier("data/Loi-normale-Test-1.csv")
test2 = ouvrirUnFichier("data/Loi-normale-Test-2.csv")

# Test de Shapiro-Wilk
statistique1, pvaleur1 = scipy.stats.shapiro(test1["Test"])
statistique2, pvaleur2 = scipy.stats.shapiro(test2["Test"])
print("Test 1 : W =", round(statistique1, 3), "; p-valeur =", pvaleur1)
print("Test 2 : W =", round(statistique2, 3), "; p-valeur =", pvaleur2)

# Indicateurs de forme pour aider à l'interprétation
print("Test 1 : moyenne =", round(test1["Test"].mean(), 2), "; médiane =", test1["Test"].median(), "; asymétrie =", round(test1["Test"].skew(), 2), "; aplatissement =", round(test1["Test"].kurt(), 2))
print("Test 2 : moyenne =", round(test2["Test"].mean(), 2), "; médiane =", test2["Test"].median(), "; asymétrie =", round(test2["Test"].skew(), 2), "; aplatissement =", round(test2["Test"].kurt(), 2))

# Question bonus
print("Question bonus")
