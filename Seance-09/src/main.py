#coding:utf8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
import scipy
import scipy.stats
import math

def ouvrirUnFichier(nom):
    with open(nom, "r", encoding = "utf-8") as fichier:
        contenu = pd.read_csv(fichier)
    return contenu

# Question 1
print("Question 1")
temperature = ouvrirUnFichier("data/temperature.csv")
print(temperature.head())

# Question 1 - Premier tiret
print("Question 1 - Premier tiret")
variables = ["Température_en_janvier", "Latitude", "Longitude", "Altitude"]
print(temperature[variables].corr())

# Question 1 - Deuxième tiret
print("Question 1 - Deuxième tiret")
print(temperature[variables].describe())

# Question 1 - Troisième tiret
print("Question 1 - Troisième tiret")
villes = temperature["Ville"]
y = temperature["Température_en_janvier"]
X = temperature[["Latitude", "Longitude", "Altitude"]]
print("Nombre de villes :", len(villes))
print("Variable à expliquer (y) : Température_en_janvier")
print("Variables explicatives (X) :", list(X.columns))

# Question 1 - Quatrième tiret
print("Question 1 - Quatrième tiret")
Xconstante = sm.add_constant(X)
modele = sm.OLS(y, Xconstante)
resultat = modele.fit()
print("Régression calculée sur", int(resultat.nobs), "villes")

# Question 1 - Cinquième tiret
print("Question 1 - Cinquième tiret")
print("Coefficients (paramètres) :")
print(resultat.params)
print("Coefficient de détermination R² :", round(resultat.rsquared, 4))
print("R² ajusté :", round(resultat.rsquared_adj, 4))
print("p-values :")
print(resultat.pvalues)
print("Résumé de la régression :")
print(resultat.summary())

# Question 1 - Sixième tiret
print("Question 1 - Sixième tiret")
regressionSklearn = LinearRegression()
regressionSklearn.fit(X, y)
print("Coefficients (coef_) :", regressionSklearn.coef_)
print("Constante (intercept_) :", regressionSklearn.intercept_)
print("R² (Scikit-Learn) :", round(regressionSklearn.score(X, y), 4))

# Question 1 - Septième tiret
print("Question 1 - Septième tiret")

# Question 2
print("Question 2")
geomarketing = ouvrirUnFichier("data/geomarketing.csv")
print("Nombre de magasins :", len(geomarketing))
print("Nombre de colonnes :", len(geomarketing.columns))

# Question 2 - Premier tiret
print("Question 2 - Premier tiret")
variablesACP = ["surface_totale", "potentiel_Z20", "nb_primaire_Z10", "nb_primaire_Z20", "nb_gsa_Z10", "nb_pharmacie_Z5", "nb_conc2_Z10", "nb_conc2_Z20", "P10_POP_Z15", "P10_MEN_Z10"]
print("Variables retenues par l'A.C.P. :", variablesACP)
print("Nombre de variables explicatives :", len(variablesACP))

# Question 2 - Deuxième tiret
print("Question 2 - Deuxième tiret")
yCA = geomarketing["ca"]
XCA = geomarketing[variablesACP]
print(yCA.describe())

# Question 2 - Troisième tiret
print("Question 2 - Troisième tiret")
XCAconstante = sm.add_constant(XCA)
resultatCA = sm.OLS(yCA, XCAconstante).fit()
print("Coefficients (paramètres) :")
print(resultatCA.params)
print("Coefficient de détermination R² :", round(resultatCA.rsquared, 4))
print("R² ajusté :", round(resultatCA.rsquared_adj, 4))
print("p-values :")
print(resultatCA.pvalues)
print("Résumé de la régression :")
print(resultatCA.summary())

# Question 2 - Quatrième tiret
print("Question 2 - Quatrième tiret")

# Bonus
print("Bonus")
XTout = geomarketing.drop(columns=["enseigne", "ca"])
print("Nombre de variables explicatives (toutes) :", len(XTout.columns))
resultatTout = sm.OLS(yCA, sm.add_constant(XTout)).fit()
print(resultatTout.summary())

print("Comparaison des deux modèles :")
print("                     A.C.P. (10 var.)   Toutes (66 var.)")
print("R²                  ", round(resultatCA.rsquared, 4), "            ", round(resultatTout.rsquared, 4))
print("R² ajusté           ", round(resultatCA.rsquared_adj, 4), "            ", round(resultatTout.rsquared_adj, 4))
print("p-valeur du test F  ", round(resultatCA.f_pvalue, 4), "            ", round(resultatTout.f_pvalue, 4))
print("AIC                 ", round(resultatCA.aic, 1), "          ", round(resultatTout.aic, 1))
print("BIC                 ", round(resultatCA.bic, 1), "          ", round(resultatTout.bic, 1))

significatives = resultatTout.pvalues[resultatTout.pvalues < 0.05]
print("Variables significatives au seuil de 5 % (modèle complet) :")
print(significatives)