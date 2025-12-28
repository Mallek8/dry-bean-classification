import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Configuration des visualisations
plt.style.use('ggplot')
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Chargement des données
print("Chargement du dataset Dry Bean Dataset...")
df = pd.read_csv('Dry_Bean_Dataset.csv')

# Conversion des colonnes numériques en float
for col in df.columns[:-1]:  # Toutes les colonnes sauf la dernière (Class)
    df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"\n Dimensions du dataset:")
print(f"Nombre d'échantillons: {df.shape[0]}")
print(f"Nombre de caractéristiques: {df.shape[1]-1}")  # -1 pour exclure la colonne Class

# Affichage des premières lignes pour comprendre la structure
print("\n Aperçu des premières lignes:")
print(df.head())

# Information sur les types de données
print("\n Types de données:")
print(df.dtypes)

# Vérification des valeurs manquantes
print("\n Vérification des valeurs manquantes:")
missing_values = df.isnull().sum()
print(missing_values)
print(f"Pourcentage total de valeurs manquantes: {df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.4f}%")

# Distribution des classes
print("\n Distribution des classes:")
class_distribution = df['Class'].value_counts()
print(class_distribution)
print("\nPourcentage par classe:")
print((class_distribution / len(df) * 100).round(2))

# Visualisation de la distribution des classes
plt.figure(figsize=(10, 6))
sns.countplot(x='Class', data=df, order=df['Class'].value_counts().index)
plt.title('Distribution des classes de haricots')
plt.xticks(rotation=45)
plt.ylabel('Nombre d\'échantillons')
plt.savefig('class_distribution.png')
plt.close()

# Statistiques descriptives
print("\n Statistiques descriptives des caractéristiques numériques:")
print(df.describe())

# Corrélation entre les caractéristiques
print("\n Matrice de corrélation entre les caractéristiques:")
correlation_matrix = df.drop('Class', axis=1).corr()

# Deuxième visualisation: matrice avec annotations numériques
plt.figure(figsize=(20, 16))  # Taille augmentée pour meilleure lisibilité
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', annot_kws={"size": 8})
plt.title('Matrice de corrélation entre les caractéristiques')
plt.savefig('correlation_matrix.png')
plt.close()

# Affichage des caractéristiques les plus corrélées (en valeur absolue > 0.8)
high_correlations = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i):
        if abs(correlation_matrix.iloc[i, j]) > 0.8:
            high_correlations.append((correlation_matrix.columns[i], correlation_matrix.columns[j], correlation_matrix.iloc[i, j]))

print("\n8. Caractéristiques fortement corrélées (|r| > 0.8):")
for feat1, feat2, corr in sorted(high_correlations, key=lambda x: abs(x[2]), reverse=True):
    print(f"{feat1} - {feat2}: {corr:.4f}")

# Visualisation de la distribution des caractéristiques par classe
print("\n9. Génération des visualisations pour les distributions des caractéristiques...")

# Sélection de quelques caractéristiques intéressantes pour les visualisations
features_to_plot = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'AspectRation', 'Compactness']

# Boxplots pour comparer les distributions par classe
for feature in features_to_plot:
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='Class', y=feature, data=df)
    plt.title(f'Distribution de {feature} par classe')
    plt.xticks(rotation=45)
    plt.savefig(f'boxplot_{feature}.png')
    plt.close()

# Visualisation des paires de caractéristiques
print("\n10. Visualisation des paires de caractéristiques...")
sns.pairplot(df.sample(1000), hue='Class', vars=features_to_plot[:4], height=2.5)
plt.savefig('pairplot.png')
plt.close()

# Préparation des données pour la modélisation
print("\n11. Préparation des données pour la modélisation future:")
X = df.drop('Class', axis=1)
y = df['Class']

# Division en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Taille de l'ensemble d'entraînement: {X_train.shape[0]} échantillons")
print(f"Taille de l'ensemble de test: {X_test.shape[0]} échantillons")

# Sauvegarde des ensembles d'entraînement et de test
train_data = pd.concat([X_train, y_train], axis=1)
test_data = pd.concat([X_test, y_test], axis=1)

print("\nAnalyse exploratoire des données terminée. Visualisations enregistrées dans le répertoire courant.") 