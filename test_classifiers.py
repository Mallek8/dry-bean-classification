import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
from sklearn.model_selection import train_test_split
import warnings

# Import des modules personnalisés
from preprocessing_v2 import DataPreprocessor
from classifiers import CLASSIFIERS

# Configuration
warnings.filterwarnings('ignore')
np.random.seed(42)
plt.style.use('ggplot')
sns.set(style="whitegrid")

# Créer des dossiers pour les résultats s'ils n'existent pas
os.makedirs('results', exist_ok=True)
os.makedirs('results/plots', exist_ok=True)


def load_data():
    """
    Charge et prépare les données.
    
    Returns:
        tuple: (X, y) - Caractéristiques et étiquettes
    """
    print("Chargement du dataset Dry Bean Dataset...")
    
    df = pd.read_csv('Dry_Bean_Dataset.csv')
    
    # Conversion des colonnes numériques en float
    for col in df.columns[:-1]:  # Toutes les colonnes sauf la dernière (Class)
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"Dataset chargé: {df.shape[0]} échantillons, {df.shape[1]-1} caractéristiques")
    
    # Séparation des caractéristiques et des étiquettes
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    return X, y


def test_classifiers(X_train, X_test, y_train, y_test):
    """
    Teste tous les classifieurs avec leurs paramètres par défaut.
    
    Args:
        X_train (array-like): Caractéristiques d'entraînement
        X_test (array-like): Caractéristiques de test
        y_train (array-like): Étiquettes d'entraînement
        y_test (array-like): Étiquettes de test
    
    Returns:
        list: Résultats des classifieurs
    """
    results = []
    
    # Prétraitement des données
    preprocessor = DataPreprocessor(
        scaler_type='standard',
        use_pca=False,
        balance_method=None
    )
    
    # Prétraitement des données d'entraînement
    X_train_processed = preprocessor.fit_transform(X_train)
    y_train_processed = y_train
    
    # Prétraitement des données de test
    X_test_processed = preprocessor.transform(X_test)
    
    print("\nTest des classifieurs avec paramètres par défaut")
    print("="*80)
    
    for classifier_class in CLASSIFIERS:
        print(f"\nÉvaluation de: {classifier_class.__name__}")
        
        # Création et entraînement du classifieur avec paramètres par défaut
        classifier = classifier_class()
        
        start_time = time.time()
        
        # Entraînement
        classifier.train(X_train_processed, y_train_processed)
        
        # Évaluation sur l'ensemble de test
        test_results = classifier.evaluate(X_test_processed, y_test)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Stockage des résultats
        result = {
            'name': classifier.name,
            'class_name': classifier_class.__name__,
            'accuracy': test_results['accuracy'],
            'precision': test_results['precision'],
            'recall': test_results['recall'],
            'f1': test_results['f1'],
            'execution_time': execution_time
        }
        
        results.append(result)
        print(f"Accuracy: {test_results['accuracy']:.4f}")
        print(f"Temps d'exécution: {execution_time:.2f} secondes")
    
    return results


def display_results(results):
    """
    Affiche les résultats des classifieurs.
    
    Args:
        results (list): Liste des résultats des classifieurs
    """
    # Création du DataFrame de résultats
    results_df = pd.DataFrame(results)
    
    # Tri par précision décroissante
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    # Sauvegarde des résultats dans un fichier CSV
    results_df.to_csv('results/initial_classifier_results.csv', index=False)
    
    # Affichage des résultats
    print("\n" + "="*80)
    print("Résumé des performances des classifieurs:")
    print("="*80)
    
    # Formatage pour un meilleur affichage
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.float_format', '{:.4f}'.format)
    
    print(results_df)
    
    # Tracé des performances des classifieurs
    plt.figure(figsize=(12, 8))
    
    # Barplot de précision
    sns.barplot(x='name', y='accuracy', data=results_df, palette='viridis')
    
    plt.title('Comparaison de la précision des classifieurs')
    plt.xlabel('Classifieur')
    plt.ylabel('Précision')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('results/plots/initial_classifier_comparison.png')
    
    # Comparaison des métriques pour chaque classifieur
    plt.figure(figsize=(14, 10))
    
    # Préparation des données pour le graphique
    metrics_df = results_df.melt(
        id_vars=['name'],
        value_vars=['accuracy', 'precision', 'recall', 'f1'],
        var_name='Métrique',
        value_name='Valeur'
    )
    
    # Création du barplot groupé
    sns.barplot(x='name', y='Valeur', hue='Métrique', data=metrics_df, palette='Set2')
    
    plt.title('Comparaison des métriques par classifieur')
    plt.xlabel('Classifieur')
    plt.ylabel('Valeur')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Métrique')
    plt.tight_layout()
    plt.savefig('results/plots/initial_metrics_comparison.png')
    
    # Affichage du meilleur classifieur
    best_classifier = results_df.iloc[0]
    print("\n" + "="*80)
    print(f"Meilleur classifieur: {best_classifier['name']}")
    print(f"Précision: {best_classifier['accuracy']:.4f}")
    print("="*80)


def main():
    """
    Fonction principale du programme.
    """
    print("*"*80)
    print("* Test initial des classifieurs sur le Dry Bean Dataset *")
    print("*"*80)
    
    # Chargement des données
    X, y = load_data()
    
    # Division en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Ensemble d'entraînement: {X_train.shape[0]} échantillons")
    print(f"Ensemble de test: {X_test.shape[0]} échantillons")
    
    # Test des classifieurs
    results = test_classifiers(X_train, X_test, y_train, y_test)
    
    # Affichage des résultats
    display_results(results)
    
    print("\nAnalyse terminée. Résultats sauvegardés dans le dossier 'results'.")


if __name__ == "__main__":
    main() 