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


def cross_validate_classifiers(X, y, cv=5):
    """
    Effectue une validation croisée sur tous les classifieurs.
    
    Args:
        X (array-like): Caractéristiques
        y (array-like): Étiquettes
        cv (int): Nombre de plis pour la validation croisée
    
    Returns:
        list: Résultats de la validation croisée
    """
    results = []
    
    # Prétraitement des données
    preprocessor = DataPreprocessor(
        scaler_type='standard',
        use_pca=False,
        balance_method=None
    )
    
    # Prétraitement des données d'entraînement
    X_processed = preprocessor.fit_transform(X)
    
    print(f"\nValidation croisée ({cv}-fold) pour tous les classifieurs")
    print("="*80)
    
    for classifier_class in CLASSIFIERS:
        print(f"\nValidation croisée pour: {classifier_class.__name__}")
        
        # Création du classifieur avec paramètres par défaut
        classifier = classifier_class()
        
        start_time = time.time()
        
        # Validation croisée
        cv_results = classifier.cross_validate(X_processed, y, cv=cv)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Stockage des résultats
        result = {
            'name': classifier.name,
            'class_name': classifier_class.__name__,
            'accuracy': cv_results['accuracy'],
            'accuracy_std': cv_results['accuracy_std'],
            'precision': cv_results['precision'],
            'precision_std': cv_results['precision_std'],
            'recall': cv_results['recall'],
            'recall_std': cv_results['recall_std'],
            'f1': cv_results['f1'],
            'f1_std': cv_results['f1_std'],
            'execution_time': execution_time
        }
        
        results.append(result)
        print(f"Accuracy (CV): {cv_results['accuracy']:.4f} ± {cv_results['accuracy_std']:.4f}")
        print(f"F1 Score (CV): {cv_results['f1']:.4f} ± {cv_results['f1_std']:.4f}")
        print(f"Temps d'exécution: {execution_time:.2f} secondes")
    
    return results


def display_cv_results(cv_results):
    """
    Affiche les résultats de la validation croisée.
    
    Args:
        cv_results (list): Résultats de la validation croisée
    """
    # Création du DataFrame de résultats
    results_df = pd.DataFrame(cv_results)
    
    # Tri par précision décroissante
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    # Sauvegarde des résultats dans un fichier CSV
    results_df.to_csv('results/cv_results.csv', index=False)
    
    # Affichage des résultats
    print("\n" + "="*80)
    print("Résumé des performances de validation croisée:")
    print("="*80)
    
    # Formatage pour un meilleur affichage
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.float_format', '{:.4f}'.format)
    
    # Sélection des colonnes pertinentes
    display_cols = ['name', 'accuracy', 'accuracy_std', 'f1', 'f1_std', 'execution_time']
    print(results_df[display_cols])
    
    # Tracé des performances des classifieurs avec barres d'erreur
    plt.figure(figsize=(12, 8))
    
    # Création du barplot
    ax = sns.barplot(x='name', y='accuracy', data=results_df, palette='viridis')
    
    # Ajout des barres d'erreur
    for i, row in results_df.iterrows():
        ax.errorbar(i, row['accuracy'], yerr=row['accuracy_std'], fmt='none', c='black', capsize=5)
    
    plt.title('Comparaison de la précision des classifieurs (Validation croisée)')
    plt.xlabel('Classifieur')
    plt.ylabel('Précision')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('results/plots/cv_comparison.png')
    
    # Comparaison des différentes métriques
    plt.figure(figsize=(14, 8))
    
    # Création du tableau pour le heatmap
    metrics_cols = ['accuracy', 'precision', 'recall', 'f1']
    heatmap_data = results_df[['name'] + metrics_cols].set_index('name')
    
    # Création du heatmap
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt='.4f', linewidths=.5)
    
    plt.title('Comparaison des métriques par classifieur (Validation croisée)')
    plt.tight_layout()
    plt.savefig('results/plots/cv_metrics_heatmap.png')
    
    # Affichage des classifieurs les plus stables (faible écart-type)
    stability_df = results_df.copy()
    stability_df['stability_score'] = 1 / (stability_df['accuracy_std'] + 0.001)  # Pour éviter division par zéro
    stability_df = stability_df.sort_values('stability_score', ascending=False)
    
    print("\n" + "="*80)
    print("Classifieurs les plus stables (faible écart-type):")
    print("="*80)
    stability_cols = ['name', 'accuracy', 'accuracy_std', 'stability_score']
    print(stability_df[stability_cols].head())
    
    # Affichage du meilleur classifieur
    best_classifier = results_df.iloc[0]
    print("\n" + "="*80)
    print(f"Meilleur classifieur en validation croisée: {best_classifier['name']}")
    print(f"Précision: {best_classifier['accuracy']:.4f} ± {best_classifier['accuracy_std']:.4f}")
    print("="*80)


def main():
    """
    Fonction principale du programme.
    """
    print("*"*80)
    print("* Validation croisée des classifieurs sur le Dry Bean Dataset *")
    print("*"*80)
    
    # Chargement des données
    X, y = load_data()
    
    # Validation croisée avec 5 plis
    cv_results = cross_validate_classifiers(X, y, cv=5)
    
    # Affichage des résultats
    display_cv_results(cv_results)
    
    print("\nAnalyse de validation croisée terminée. Résultats sauvegardés dans le dossier 'results'.")


if __name__ == "__main__":
    main() 