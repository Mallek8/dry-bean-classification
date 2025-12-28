import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Mode non-interactif
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
from sklearn.model_selection import train_test_split
import warnings

# Désactiver les warnings de convergence spécifiques
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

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

# Liste des 5 meilleurs classifieurs selon la validation croisée
TOP_CLASSIFIERS = [
    'PerceptronClassifier',
    'SVMClassifier',
    'KNNClassifier',
    'LRClassifier',
]

# Configurations spécifiques pour corriger les problèmes
CLASSIFIER_CONFIG_FIXES = {
    'LRClassifier': {'max_iter': 1000},  # Augmenter max_iter pour la convergence
    'MLPNetClassifier': {'max_iter': 1000}  # Augmenter max_iter pour la convergence du MLP
}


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


def optimize_hyperparameters(X_train, X_test, y_train, y_test):
    """
    Optimise les hyperparamètres des 5 meilleurs classifieurs.
    
    Args:
        X_train (array-like): Caractéristiques d'entraînement
        X_test (array-like): Caractéristiques de test
        y_train (array-like): Étiquettes d'entraînement
        y_test (array-like): Étiquettes de test
    
    Returns:
        list: Résultats de l'optimisation
    """
    results = []
    
    # Prétraitement des données
    preprocessor = DataPreprocessor(
        scaler_type='standard',
        use_pca=False,
        balance_method=None
    )
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    print("\nOptimisation des hyperparamètres pour les 5 meilleurs classifieurs")
    print("="*80)
    
    for classifier_class in CLASSIFIERS:
        # Ne traiter que les 5 meilleurs classifieurs
        if classifier_class.__name__ not in TOP_CLASSIFIERS:
            continue
            
        print(f"\nOptimisation pour: {classifier_class.__name__}")
        
        # Création du classifieur avec corrections éventuelles
        classifier = classifier_class()
        
        # Appliquer les corrections spécifiques au classifieur si nécessaire
        if classifier_class.__name__ in CLASSIFIER_CONFIG_FIXES:
            for param, value in CLASSIFIER_CONFIG_FIXES[classifier_class.__name__].items():
                if hasattr(classifier, param):
                    setattr(classifier, param, value)
                    print(f"Paramètre corrigé: {param}={value}")
        
        start_time = time.time()
        
        # Optimisation des hyperparamètres
        try:
            best_params = classifier.optimize_hyperparameters(X_train_processed, y_train, cv=5)
            
            # Entraînement avec les meilleurs hyperparamètres
            classifier.train(X_train_processed, y_train)
            
            # Évaluation sur l'ensemble de test
            test_results = classifier.evaluate(X_test_processed, y_test)
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            # Génération des visualisations
            try:
                classifier.plot_confusion_matrix(
                    X_test_processed, y_test,
                    save_path=f"results/plots/confusion_matrix_{classifier_class.__name__}_optimized.png"
                )
            except Exception as e:
                print(f"Erreur lors de la génération de la matrice de confusion: {e}")
            
            try:
                classifier.plot_roc_curve(
                    X_test_processed, y_test,
                    save_path=f"results/plots/roc_curve_{classifier_class.__name__}_optimized.png"
                )
            except Exception as e:
                print(f"Impossible de tracer la courbe ROC: {e}")
            
            # Stockage des résultats
            result = {
                'name': classifier.name,
                'class_name': classifier_class.__name__,
                'accuracy': test_results['accuracy'],
                'precision': test_results['precision'],
                'recall': test_results['recall'],
                'f1': test_results['f1'],
                'best_params': best_params,
                'execution_time': execution_time
            }
            
            results.append(result)
            print(f"Accuracy avec hyperparamètres optimisés: {test_results['accuracy']:.4f}")
            print(f"Meilleurs hyperparamètres: {best_params}")
            print(f"Temps d'exécution: {execution_time:.2f} secondes")
        
        except Exception as e:
            print(f"ERREUR pour {classifier_class.__name__}: {e}")
    
    return results


def compare_optimized_results(results):
    """
    Compare les résultats des classifieurs après optimisation.
    
    Args:
        results (list): Résultats des classifieurs optimisés
    """
    # Vérifier si les résultats sont vides
    if not results:
        print("Aucun résultat d'optimisation disponible.")
        return
    
    # Création du DataFrame de résultats
    results_df = pd.DataFrame(results)
    
    # Tri par précision décroissante
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    # Sauvegarde des résultats dans un fichier CSV
    results_df.to_csv('results/optimized_classifier_results.csv', index=False)
    
    # Affichage des résultats
    print("\n" + "="*80)
    print("Résumé des performances après optimisation des hyperparamètres:")
    print("="*80)
    
    # Formatage pour un meilleur affichage
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.float_format', '{:.4f}'.format)
    
    # Sélection des colonnes à afficher
    display_cols = ['name', 'accuracy', 'precision', 'recall', 'f1', 'execution_time']
    print(results_df[display_cols])
    
    # Tracé des performances des classifieurs
    plt.figure(figsize=(12, 8))
    
    # Barplot de précision
    sns.barplot(x='name', y='accuracy', data=results_df, palette='viridis')
    
    plt.title('Comparaison de la précision des classifieurs optimisés')
    plt.xlabel('Classifieur')
    plt.ylabel('Précision')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('results/plots/optimized_classifier_comparison.png')
    plt.close()  # Fermer la figure pour éviter les fuites de mémoire
    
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
    
    plt.title('Comparaison des métriques par classifieur optimisé')
    plt.xlabel('Classifieur')
    plt.ylabel('Valeur')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Métrique')
    plt.tight_layout()
    plt.savefig('results/plots/optimized_metrics_comparison.png')
    plt.close()  # Fermer la figure pour éviter les fuites de mémoire
    
    # Affichage du meilleur classifieur
    best_classifier = results_df.iloc[0]
    print("\n" + "="*80)
    print(f"Meilleur classifieur après optimisation: {best_classifier['name']}")
    print(f"Précision: {best_classifier['accuracy']:.4f}")
    print(f"Meilleurs paramètres: {best_classifier['best_params']}")
    print("="*80)


def get_initial_results():
    """
    Récupère les résultats initiaux des classifieurs pour comparaison.
    
    Returns:
        DataFrame: Résultats initiaux des classifieurs
    """
    try:
        initial_results = pd.read_csv('results/initial_classifier_results.csv')
        return initial_results
    except FileNotFoundError:
        print("Fichier de résultats initiaux non trouvé. Impossible de faire la comparaison.")
        return None


def compare_before_after(initial_results, optimized_results):
    """
    Compare les performances avant et après optimisation des hyperparamètres.
    
    Args:
        initial_results (DataFrame): Résultats initiaux
        optimized_results (DataFrame): Résultats après optimisation
    """
    if initial_results is None or optimized_results.empty:
        print("Données insuffisantes pour la comparaison avant/après.")
        return
    
    # Joindre les dataframes sur class_name
    try:
        comparison = pd.merge(
            initial_results[['class_name', 'accuracy', 'f1']], 
            optimized_results[['class_name', 'accuracy', 'f1']], 
            on='class_name', 
            suffixes=('_initial', '_optimized')
        )
        
        # Calculer l'amélioration
        comparison['accuracy_improvement'] = comparison['accuracy_optimized'] - comparison['accuracy_initial']
        comparison['f1_improvement'] = comparison['f1_optimized'] - comparison['f1_initial']
        
        # Joindre les noms pour l'affichage
        name_mapping = dict(zip(optimized_results['class_name'], optimized_results['name']))
        comparison['name'] = comparison['class_name'].map(name_mapping)
        
        # Trier par amélioration d'accuracy
        comparison = comparison.sort_values('accuracy_improvement', ascending=False)
        
        # Sauvegarder les résultats
        comparison.to_csv('results/optimization_improvement.csv', index=False)
        
        # Afficher les résultats
        print("\n" + "="*80)
        print("Amélioration des performances après optimisation:")
        print("="*80)
        
        display_cols = ['name', 'accuracy_initial', 'accuracy_optimized', 'accuracy_improvement',
                      'f1_initial', 'f1_optimized', 'f1_improvement']
        print(comparison[display_cols])
        
        # Visualisation de l'amélioration
        plt.figure(figsize=(12, 8))
        
        # Préparer les données pour le graphique
        improvement_data = pd.melt(
            comparison,
            id_vars=['name'],
            value_vars=['accuracy_improvement', 'f1_improvement'],
            var_name='Métrique',
            value_name='Amélioration'
        )
        
        # Barplot de l'amélioration
        sns.barplot(x='name', y='Amélioration', hue='Métrique', data=improvement_data, palette='Set1')
        
        plt.title('Amélioration des performances après optimisation')
        plt.xlabel('Classifieur')
        plt.ylabel('Amélioration')
        plt.axhline(y=0, color='gray', linestyle='--')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('results/plots/optimization_improvement.png')
        plt.close()  # Fermer la figure pour éviter les fuites de mémoire
        
        # Classifieur avec la plus grande amélioration
        if not comparison.empty:
            best_improvement = comparison.iloc[0]
            print("\n" + "="*80)
            print(f"Classifieur avec la plus grande amélioration: {best_improvement['name']}")
            print(f"Amélioration de l'accuracy: {best_improvement['accuracy_improvement']:.4f}")
            print(f"Amélioration du F1 Score: {best_improvement['f1_improvement']:.4f}")
            print("="*80)
    except Exception as e:
        print(f"Erreur lors de la comparaison avant/après: {e}")


def main():
    """
    Fonction principale du programme.
    """
    print("*"*80)
    print("* Optimisation des hyperparamètres pour les meilleurs classifieurs *")
    print("*"*80)
    
    # Chargement des données
    X, y = load_data()
    
    # Division en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Ensemble d'entraînement: {X_train.shape[0]} échantillons")
    print(f"Ensemble de test: {X_test.shape[0]} échantillons")
    
    # Optimisation des hyperparamètres
    optimized_results = optimize_hyperparameters(X_train, X_test, y_train, y_test)
    
    # Comparaison des résultats optimisés
    compare_optimized_results(optimized_results)
    
    # Récupération des résultats initiaux pour comparaison
    initial_results = get_initial_results()
    
    # Comparaison avant/après optimisation
    compare_before_after(initial_results, pd.DataFrame(optimized_results))
    
    print("\nOptimisation des hyperparamètres terminée. Résultats sauvegardés dans le dossier 'results'.")


if __name__ == "__main__":
    main() 