import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns
from classifiers import CLASSIFIERS
import os

def load_and_preprocess_data():
    """Charge et prétraite les données."""
    print("\n" + "="*50)
    print("CHARGEMENT ET PRÉTRAITEMENT DES DONNÉES")
    print("="*50)
    
    print("\nChargement du dataset...")
    data = pd.read_csv('Dry_Bean_Dataset.csv')
    print(f"Dimensions initiales du dataset: {data.shape}")
    print("\nAperçu des données:")
    print(data.head())
    
    X = data.drop('Class', axis=1)
    y = data['Class']
    
    print("\nPrétraitement des données...")
    # Imputation des valeurs manquantes
    imputer = SimpleImputer(strategy='mean')
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    print("Imputation des valeurs manquantes terminée")
    
    # Normalisation des données
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    print("Normalisation des données terminée")
    
    # Division en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nDimensions des ensembles:")
    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test

def calibrate_probabilities(X_train, X_test, y_train, y_test):
    """Calibre les probabilités des classifieurs."""
    print("\n" + "="*50)
    print("CALIBRATION DES PROBABILITÉS")
    print("="*50)
    
    calibration_results = {}
    
    # Créer le dossier results s'il n'existe pas
    os.makedirs('results/calibration', exist_ok=True)
    
    for clf_class in CLASSIFIERS:
        print(f"\nCalibration de {clf_class.__name__}...")
        clf = clf_class()
        clf.build_model()
        
        # Calibrer le classifieur
        calibrated_clf = CalibratedClassifierCV(clf.model, cv=5, method='sigmoid')
        calibrated_clf.fit(X_train, y_train)
        
        # Évaluer les performances
        y_pred = calibrated_clf.predict(X_test)
        y_pred_proba = calibrated_clf.predict_proba(X_test)
        
        # Sauvegarder les résultats
        calibration_results[clf.__class__.__name__] = {
            'report': classification_report(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'probabilities': y_pred_proba
        }
        
        print(f"\nRésultats pour {clf.__class__.__name__}:")
        print(calibration_results[clf.__class__.__name__]['report'])
        
        # Visualiser la matrice de confusion
        plt.figure(figsize=(10, 8))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f'Matrice de confusion - {clf.__class__.__name__} (Calibré)')
        plt.xlabel('Prédictions')
        plt.ylabel('Valeurs réelles')
        plt.tight_layout()
        plt.savefig(f'results/calibration/confusion_matrix_{clf.__class__.__name__}.png')
        plt.close()
        print(f"Matrice de confusion sauvegardée dans results/calibration/confusion_matrix_{clf.__class__.__name__}.png")
    
    return calibration_results

def ensemble_methods(X_train, X_test, y_train, y_test):
    """Implémente les méthodes d'ensemble (voting et stacking)."""
    print("\n" + "="*50)
    print("MÉTHODES D'ENSEMBLE")
    print("="*50)
    
    ensemble_results = {}
    
    # Créer le dossier results s'il n'existe pas
    os.makedirs('results/ensemble', exist_ok=True)
    
    # Préparer les classifieurs pour l'ensemble
    print("\nPréparation des classifieurs pour l'ensemble...")
    classifiers = []
    for clf_class in CLASSIFIERS:
        clf = clf_class()
        clf.build_model()
        # Vérifier si le classifieur a predict_proba
        if hasattr(clf.model, 'predict_proba'):
            classifiers.append((clf.__class__.__name__, clf.model))
            print(f"- {clf.__class__.__name__} ajouté à l'ensemble")
    
    # 1. Voting Classifier
    print("\nTest du Voting Classifier...")
    voting_clf = VotingClassifier(estimators=classifiers, voting='soft')
    voting_clf.fit(X_train, y_train)
    
    # Évaluer le voting classifier
    y_pred = voting_clf.predict(X_test)
    ensemble_results['voting'] = {
        'report': classification_report(y_test, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    print("\nRésultats du Voting Classifier:")
    print(ensemble_results['voting']['report'])
    
    # Visualiser la matrice de confusion pour le voting
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title('Matrice de confusion - Voting Classifier')
    plt.xlabel('Prédictions')
    plt.ylabel('Valeurs réelles')
    plt.tight_layout()
    plt.savefig('results/ensemble/confusion_matrix_voting.png')
    plt.close()
    print("Matrice de confusion du Voting Classifier sauvegardée")
    
    # 2. Stacking Classifier
    print("\nTest du Stacking Classifier...")
    # Utiliser les 3 meilleurs classifieurs comme base
    base_classifiers = classifiers[:3]
    print("\nClassifieurs de base utilisés:")
    for name, _ in base_classifiers:
        print(f"- {name}")
    
    # Utiliser Logistic Regression comme meta-classifieur avec plus d'itérations
    final_estimator = LogisticRegression(max_iter=5000)
    
    stacking_clf = StackingClassifier(
        estimators=base_classifiers,
        final_estimator=final_estimator,
        cv=5,
        stack_method='predict_proba'
    )
    stacking_clf.fit(X_train, y_train)
    
    # Évaluer le stacking classifier
    y_pred = stacking_clf.predict(X_test)
    ensemble_results['stacking'] = {
        'report': classification_report(y_test, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    print("\nRésultats du Stacking Classifier:")
    print(ensemble_results['stacking']['report'])
    
    # Visualiser la matrice de confusion pour le stacking
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title('Matrice de confusion - Stacking Classifier')
    plt.xlabel('Prédictions')
    plt.ylabel('Valeurs réelles')
    plt.tight_layout()
    plt.savefig('results/ensemble/confusion_matrix_stacking.png')
    plt.close()
    print("Matrice de confusion du Stacking Classifier sauvegardée")
    
    return ensemble_results

def analyze_classification_errors(X_train, X_test, y_train, y_test):
    """Analyse les erreurs de classification."""
    print("\n" + "="*50)
    print("ANALYSE DES ERREURS DE CLASSIFICATION")
    print("="*50)
    
    error_analysis = {}
    
    # Créer le dossier results s'il n'existe pas
    os.makedirs('results/error_analysis', exist_ok=True)
    
    print("\nAnalyse des erreurs par classifieur:")
    for clf_class in CLASSIFIERS:
        print(f"\nAnalyse de {clf_class.__name__}...")
        clf = clf_class()
        clf.build_model()
        clf.model.fit(X_train, y_train)
        
        # Obtenir les prédictions
        y_pred = clf.model.predict(X_test)
        
        # Identifier les erreurs
        errors = y_pred != y_test
        
        # Analyser les caractéristiques des erreurs
        error_features = X_test[errors]
        error_labels = y_test[errors]
        error_predictions = y_pred[errors]
        
        # Calculer les statistiques des erreurs
        error_analysis[clf.__class__.__name__] = {
            'error_rate': np.mean(errors),
            'error_features': error_features,
            'error_labels': error_labels,
            'error_predictions': error_predictions
        }
        
        print(f"Taux d'erreur: {error_analysis[clf.__class__.__name__]['error_rate']:.4f}")
        print(f"Nombre total d'erreurs: {np.sum(errors)}")
        
        # Visualiser la distribution des erreurs par classe
        plt.figure(figsize=(10, 6))
        error_by_class = pd.crosstab(error_labels, error_predictions)
        sns.heatmap(error_by_class, annot=True, fmt='d', cmap='Reds')
        plt.title(f'Distribution des erreurs par classe - {clf.__class__.__name__}')
        plt.xlabel('Prédictions erronées')
        plt.ylabel('Classes réelles')
        plt.tight_layout()
        plt.savefig(f'results/error_analysis/error_distribution_{clf.__class__.__name__}.png')
        plt.close()
        print(f"Visualisation des erreurs sauvegardée dans results/error_analysis/error_distribution_{clf.__class__.__name__}.png")
    
    return error_analysis

def main():
    print("\n" + "="*50)
    print("DÉBUT DE L'ANALYSE POST-TRAITEMENT")
    print("="*50)
    
    # Charger et prétraiter les données
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # 1. Calibration des probabilités
    calibration_results = calibrate_probabilities(X_train, X_test, y_train, y_test)
    
    # 2. Méthodes d'ensemble
    ensemble_results = ensemble_methods(X_train, X_test, y_train, y_test)
    
    # 3. Analyse des erreurs
    error_analysis = analyze_classification_errors(X_train, X_test, y_train, y_test)
    
    print("\n" + "="*50)
    print("RÉSUMÉ DES RÉSULTATS")
    print("="*50)
    
    print("\nMeilleurs classifieurs par taux d'erreur:")
    sorted_errors = sorted(
        [(name, analysis['error_rate']) for name, analysis in error_analysis.items()],
        key=lambda x: x[1]
    )
    for name, error_rate in sorted_errors:
        print(f"{name}: {error_rate:.4f}")
    
    print("\n" + "="*50)
    print("FIN DE L'ANALYSE")
    print("="*50)

if __name__ == "__main__":
    main() 