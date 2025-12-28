"""
Analyse avancée avec SHAP values et feature importance détaillée.
Ce module ajoute des fonctionnalités d'interprétabilité des modèles.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP n'est pas installé. Installer avec: pip install shap")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from classifiers import CLASSIFIERS
from preprocessing_v2 import DataPreprocessor

# Configuration
plt.style.use('ggplot')
sns.set(style="whitegrid")
os.makedirs('results/advanced_analysis', exist_ok=True)

def load_and_preprocess_data():
    """Charge et prétraite les données."""
    print("Chargement du dataset...")
    df = pd.read_csv('Dry_Bean_Dataset.csv')
    
    # Conversion des colonnes numériques
    for col in df.columns[:-1]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Prétraitement
    preprocessor = DataPreprocessor(scaler_type='standard')
    X_processed, y_processed = preprocessor.fit_transform(X, y)
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_processed, test_size=0.2, random_state=42, stratify=y_processed
    )
    
    return X_train, X_test, y_train, y_test, X.columns

def analyze_feature_importance_detailed(X_train, X_test, y_train, y_test, feature_names):
    """Analyse détaillée de l'importance des caractéristiques pour Random Forest."""
    print("\n" + "="*80)
    print("ANALYSE DÉTAILLÉE DE L'IMPORTANCE DES CARACTÉRISTIQUES")
    print("="*80)
    
    from classifiers.random_forest_classifier import RFClassifier
    
    # Entraîner Random Forest
    rf = RFClassifier()
    rf.train(X_train, y_train)
    
    # Obtenir l'importance des caractéristiques
    if hasattr(rf.model, 'feature_importances_'):
        importances = rf.model.feature_importances_
        
        # Créer un DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': feature_names[:len(importances)],
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Visualisation
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feature_importance_df, x='importance', y='feature', palette='viridis')
        plt.title('Importance des Caractéristiques (Random Forest)', fontsize=16, fontweight='bold')
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Caractéristique', fontsize=12)
        plt.tight_layout()
        plt.savefig('results/advanced_analysis/feature_importance_detailed.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\nTop 10 des caractéristiques les plus importantes:")
        print(feature_importance_df.head(10).to_string(index=False))
        
        # Sauvegarder
        feature_importance_df.to_csv('results/advanced_analysis/feature_importance.csv', index=False)
        
        return feature_importance_df
    else:
        print("Le modèle ne supporte pas l'importance des caractéristiques.")
        return None

def shap_analysis(X_train, X_test, y_train, y_test, feature_names):
    """Analyse SHAP pour l'interprétabilité des modèles."""
    if not SHAP_AVAILABLE:
        print("\n⚠️  SHAP n'est pas disponible. Installation requise: pip install shap")
        return
    
    print("\n" + "="*80)
    print("ANALYSE SHAP (INTERPRÉTABILITÉ DES MODÈLES)")
    print("="*80)
    
    # Utiliser Random Forest pour l'analyse SHAP (plus rapide)
    from classifiers.random_forest_classifier import RFClassifier
    
    rf = RFClassifier()
    rf.train(X_train, y_train)
    
    # Échantillonner pour accélérer (SHAP peut être lent)
    sample_size = min(100, len(X_test))
    X_test_sample = X_test.iloc[:sample_size] if isinstance(X_test, pd.DataFrame) else X_test[:sample_size]
    
    print(f"\nCalcul des valeurs SHAP sur {sample_size} échantillons...")
    print("(Cela peut prendre quelques minutes...)")
    
    try:
        # Créer l'explainer SHAP
        explainer = shap.TreeExplainer(rf.model)
        shap_values = explainer.shap_values(X_test_sample)
        
        # Visualisation summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_test_sample, feature_names=feature_names[:X_test_sample.shape[1]], 
                         show=False, plot_type="bar")
        plt.title('SHAP Summary Plot - Importance des Caractéristiques', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('results/advanced_analysis/shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Analyse SHAP terminée. Graphiques sauvegardés.")
        
    except Exception as e:
        print(f"⚠️  Erreur lors de l'analyse SHAP: {e}")
        print("Essayez d'installer shap avec: pip install shap")

def correlation_with_target(X, y, feature_names):
    """Analyse de la corrélation entre les caractéristiques et la cible."""
    print("\n" + "="*80)
    print("ANALYSE DE CORRÉLATION AVEC LA CIBLE")
    print("="*80)
    
    # Encoder la cible en numérique pour la corrélation
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Calculer les corrélations
    correlations = []
    for i, feature in enumerate(feature_names):
        if i < X.shape[1]:
            corr = np.corrcoef(X.iloc[:, i] if isinstance(X, pd.DataFrame) else X[:, i], y_encoded)[0, 1]
            correlations.append({
                'feature': feature,
                'correlation': abs(corr)
            })
    
    corr_df = pd.DataFrame(correlations).sort_values('correlation', ascending=False)
    
    # Visualisation
    plt.figure(figsize=(12, 8))
    sns.barplot(data=corr_df, x='correlation', y='feature', palette='coolwarm')
    plt.title('Corrélation Absolue avec la Cible', fontsize=16, fontweight='bold')
    plt.xlabel('Corrélation Absolue', fontsize=12)
    plt.ylabel('Caractéristique', fontsize=12)
    plt.tight_layout()
    plt.savefig('results/advanced_analysis/correlation_with_target.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nTop 10 des caractéristiques les plus corrélées avec la cible:")
    print(corr_df.head(10).to_string(index=False))
    
    corr_df.to_csv('results/advanced_analysis/correlation_with_target.csv', index=False)
    
    return corr_df

def main():
    """Fonction principale."""
    print("\n" + "="*80)
    print("  ANALYSE AVANCÉE - INTERPRÉTABILITÉ DES MODÈLES")
    print("="*80)
    
    # Charger les données
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
    
    # 1. Importance des caractéristiques détaillée
    feature_importance_df = analyze_feature_importance_detailed(
        X_train, X_test, y_train, y_test, feature_names
    )
    
    # 2. Corrélation avec la cible
    correlation_df = correlation_with_target(X_train, y_train, feature_names)
    
    # 3. Analyse SHAP (si disponible)
    if SHAP_AVAILABLE:
        shap_analysis(X_train, X_test, y_train, y_test, feature_names)
    
    print("\n" + "="*80)
    print("✓ ANALYSE AVANCÉE TERMINÉE")
    print("="*80)
    print("\n📊 Résultats sauvegardés dans 'results/advanced_analysis/'\n")

if __name__ == "__main__":
    main()

