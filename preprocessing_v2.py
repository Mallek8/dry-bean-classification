import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

class DataPreprocessor:
    """Classe pour gérer les différentes techniques de prétraitement des données."""
    
    def __init__(self, scaler_type='standard', feature_selection='all', 
                 correlation_threshold=0.80, use_pca=False, n_components=None, 
                 balance_method=None, n_features=None):
        """
        Initialise le préprocesseur.
        
        Args:
            scaler_type (str): Type de normalisation ('standard', 'minmax', 'robust')
            feature_selection (str): Méthode de sélection des features ('all', 'correlation')
            correlation_threshold (float): Seuil de corrélation pour la sélection
            use_pca (bool): Utiliser PCA
            n_components (int): Nombre de composantes pour PCA
            balance_method (str): Méthode de rééquilibrage ('smote', 'undersampling', 'smote_tomek')
            n_features (int): Nombre de features à sélectionner
        """
        self.scaler_type = scaler_type
        self.feature_selection = feature_selection
        self.correlation_threshold = correlation_threshold
        self.use_pca = use_pca
        self.n_components = n_components
        self.balance_method = balance_method
        self.n_features = n_features
        
        # Initialisation des scalers
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError("Type de normalisation non supporté")
        
        # Initialisation de PCA
        if use_pca:
            self.pca = PCA(n_components=n_components)
        else:
            self.pca = None
            
        # Initialisation de la sélection de features
        if feature_selection == 'correlation':
            self.feature_selector = SelectKBest(score_func=f_classif, k=n_features)
        else:
            self.feature_selector = None
            
        # Initialisation de l'imputer
        self.imputer = SimpleImputer(strategy='mean')
        
    def fit_transform(self, X, y=None):
        """
        Applique le prétraitement aux données.
        
        Args:
            X (array-like): Données d'entrée
            y (array-like): Labels (optionnel)
            
        Returns:
            tuple: (X_processed, y_processed) si y est fourni, sinon X_processed
        """
        # Conversion en DataFrame si nécessaire
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        # Sauvegarde des noms de colonnes
        column_names = X.columns
            
        # Gestion des valeurs manquantes
        X = self.imputer.fit_transform(X)
        X = pd.DataFrame(X, columns=column_names)
        
        # Sélection des caractéristiques
        if self.feature_selection == 'correlation':
            X = self.select_uncorrelated_features(X)
            
        # Normalisation
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # PCA
        if self.use_pca and self.pca:
            X_scaled = self.pca.fit_transform(X_scaled)
            X_scaled = pd.DataFrame(X_scaled, 
                                  columns=[f'PC{i+1}' for i in range(X_scaled.shape[1])])
            
        # Sélection de features
        if self.feature_selector and y is not None:
            X_scaled = self.feature_selector.fit_transform(X_scaled, y)
            X_scaled = pd.DataFrame(X_scaled, 
                                  columns=[f'Feature{i+1}' for i in range(X_scaled.shape[1])])
            
        if y is not None:
            return X_scaled, y
        return X_scaled
    
    def transform(self, X):
        """
        Applique le prétraitement aux nouvelles données.
        
        Args:
            X (array-like): Données d'entrée
            
        Returns:
            array-like: Données prétraitées
        """
        # Conversion en DataFrame si nécessaire
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
            
        # Sauvegarde des noms de colonnes
        column_names = X.columns
            
        # Gestion des valeurs manquantes
        X = self.imputer.transform(X)
        X = pd.DataFrame(X, columns=column_names)
        
        # Sélection des caractéristiques
        if self.feature_selection == 'correlation':
            X = self.select_uncorrelated_features(X)
            
        # Normalisation
        X_scaled = self.scaler.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # PCA
        if self.use_pca and self.pca:
            X_scaled = self.pca.transform(X_scaled)
            X_scaled = pd.DataFrame(X_scaled, 
                                  columns=[f'PC{i+1}' for i in range(X_scaled.shape[1])])
            
        return X_scaled
    
    def select_uncorrelated_features(self, X):
        """
        Sélectionne les features non corrélées.
        
        Args:
            X (pd.DataFrame): Données d'entrée
            
        Returns:
            pd.DataFrame: Données avec features sélectionnées
        """
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Trouver les features à supprimer
        to_drop = [column for column in upper.columns 
                  if any(upper[column] > self.correlation_threshold)]
        
        return X.drop(columns=to_drop)
    
    def plot_pca_explained_variance(self, X):
        """Visualise la variance expliquée par les composantes principales."""
        if not self.pca:
            self.pca = PCA()
            
        self.pca.fit(X)
        explained_variance_ratio = self.pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(explained_variance_ratio) + 1), 
                cumulative_variance, 'bo-')
        plt.xlabel('Nombre de composantes')
        plt.ylabel('Variance expliquée cumulative')
        plt.title('Variance expliquée par les composantes principales')
        plt.grid(True)
        plt.savefig('results/pca_explained_variance.png')
        plt.close()
        
    def plot_feature_importance(self, X, y):
        """Visualise l'importance des features."""
        if not self.feature_selector:
            self.feature_selector = SelectKBest(score_func=f_classif, k='all')
            
        self.feature_selector.fit(X, y)
        scores = self.feature_selector.scores_
        
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(scores)), scores)
        plt.xlabel('Features')
        plt.ylabel('Score F')
        plt.title('Importance des features')
        plt.xticks(range(len(scores)), [f'Feature {i+1}' for i in range(len(scores))])
        plt.grid(True)
        plt.savefig('results/feature_importance.png')
        plt.close()

def compare_preprocessing_methods(X, y, classifiers):
    """
    Compare les performances des classifieurs avec différentes méthodes de prétraitement.
    
    Args:
        X (array-like): Données d'entrée
        y (array-like): Labels
        classifiers (list): Liste des classes de classifieurs à tester
    """
    preprocessing_methods = ['standard', 'minmax', 'robust']
    results = []
    
    for method in preprocessing_methods:
        preprocessor = DataPreprocessor(scaler_type=method)
        X_processed = preprocessor.fit_transform(X)
        
        for clf_class in classifiers:
            # Instancier le classifieur
            clf = clf_class()
            clf.build_model()
            
            # Cross-validation avec l'instance du modèle
            scores = cross_val_score(clf.model, X_processed, y, cv=5)
            results.append({
                'preprocessing': method,
                'classifier': clf.__class__.__name__,
                'mean_score': scores.mean(),
                'std_score': scores.std()
            })
    
    # Créer un DataFrame avec les résultats
    df_results = pd.DataFrame(results)
    
    # Visualiser les résultats
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_results, x='classifier', y='mean_score', hue='preprocessing')
    plt.xticks(rotation=45)
    plt.xlabel('Classifieur')
    plt.ylabel('Score moyen')
    plt.title('Comparaison des méthodes de prétraitement')
    plt.tight_layout()
    plt.savefig('results/preprocessing_comparison.png')
    plt.close()
    
    return df_results

if __name__ == "__main__":
    # Charger les données
    data = pd.read_csv('Dry_Bean_Dataset.csv')
    X = data.drop('Class', axis=1)
    y = data['Class']
    
    # Créer le dossier results s'il n'existe pas
    os.makedirs('results', exist_ok=True)
    
    # Tester différentes méthodes de prétraitement
    preprocessor = DataPreprocessor(n_components=10, n_features=10)
    
    # Visualiser la variance expliquée par PCA
    preprocessor.plot_pca_explained_variance(X)
    
    # Visualiser l'importance des features
    preprocessor.plot_feature_importance(X, y)
    
    # Comparer les méthodes de prétraitement
    from classifiers import CLASSIFIERS
    results = compare_preprocessing_methods(X, y, CLASSIFIERS)
    print("\nRésultats de la comparaison des méthodes de prétraitement:")
    print(results) 